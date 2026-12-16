"""Data access for the operations console: the only module that talks to the services.

    API (FastAPI, Week 4)   forecasts, ETA, driver recommendations, model versions
    Redis (Week 3)          live zone state, demand history, drivers, stream stats, live accuracy
    Prometheus (Week 5)     API latency / request rate history
    Lake (silver/taxi_zones) TLC zone boundaries (polygons), read once

Everything is cached briefly (10-30 s) so switching pages does not hammer the services.
The clock is the stream's clock (newest replayed event), the same one the API uses.
"""
from __future__ import annotations

import json
import os
import time

import httpx
import pandas as pd
import streamlit as st

from streaming import redis_store

API_URL = os.environ.get("API_URL", "http://localhost:8000")
PROM_URL = os.environ.get("PROMETHEUS_URL", "http://localhost:9090")
SLOT_SEC = redis_store.SLOT_SEC
TZ = "America/New_York"
SIMPLIFY_DEG = 0.0003            # ~30 m: plenty for a city map, 10x fewer vertices


# ------------------------------------------------------------------ clients
@st.cache_resource
def redis_client():
    return redis_store.client()


@st.cache_resource
def _http() -> httpx.Client:
    return httpx.Client(timeout=30)


def api(path: str) -> dict | None:
    return _api_get(path)


@st.cache_data(ttl=10, show_spinner=False)
def _api_get(path: str) -> dict | None:
    try:
        r = _http().get(f"{API_URL}{path}")
        return r.json() if r.status_code == 200 else None
    except httpx.HTTPError:
        return None


@st.cache_data(ttl=300, show_spinner=False)
def api_post(path: str, body_json: str) -> dict | None:
    try:
        r = _http().post(f"{API_URL}{path}", content=body_json, headers={"content-type": "application/json"})
        return r.json() if r.status_code == 200 else {"error": r.text}
    except httpx.HTTPError as exc:
        return {"error": str(exc)}


# ------------------------------------------------------------------ zones + geometry
@st.cache_resource(show_spinner="Loading TLC zone boundaries ...")
def zones() -> pd.DataFrame:
    """zone_id, zone_name, borough, is_airport, centroid_lat/lon, rings (list of [lon, lat] rings)."""
    from shapely import wkt
    from shapely.geometry import MultiPolygon

    from common import lake
    from ml import io as lake_io

    z = lake_io.read_parquet(lake.SILVER_ZONES)
    z = z[z["zone_id"].between(1, 263)].copy()

    def rings(text: str) -> list:
        g = wkt.loads(text).simplify(SIMPLIFY_DEG, preserve_topology=True)
        polys = list(g.geoms) if isinstance(g, MultiPolygon) else [g]
        return [[[round(x, 5), round(y, 5)] for x, y in p.exterior.coords] for p in polys if not p.is_empty]

    z["rings"] = z["geometry_wkt"].map(rings)
    z["zone_id"] = z["zone_id"].astype(int)
    return z.drop(columns=["geometry_wkt"]).reset_index(drop=True)


def zone_names() -> dict[int, str]:
    z = zones()
    return dict(zip(z["zone_id"], z["zone_name"]))


def zone_label(zone_id: int) -> str:
    z = zones().set_index("zone_id")
    return f"{zone_id} · {z.at[zone_id, 'zone_name']} ({z.at[zone_id, 'borough']})" if zone_id in z.index else str(zone_id)


# ------------------------------------------------------------------ clock + stream
@st.cache_data(ttl=10, show_spinner=False)
def stream_stats() -> dict:
    s = redis_client().hgetall("stream:stats")
    return {k: (int(v) if v.lstrip("-").isdigit() else v) for k, v in s.items()}


def now_s() -> int:
    return int(stream_stats().get("last_event_ms", time.time() * 1000)) // 1000


def last_complete_slot() -> int:
    return now_s() // SLOT_SEC * SLOT_SEC - SLOT_SEC


def local(epoch_s) -> pd.Series:
    return pd.to_datetime(pd.Series(epoch_s), unit="s", utc=True).dt.tz_convert(TZ).dt.tz_localize(None)


def local_str(epoch_s: int, fmt: str = "%a %d %b %Y, %H:%M") -> str:
    return local([epoch_s]).iloc[0].strftime(fmt)


# ------------------------------------------------------------------ live zone state
@st.cache_data(ttl=10, show_spinner=False)
def zone_state(horizon: int = 15) -> pd.DataFrame:
    """One row per zone: forecast (API), free drivers + current/last slot requests (Redis)."""
    fc = api(f"/forecast?horizon={horizon}&top=263")
    live = pd.DataFrame(redis_store.live_table(redis_client()))
    z = zones()[["zone_id", "zone_name", "borough", "is_airport", "centroid_lat", "centroid_lon"]]
    if live.empty:
        live = pd.DataFrame({"zone_id": z["zone_id"]})
    for c in ("requests_slot", "requests_prev_slot", "available_drivers"):
        live[c] = pd.to_numeric(live.get(c, 0), errors="coerce").fillna(0).astype(int)
    df = z.merge(live[["zone_id", "requests_slot", "requests_prev_slot", "available_drivers"]], on="zone_id", how="left")
    if fc:
        f = pd.DataFrame(fc["zones"])[["zone_id", "forecast_requests"]]
        df = df.merge(f, on="zone_id", how="left")
    else:
        df["forecast_requests"] = float("nan")
    df = df.fillna({"requests_slot": 0, "requests_prev_slot": 0, "available_drivers": 0})
    df["gap"] = df["forecast_requests"] - df["available_drivers"]          # >0: short of drivers
    df["balance"] = df["gap"] / (df["forecast_requests"] + df["available_drivers"] + 1)   # -1 .. 1
    df.attrs["forecast_header"] = {k: v for k, v in (fc or {}).items() if k != "zones"}
    return df


# ------------------------------------------------------------------ demand history
@st.cache_data(ttl=30, show_spinner=False)
def demand_series(zone_ids: tuple[int, ...] | None, hours: int = 24) -> pd.DataFrame:
    """Requests per 15-min slot (summed over zone_ids, all zones if None) for the last `hours`,
    plus the same slots one week earlier. Columns: slot, local, requests, last_week."""
    r = redis_client()
    last = last_complete_slot()
    n = hours * 4
    slots = [last - SLOT_SEC * k for k in range(n - 1, -1, -1)]
    ids = list(zone_ids) if zone_ids else list(redis_store.ZONES)
    fields = [str(s) for s in slots] + [str(s - 7 * 86400) for s in slots]
    pipe = r.pipeline(transaction=False)
    for z in ids:
        pipe.hmget(f"demand:{z}", fields)
    now_tot, wk_tot = [0] * n, [0] * n
    for vals in pipe.execute():
        for i in range(n):
            now_tot[i] += int(vals[i] or 0)
            wk_tot[i] += int(vals[n + i] or 0)
    return pd.DataFrame({"slot": slots, "local": local(slots).to_numpy(), "requests": now_tot, "last_week": wk_tot})


@st.cache_data(ttl=30, show_spinner=False)
def demand_at(slot: int) -> dict[int, int]:
    """Requests per zone in one 15-min slot (UTC epoch s); missing = 0."""
    pipe = redis_client().pipeline(transaction=False)
    for z in redis_store.ZONES:
        pipe.hget(f"demand:{z}", str(slot))
    return {z: int(v or 0) for z, v in zip(redis_store.ZONES, pipe.execute())}


# ------------------------------------------------------------------ drivers
@st.cache_data(ttl=15, show_spinner=False)
def driver_status_counts() -> dict[str, int]:
    r = redis_client()
    keys = list(r.scan_iter("driver:*", count=5000))
    pipe = r.pipeline(transaction=False)
    for k in keys:
        pipe.hget(k, "status")
    counts: dict[str, int] = {}
    for s in pipe.execute():
        counts[s or "unknown"] = counts.get(s or "unknown", 0) + 1
    return counts


@st.cache_data(ttl=15, show_spinner=False)
def sample_free_drivers(zone_id: int, n: int = 20) -> list[str]:
    return sorted(redis_client().srandmember(f"drivers:available:{zone_id}", n) or [])


# ------------------------------------------------------------------ live accuracy (exporter)
@st.cache_data(ttl=15, show_spinner=False)
def accuracy_history(model: str) -> pd.DataFrame:
    rows = [{"slot": int(s), **json.loads(v)} for s, v in redis_client().hgetall(f"accuracy:{model}").items()]
    df = pd.DataFrame(rows, columns=["slot", "mae", "zones", "abs_err", "forecast_total", "actual_total"])
    df = df.sort_values("slot").reset_index(drop=True)
    df["local"] = local(df["slot"]).to_numpy() if len(df) else pd.Series(dtype="datetime64[ns]")
    return df


# ------------------------------------------------------------------ Prometheus
@st.cache_data(ttl=15, show_spinner=False)
def prom_range(expr: str, minutes: int = 60, step: str = "30s") -> pd.DataFrame:
    """Columns: time (local wall clock), series (label set), value. Empty if Prometheus is down."""
    end = time.time()
    try:
        r = _http().get(f"{PROM_URL}/api/v1/query_range",
                        params={"query": expr, "start": end - minutes * 60, "end": end, "step": step})
        result = r.json()["data"]["result"]
    except Exception:
        return pd.DataFrame(columns=["time", "series", "value"])
    rows = []
    for s in result:
        label = ", ".join(f"{v}" for k, v in s["metric"].items() if k not in ("__name__", "job", "instance")) or "value"
        for t, v in s["values"]:
            if v not in ("NaN", "+Inf", "-Inf"):
                rows.append({"time": pd.Timestamp(float(t), unit="s", tz="UTC").tz_convert(TZ).tz_localize(None),
                             "series": label, "value": float(v)})
    return pd.DataFrame(rows, columns=["time", "series", "value"])


@st.cache_data(ttl=15, show_spinner=False)
def prom_value(expr: str) -> float | None:
    try:
        res = _http().get(f"{PROM_URL}/api/v1/query", params={"query": expr}).json()["data"]["result"]
        return float(res[0]["value"][1]) if res else None
    except Exception:
        return None


@st.cache_data(ttl=15, show_spinner=False)
def prom_alerts() -> list[dict]:
    try:
        groups = _http().get(f"{PROM_URL}/api/v1/rules").json()["data"]["groups"]
    except Exception:
        return []
    import re

    def plain(text: str) -> str:   # inactive rules are not rendered: drop "{{ ... }}" placeholders
        text = re.sub(r"\s*\(?\{\{[^}]*\}\}\)?", "", text)
        return re.sub(r"\s{2,}", " ", text).strip()
    return [{"alert": r["name"], "state": r.get("state", "inactive"), "severity": r.get("labels", {}).get("severity", ""),
             "summary": r.get("annotations", {}).get("description") or plain(r.get("annotations", {}).get("summary", ""))}
            for g in groups for r in g["rules"] if r.get("type") == "alerting"]


# ------------------------------------------------------------------ offline reports
@st.cache_data(ttl=600, show_spinner=False)
def ml_report(name: str) -> dict:
    import pathlib
    p = pathlib.Path(__file__).resolve().parents[1] / "reports" / "ml" / f"{name}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


@st.cache_data(ttl=600, show_spinner=False)
def eta_test_sample() -> pd.DataFrame:
    import pathlib
    p = pathlib.Path(__file__).resolve().parents[1] / "reports" / "ml" / "eta_test_sample.parquet"
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()
