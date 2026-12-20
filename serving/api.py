"""Ride Intelligence API (Week 4): demand forecasts, ETA, live zone state, driver repositioning.

    uvicorn serving.api:app --host 0.0.0.0 --port 8000        (make api)
    interactive docs: http://localhost:8000/docs

Models are the champions in Neon meta.model_registry (loaded at start, POST /admin/reload
for a new champion). Live state and demand history come from Redis, written by the
Week 3 stream. Every response names the model version it used.
"""
from __future__ import annotations

import gzip
import hmac
import json
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import numpy as np
import redis
from fastapi import FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.middleware.gzip import GZipMiddleware
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from serving import eta as eta_service
from serving import explain as explain_service
from serving import fleet as fleet_view
from serving import metrics
from serving import model_store, ranking
from serving import online_features as OF
from serving.batcher import DynamicBatcher
from serving.forecaster import Forecaster, Refresher
from streaming import redis_store

STATE: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    STATE["redis"] = redis_store.client()
    STATE["models"] = model_store.load_all()
    metrics.set_models(STATE["models"])
    fcfg = model_store.cfg()["forecast"]
    STATE["forecaster"] = Forecaster(serve_stale=fcfg.get("serve_stale", True))
    z = OF.zones()
    STATE["zone_names"] = dict(zip(z["zone_id"].astype(int), z["zone_name"]))
    STATE["zone_list"] = [{"zone_id": int(i), "zone_name": n, "borough": b}
                          for i, n, b in zip(z["zone_id"], z["zone_name"], z["borough"]) if 1 <= i <= 263]
    STATE["dist"] = ranking.distance_matrix(ranking.zones_key(z))
    _warm_eta()
    fl = model_store.cfg().get("fleet", {})
    STATE["fleet"] = fleet_view.Fleet(fleet_view.zone_geometry(), fl.get("refresh_seconds", 2.0))
    STATE["fleet_redis"] = redis.Redis.from_url(redis_store.redis_url(), decode_responses=True,
                                                socket_timeout=10, socket_connect_timeout=5)
    bcfg = model_store.cfg().get("eta_batching", {})
    STATE["eta_batcher"] = DynamicBatcher(_score_eta_batch, "eta", bcfg.get("max_batch", 64),
                                          bcfg.get("max_wait_ms", 3))
    refresher = None
    if fcfg.get("precompute", True):
        refresher = STATE["refresher"] = Refresher(
            STATE["forecaster"], _demand_models, STATE["redis"],
            lambda: OF.last_complete_slot(OF.now_ms(STATE["redis"])), fcfg.get("refresh_interval_seconds", 1.0))
        refresher.start()
    yield
    if refresher is not None:
        refresher.stop()
    STATE["eta_batcher"].stop()


app = FastAPI(title="Ride Intelligence API", version="1.0", lifespan=lifespan,
              description="NYC ride-hailing: zone demand forecasts, trip ETA, live supply/demand, driver repositioning.")
app.add_middleware(GZipMiddleware, minimum_size=2048)      # /fleet/positions is ~1 MB of JSON before gzip


@app.middleware("http")
async def timing(request: Request, call_next):
    t0 = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
    finally:
        seconds = time.perf_counter() - t0
        metrics.observe_request(request, status, seconds)
    response.headers["X-Process-Time-ms"] = f"{seconds * 1000:.1f}"
    return response


# ------------------------------------------------------------------ helpers
def _demand_models() -> list[model_store.LoadedModel]:
    return [STATE["models"][n] for n in model_store.cfg()["models"]["demand"].values() if n in STATE["models"]]


def _score_eta_batch(requests: list[dict]) -> list[tuple]:
    """One model call for a batch of ETA requests (serving.batcher). The champion is read at
    call time, so a reload applies to the next batch and each answer names its own version."""
    model = STATE["models"][model_store.cfg()["models"]["eta"]]
    return [(model.name, model.version, res) for res in eta_service.predict(model, requests)]


def _warm_eta() -> None:
    """Build the ETA lookup tables at start-up, not on the first request."""
    model = STATE["models"].get(model_store.cfg()["models"]["eta"])
    if model is not None:
        eta_service.predict(model, [{"pickup_zone_id": 161, "dropoff_zone_id": 132,
                                     "request_time": datetime(2025, 3, 17, 12, tzinfo=timezone.utc)}])


def _demand_model(horizon: int) -> model_store.LoadedModel:
    name = model_store.cfg()["models"]["demand"].get(horizon)
    if name is None:
        raise HTTPException(400, f"horizon must be one of {list(model_store.cfg()['models']['demand'])}")
    return STATE["models"][name]


def _clock() -> dict:
    ms = OF.now_ms(STATE["redis"])
    last = OF.last_complete_slot(ms)
    return {"now_ms": ms, "last_complete_slot": last,
            "now_utc": datetime.fromtimestamp(ms / 1000, timezone.utc).isoformat(),
            "now_local": str(OF.to_local([ms // 1000]).iloc[0]),
            "source": model_store.cfg()["clock"]["source"]}


def _slot_forecast(horizon: int):
    clock = _clock()
    return _ForecastWithClock(STATE["forecaster"].for_slot(_demand_model(horizon), STATE["redis"],
                                                          clock["last_complete_slot"]), clock)


class _ForecastWithClock:
    def __init__(self, fc, clock):
        self.fc, self.clock = fc, clock

    def header(self) -> dict:
        fc = self.fc
        return {"model": fc.model, "version": fc.version, "horizon_minutes": fc.horizon_minutes,
                "based_on_slot_local": str(OF.to_local([fc.based_on_slot]).iloc[0]),
                "target_slot_local": str(OF.to_local([fc.target_slot]).iloc[0]),
                "computed_ms": fc.computed_ms}


def _free_drivers() -> dict[int, int]:
    pipe = STATE["redis"].pipeline(transaction=False)
    for z in redis_store.ZONES:
        pipe.scard(f"drivers:available:{z}")
    return dict(zip(redis_store.ZONES, pipe.execute()))


def _named(rows: list[dict]) -> list[dict]:
    return [{**x, "zone_name": STATE["zone_names"].get(int(x["zone_id"]), "")} for x in rows]


# ------------------------------------------------------------------ endpoints
@app.get("/health", tags=["ops"])
def health():
    try:
        redis_ok = bool(STATE["redis"].ping())
    except Exception:
        redis_ok = False
    return {"status": "ok" if redis_ok and STATE.get("models") else "degraded", "redis": redis_ok,
            "models": sorted(STATE.get("models", {})), "clock": _clock() if redis_ok else None}


@app.get("/metrics", tags=["ops"], include_in_schema=False)
def prometheus_metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/models", tags=["ops"])
def models():
    return {name: m.info() for name, m in STATE["models"].items()}


@app.get("/models/health", tags=["ops"])
def models_health():
    """Champions plus live accuracy: live error vs test error at the same hours (drift above 1.2),
    and the share of zones that landed inside their 80% prediction interval."""
    from monitoring import exporter as X

    out = {}
    for name, m in STATE["models"].items():
        info = m.info()
        if name.startswith("demand"):
            hist = X.accuracy_history(STATE["redis"], name)
            recent = hist[-X.ROLLING_SLOTS:]
            ratio = X.error_ratio(name, recent)
            cov = [x["coverage_80"] for _, x in recent if x.get("coverage_80") is not None]
            info.update({
                "live_slots_scored": len(hist),
                "recent_slots": len(recent),
                "live_mae_recent": round(sum(x["mae"] for _, x in recent) / len(recent), 3) if recent else None,
                "live_vs_test_error_ratio": None if ratio is None else round(ratio, 3),
                "status": "no live data" if ratio is None else ("drifting" if ratio > 1.2 else "healthy"),
                "live_coverage_80": round(sum(cov) / len(cov), 3) if cov else None,
                "intervals": (m.extras.get("conformal") or {}).get("method"),
            })
        out[name] = info
    return out


@app.post("/admin/reload", tags=["ops"])
def reload(x_api_key: str = Header(default="")):
    expected = os.environ.get("STATUS_API_KEY", "")
    if not expected or not hmac.compare_digest(x_api_key, expected):
        raise HTTPException(401, "missing or wrong x-api-key")
    model_store.cfg.cache_clear()
    STATE["models"] = model_store.load_all()
    metrics.set_models(STATE["models"])
    _warm_eta()
    return {name: m.info() for name, m in STATE["models"].items()}


@app.get("/forecast/{zone_id}", tags=["demand"])
def forecast_zone(zone_id: int, horizon: int = Query(15, description="minutes ahead: 15 or 60")):
    f = _slot_forecast(horizon)
    try:
        body = STATE["forecaster"].zone(f.fc, zone_id)
    except KeyError:
        raise HTTPException(404, f"unknown zone {zone_id}")
    return {**f.header(), **_named([body])[0]}


@app.get("/forecast/{zone_id}/explain", tags=["demand"])
def forecast_explain(zone_id: int, horizon: int = Query(15, description="minutes ahead: 15 or 60"),
                     top: int = Query(8, ge=1, le=40)):
    """Why the model forecasts this: exact TreeSHAP attributions (serving/explain.py)."""
    f = _slot_forecast(horizon)
    row = f.fc.table[f.fc.table["zone_id"] == zone_id]
    if row.empty:
        raise HTTPException(404, f"unknown zone {zone_id}")
    model = _demand_model(horizon)
    return {**f.header(), "zone_id": zone_id, "zone_name": STATE["zone_names"].get(zone_id, ""),
            "forecast_requests": float(row["forecast"].iloc[0]),
            "explanation": explain_service.explain_row(model, row.reset_index(drop=True), top)}


@app.get("/forecast", tags=["demand"])
def forecast_top(horizon: int = 15, top: int = Query(20, ge=1, le=263)):
    f = _slot_forecast(horizon)
    t = f.fc.table.sort_values("forecast", ascending=False).head(top)
    rows = [{"zone_id": int(z), "forecast_requests": float(p), "last_slot_requests": int(a)}
            for z, p, a in zip(t["zone_id"], t["forecast"], t["last_slot_actual"])]
    return {**f.header(), "total_forecast_requests": round(float(f.fc.table["forecast"].sum()), 1),
            "zones": _named(rows)}


class EtaRequest(BaseModel):
    pickup_zone_id: int = Field(ge=1, le=263, examples=[161])
    dropoff_zone_id: int = Field(ge=1, le=263, examples=[132])
    request_time: datetime | None = Field(None, description="UTC; default: the serving clock")
    shared_request: bool = False


@app.post("/eta", tags=["eta"])
def eta(req: EtaRequest):
    when = req.request_time or datetime.fromtimestamp(_clock()["now_ms"] / 1000, timezone.utc)
    name, version, res = STATE["eta_batcher"]({**req.model_dump(), "request_time": when})
    return {"model": name, "version": version, "request_time_utc": when.isoformat(),
            **res, "pickup_zone_name": STATE["zone_names"].get(req.pickup_zone_id, ""),
            "dropoff_zone_name": STATE["zone_names"].get(req.dropoff_zone_id, "")}


@app.get("/zones", tags=["live"])
def zones_list():
    """All 263 taxi zones: id, name, borough."""
    return STATE["zone_list"]


@app.get("/zones/{zone_id}/live", tags=["live"])
def zone_live(zone_id: int):
    live = STATE["redis"].hgetall(f"live:{zone_id}")
    if not live:
        raise HTTPException(404, f"no live state for zone {zone_id}")
    out = {"zone_id": zone_id, "zone_name": STATE["zone_names"].get(zone_id, ""),
           "live": {k: float(v) if "." in v else int(v) for k, v in live.items()}}
    for h in model_store.cfg()["models"]["demand"]:
        f = _slot_forecast(h)
        out[f"forecast_{h}min"] = STATE["forecaster"].zone(f.fc, zone_id)["forecast_requests"]
    return out


@app.get("/drivers/{driver_id}/recommendation", tags=["drivers"])
def driver_recommendation(driver_id: str):
    d = STATE["redis"].hgetall(f"driver:{driver_id}")
    if not d:
        raise HTTPException(404, f"unknown driver {driver_id}")
    zone = int(d["zone_id"])
    base = {"driver_id": driver_id, "status": d["status"], "zone_id": zone,
            "zone_name": STATE["zone_names"].get(zone, "")}
    if d["status"] != "available":
        return {**base, "recommendations": [], "note": "driver is busy; recommendations are for idle drivers"}
    f = _slot_forecast(model_store.cfg()["ranking"]["horizon_minutes"])
    balance = ranking.zone_balance(f.fc.table, _free_drivers())
    recs = ranking.recommend(zone, balance, STATE["dist"])
    return {**base, **f.header(), "recommendations": _named(recs),
            "note": None if recs else "no nearby zone is short of drivers: stay"}


@app.get("/rebalance", tags=["drivers"])
def rebalance(n: int = Query(10, ge=1, le=50)):
    f = _slot_forecast(model_store.cfg()["ranking"]["horizon_minutes"])
    spots = ranking.hotspots(ranking.zone_balance(f.fc.table, _free_drivers()), n)
    return {**f.header(), **spots, "undersupplied": _named(spots["undersupplied"]),
            "oversupplied": _named(spots["oversupplied"])}


# ------------------------------------------------------------------ fleet console (React frontend)
def _fleet():
    return STATE["fleet"].snapshot(STATE["fleet_redis"], STATE["models"].get(model_store.cfg()["models"]["eta"]))


def _fleet_clock(snap) -> dict:
    return {"now_ms": snap.now_ms, "now_local": str(OF.to_local([snap.now_ms // 1000]).iloc[0]),
            "snapshot_age_ms": int(time.time() * 1000) - snap.built_ms}


@app.get("/fleet/summary", tags=["fleet"])
def fleet_summary():
    """Driver counts by status (driving = to pickup + on trip) and how many legs run late."""
    snap, rule = _fleet(), STATE["fleet"].delay_rule
    return {**_fleet_clock(snap), "counts": snap.counts(),
            "delay_rule": {"level": rule.get("level"), "band_edges_sec": rule["band_edges_sec"],
                           "ratio_q": [round(q, 3) for q in rule["ratio_q"]], "source": rule.get("source")}}


@app.get("/fleet/drivers", tags=["fleet"])
def fleet_drivers(status: str = Query("all", pattern="^(all|driving|available|en_route|on_trip|offline|delayed)$"),
                  q: str = Query("", max_length=60, description="id, name, plate or zone name"),
                  offset: int = Query(0, ge=0), limit: int = Query(50, ge=1, le=200)):
    """One page of drivers. Names, plates and vehicles are synthetic (see serving/fleet.py)."""
    snap, fl = _fleet(), STATE["fleet"]
    idx = fleet_view.search(snap, fl, STATE["zone_names"], status, q)
    page = [fleet_view.row(snap, int(i), fl, STATE["zone_names"]) for i in idx[offset:offset + limit]]
    return {**_fleet_clock(snap), "counts": snap.counts(), "total": int(len(idx)), "offset": offset,
            "limit": limit, "drivers": page}


@app.get("/fleet/drivers/{driver_id}", tags=["fleet"])
def fleet_driver(driver_id: str):
    """A driver with the current trip, its route for the map and, when idle, where to go next."""
    snap, fl = _fleet(), STATE["fleet"]
    i = snap.index.get(driver_id)
    if i is None:
        raise HTTPException(404, f"unknown driver {driver_id}")
    out = {**_fleet_clock(snap), **fleet_view.row(snap, i, fl, STATE["zone_names"]),
           "route": fleet_view.route(snap, i, fl), "recommendations": []}
    if snap.status[i] == "available":
        try:
            out["recommendations"] = driver_recommendation(driver_id)["recommendations"][:3]
        except HTTPException:
            pass
    out["last_dispatch"] = STATE["redis"].hgetall(f"dispatch:{driver_id}") or None
    return out


@app.get("/fleet/positions", tags=["fleet"])
def fleet_positions(accept_encoding: str = Header(default="")):
    """Every driver's map point, columnar for a WebGL layer: s = 0 available, 1 to pickup,
    2 on trip, 3 offline; d = 1 when the current leg runs late.
    Serialized and gzipped once per snapshot (~150 KB gzip for 20k drivers), not per poll."""
    snap = _fleet()
    cached = STATE.get("positions_body")
    if cached is None or cached[0] != snap.built_ms:
        body = json.dumps({"now_ms": snap.now_ms, "now_local": str(OF.to_local([snap.now_ms // 1000]).iloc[0]),
                           "built_ms": snap.built_ms, "id": snap.ids,
                           "lon": np.round(snap.lon, 5).tolist(), "lat": np.round(snap.lat, 5).tolist(),
                           "s": [fleet_view.STATUS_CODE.get(x, 3) for x in snap.status],
                           "d": snap.delayed.astype(int).tolist()}, separators=(",", ":")).encode()
        cached = STATE["positions_body"] = (snap.built_ms, body, gzip.compress(body, compresslevel=5))
    if "gzip" in accept_encoding:
        return Response(cached[2], media_type="application/json",
                        headers={"Content-Encoding": "gzip", "Vary": "Accept-Encoding"})
    return Response(cached[1], media_type="application/json")


@app.get("/fleet/zones.geojson", tags=["fleet"])
def fleet_zones():
    """Simplified taxi-zone polygons for the map."""
    body = STATE.get("zones_geojson")
    if body is None:
        body = STATE["zones_geojson"] = json.dumps(STATE["fleet"].geo.geojson)
    return Response(body, media_type="application/geo+json", headers={"Cache-Control": "public, max-age=3600"})


@app.get("/fleet/zones/live", tags=["fleet"])
def fleet_zones_live():
    """Per zone: free drivers, next-15-min forecast and forecast minus free drivers (for the map tint)."""
    f = _slot_forecast(model_store.cfg()["ranking"]["horizon_minutes"])
    free = _free_drivers()
    fc = f.fc.table.set_index("zone_id")["forecast"]
    return {**f.header(), "zones": [
        {"zone_id": z, "free_drivers": int(free.get(z, 0)), "forecast": round(float(fc.get(z, 0.0)), 1),
         "gap": round(float(fc.get(z, 0.0)) - int(free.get(z, 0)), 1)} for z in redis_store.ZONES]}


class Dispatch(BaseModel):
    zone_id: int = Field(ge=1, le=263)


@app.post("/fleet/drivers/{driver_id}/dispatch", tags=["fleet"])
def fleet_dispatch(driver_id: str, req: Dispatch):
    """Record an instruction to reposition a driver. There is no driver app: the instruction is
    stored (dispatch:{id}, 1 h) and shown in the console; the simulator does not act on it."""
    if not STATE["redis"].exists(f"driver:{driver_id}"):
        raise HTTPException(404, f"unknown driver {driver_id}")
    rec = {"zone_id": req.zone_id, "zone_name": STATE["zone_names"].get(req.zone_id, ""),
           "sent_ms": OF.now_ms(STATE["redis"]), "wall_ms": int(time.time() * 1000)}
    pipe = STATE["redis"].pipeline(transaction=False)
    pipe.hset(f"dispatch:{driver_id}", mapping=rec)
    pipe.expire(f"dispatch:{driver_id}", 3600)
    pipe.execute()
    return {"driver_id": driver_id, **rec, "note": "recorded; the replay's drivers do not act on it"}


# ------------------------------------------------------------------ GenAI ops copilot
class CopilotQuestion(BaseModel):
    question: str = Field(min_length=3, max_length=1000, examples=["Where are drivers most needed right now?"])


@app.post("/copilot/ask", tags=["copilot"])
def copilot_ask(q: CopilotQuestion):
    """Plain-English questions answered by Claude from this API's own endpoints (serving/copilot.py).
    Returns the answer, every tool call it made, and a grounding check of the numbers it quoted."""
    from serving import copilot

    try:
        import anthropic
    except ImportError:
        raise HTTPException(503, "copilot unavailable: the anthropic package is not installed")
    if "copilot" not in STATE:
        port = model_store.cfg()["api"]["port"]
        STATE["copilot"] = copilot.Copilot(copilot.http_tools(f"http://127.0.0.1:{port}"))
    try:
        return STATE["copilot"].ask(q.question).as_dict()
    except anthropic.AuthenticationError:
        raise HTTPException(503, "copilot unavailable: Anthropic credentials were rejected")
    except TypeError as exc:                           # the SDK found no credentials at all
        if "authentication" not in str(exc).lower():
            raise
        raise HTTPException(503, "copilot unavailable: no Anthropic credentials (set ANTHROPIC_API_KEY)")
    except anthropic.RateLimitError:
        raise HTTPException(429, "copilot rate limited; try again shortly")
    except anthropic.APIConnectionError:
        raise HTTPException(502, "copilot could not reach the Claude API")
