"""Smoke test of the running API: every endpoint once, with sanity checks on the answers.

    python -m serving.smoke            API_URL (default http://api:8000; host: http://localhost:8000)
"""
from __future__ import annotations

import os
import sys
import time

import httpx

from streaming import redis_store

API = os.environ.get("API_URL", "http://api:8000")


def main() -> None:
    c = httpx.Client(base_url=API, timeout=60)
    for _ in range(60):                                   # wait for model loading at start-up
        try:
            if c.get("/health").json().get("status") == "ok":
                break
        except httpx.HTTPError:
            pass
        time.sleep(2)

    r = redis_store.client()
    idle = next((d for z in (138, 132, 161, 236, 230) for d in r.srandmember(f"drivers:available:{z}", 1)), None)
    checks = []

    def call(name, method, path, check, **kw):
        t0 = time.perf_counter()
        resp = c.request(method, path, **kw)
        ms = (time.perf_counter() - t0) * 1000
        body = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}
        ok = resp.status_code == 200 and check(body)
        checks.append(ok)
        print(f"  {'PASS' if ok else 'FAIL'}  {method} {path:42} {resp.status_code}  {ms:7.1f} ms  "
              f"server {resp.headers.get('X-Process-Time-ms', '?')} ms")
        return body

    print(f"smoke test against {API}")
    call("health", "GET", "/health", lambda b: b["status"] == "ok" and b["redis"])
    call("models", "GET", "/models", lambda b: {"demand_h1", "demand_h4", "eta"} <= set(b))
    f1 = call("forecast", "GET", "/forecast/161?horizon=15", lambda b: b["forecast_requests"] >= 0 and b["version"] >= 1)
    call("forecast cached", "GET", "/forecast/236?horizon=15", lambda b: b["forecast_requests"] >= 0)
    call("forecast 60", "GET", "/forecast/161?horizon=60", lambda b: b["horizon_minutes"] == 60)
    top = call("top", "GET", "/forecast?horizon=15&top=10", lambda b: len(b["zones"]) == 10)
    eta = call("eta", "POST", "/eta", lambda b: 60 <= b["eta_seconds"] <= 4 * 3600,
               json={"pickup_zone_id": 161, "dropoff_zone_id": 132})
    call("live", "GET", "/zones/161/live", lambda b: "available_drivers" in b["live"])
    if idle:
        rec = call("driver", "GET", f"/drivers/{idle}/recommendation", lambda b: b["status"] == "available")
    call("rebalance", "GET", "/rebalance?n=5", lambda b: len(b["undersupplied"]) == 5)
    # fleet console (frontend/)
    fs = call("fleet summary", "GET", "/fleet/summary",
              lambda b: b["counts"]["all"] > 0 and b["counts"]["driving"] + b["counts"]["available"]
              + b["counts"]["offline"] == b["counts"]["all"])
    call("fleet positions", "GET", "/fleet/positions",
         lambda b: len(b["id"]) == len(b["lon"]) == len(b["lat"]) == fs["counts"]["all"]
         and all(-74.3 < x < -73.6 for x in b["lon"]) and all(40.4 < y < 41.0 for y in b["lat"]))
    page = call("fleet drivers", "GET", "/fleet/drivers?status=driving&limit=20",
                lambda b: b["drivers"] and all(d["status"] in ("en_route", "on_trip") for d in b["drivers"]))
    known = sum(bool(d["trip"] and d["trip"]["known"]) for d in page["drivers"])
    call("fleet driver", "GET", f"/fleet/drivers/{page['drivers'][0]['driver_id']}",
         lambda b: b["trip"] is not None and (b["route"] is not None) == b["trip"]["known"])
    call("fleet zones", "GET", "/fleet/zones/live", lambda b: len(b["zones"]) == 263)
    bad = c.get("/forecast/161?horizon=30")
    checks.append(bad.status_code == 400)
    print(f"  {'PASS' if bad.status_code == 400 else 'FAIL'}  GET /forecast/161?horizon=30 (rejected)       {bad.status_code}")

    print(f"\n15-min forecast, {f1['based_on_slot_local']} -> {f1['target_slot_local']} (NY time), "
          f"model {f1['model']} v{f1['version']}")
    print(f"  zone 161 {f1['zone_name']}: {f1['forecast_requests']:.1f} requests "
          f"(last slot {f1['last_slot_requests']}, same slot last week {f1['same_slot_last_week']:.0f})")
    print("  busiest zones: " + ", ".join(f"{z['zone_name']} {z['forecast_requests']:.0f}" for z in top["zones"][:5]))
    print(f"ETA {eta['pickup_zone_name']} -> {eta['dropoff_zone_name']}: {eta['eta_minutes']} min "
          f"(historical mean {eta['historical_mean_seconds'] / 60:.1f} min)")
    if idle:
        recs = rec["recommendations"]
        print(f"driver {idle} idle in {rec['zone_name']}: " + (
            "; ".join(f"go to {x['zone_name']} ({x['travel_minutes']} min, short {x['shortfall']:.0f})" for x in recs)
            or rec["note"]))
    n = fs["counts"]
    print(f"fleet: {n['all']:,} drivers, {n['driving']:,} driving ({n['delayed']:,} delayed), "
          f"{n['available']:,} available; trips known for {known}/{len(page['drivers'])} driving drivers sampled")
    print(f"\n{sum(checks)}/{len(checks)} checks passed")
    sys.exit(0 if all(checks) else 1)


if __name__ == "__main__":
    main()
