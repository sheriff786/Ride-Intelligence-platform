"""Ride Intelligence API (Week 4): demand forecasts, ETA, live zone state, driver repositioning.

    uvicorn serving.api:app --host 0.0.0.0 --port 8000        (make api)
    interactive docs: http://localhost:8000/docs

Models are the champions in Neon meta.model_registry (loaded at start, POST /admin/reload
for a new champion). Live state and demand history come from Redis, written by the
Week 3 stream. Every response names the model version it used.
"""
from __future__ import annotations

import hmac
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import FastAPI, Header, HTTPException, Query, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from serving import eta as eta_service
from serving import metrics
from serving import model_store, ranking
from serving import online_features as OF
from serving.forecaster import Forecaster
from streaming import redis_store

STATE: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    STATE["redis"] = redis_store.client()
    STATE["models"] = model_store.load_all()
    metrics.set_models(STATE["models"])
    STATE["forecaster"] = Forecaster()
    z = OF.zones()
    STATE["zone_names"] = dict(zip(z["zone_id"].astype(int), z["zone_name"]))
    STATE["dist"] = ranking.distance_matrix(ranking.zones_key(z))
    yield


app = FastAPI(title="Ride Intelligence API", version="1.0", lifespan=lifespan,
              description="NYC ride-hailing: zone demand forecasts, trip ETA, live supply/demand, driver repositioning.")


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


@app.post("/admin/reload", tags=["ops"])
def reload(x_api_key: str = Header(default="")):
    expected = os.environ.get("STATUS_API_KEY", "")
    if not expected or not hmac.compare_digest(x_api_key, expected):
        raise HTTPException(401, "missing or wrong x-api-key")
    model_store.cfg.cache_clear()
    STATE["models"] = model_store.load_all()
    metrics.set_models(STATE["models"])
    return {name: m.info() for name, m in STATE["models"].items()}


@app.get("/forecast/{zone_id}", tags=["demand"])
def forecast_zone(zone_id: int, horizon: int = Query(15, description="minutes ahead: 15 or 60")):
    f = _slot_forecast(horizon)
    try:
        body = STATE["forecaster"].zone(f.fc, zone_id)
    except KeyError:
        raise HTTPException(404, f"unknown zone {zone_id}")
    return {**f.header(), **_named([body])[0]}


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
    model = STATE["models"][model_store.cfg()["models"]["eta"]]
    when = req.request_time or datetime.fromtimestamp(_clock()["now_ms"] / 1000, timezone.utc)
    [res] = eta_service.predict(model, [{**req.model_dump(), "request_time": when}])
    return {"model": model.name, "version": model.version, "request_time_utc": when.isoformat(),
            **res, "pickup_zone_name": STATE["zone_names"].get(req.pickup_zone_id, ""),
            "dropoff_zone_name": STATE["zone_names"].get(req.dropoff_zone_id, "")}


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
