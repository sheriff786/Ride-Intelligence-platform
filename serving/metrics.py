"""Prometheus instruments for the API (Week 5), plus the forecast log used for live accuracy.

    GET /metrics            scraped by Prometheus every 15 s (infrastructure/prometheus)

Labels are kept low-cardinality: the endpoint label is the route *template*
(`/forecast/{zone_id}`), never the raw path, so 263 zones do not become 263 series.

Forecast log. Every time a new slot's forecasts are computed, they are written to Redis:

    forecast:{model}:{target_slot}    hash  zone_id -> forecast        (expires after 2 days)
    forecast_iv:{model}:{target_slot} hash  zone_id -> "lo80,hi80"     (80% interval, same expiry)

When that target slot has ended, monitoring/exporter.py reads `demand:{zone}` for the same
slot and reports the live MAE next to the model's test MAE - the drift check.
"""
from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

FORECAST_LOG_TTL_SEC = 2 * 86400

REQUESTS = Counter("api_requests_total", "HTTP requests", ["endpoint", "method", "status"])
LATENCY = Histogram("api_request_seconds", "Request latency", ["endpoint"],
                    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0))
FORECAST_CACHE = Counter("forecast_cache_total", "Forecast lookups by cache result", ["model", "result"])
FORECAST_COMPUTE = Histogram("forecast_compute_seconds", "Time to forecast all zones for a slot", ["model"],
                             buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0))
MODEL_INFO = Gauge("model_info", "Loaded champion (value 1)", ["model", "version", "algorithm"])
MODEL_TEST_MAE = Gauge("model_test_mae", "Held-out test MAE recorded at training", ["model"])


def route_label(request) -> str:
    route = request.scope.get("route")
    return getattr(route, "path", None) or "unmatched"


def observe_request(request, status: int, seconds: float) -> None:
    ep = route_label(request)
    if ep == "/metrics":
        return                                             # do not measure the scraper itself
    REQUESTS.labels(ep, request.method, str(status)).inc()
    LATENCY.labels(ep).observe(seconds)


def set_models(models: dict) -> None:
    MODEL_INFO.clear()
    for name, m in models.items():
        MODEL_INFO.labels(name, str(m.version), m.algorithm).set(1)
        mae = m.info().get("test_mae")
        if mae is not None:
            MODEL_TEST_MAE.labels(name).set(float(mae))


def log_forecast(r, model: str, target_slot: int, table) -> None:
    """Store a slot's per-zone forecasts so they can be scored once the slot is over."""
    key = f"forecast:{model}:{target_slot}"
    pipe = r.pipeline(transaction=False)
    pipe.hset(key, mapping={str(int(z)): float(f) for z, f in zip(table["zone_id"], table["forecast"])})
    pipe.expire(key, FORECAST_LOG_TTL_SEC)
    if "lo80" in table:                                # interval, for live coverage (monitoring/exporter.py)
        ikey = f"forecast_iv:{model}:{target_slot}"
        pipe.hset(ikey, mapping={str(int(z)): f"{lo},{hi}" for z, lo, hi in zip(table["zone_id"], table["lo80"], table["hi80"])})
        pipe.expire(ikey, FORECAST_LOG_TTL_SEC)
    pipe.execute()
