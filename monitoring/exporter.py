"""Platform exporter (Week 5): stream, Kafka, marketplace and live model accuracy for Prometheus.

    python -m monitoring.exporter            http://localhost:9100/metrics   (make exporter)

Two parts:

* A background loop (every 5 s) that
    - warms the API forecasts for each horizon, so every slot's forecast is computed and
      logged (`forecast:{model}:{slot}`, serving/metrics.py) even with no user traffic;
    - scores every logged forecast whose target slot is over (slot end + stream watermark)
      against the actual count in `demand:{zone}`, and stores the result in
      `accuracy:{model}` (hash: slot -> JSON). That is the live MAE: the same metric as the
      model's test MAE, on data the model has never seen.
* A collector that, at each Prometheus scrape, reads Redis / Kafka / the API and returns
  fresh values (no stale caches).

Drift alerting uses model_live_error_ratio: live absolute error over the last 8 slots divided by the
error the held-out test predicts for the same hours of day (test WAPE by hour x actual volume).
"""
from __future__ import annotations

import functools
import json
import logging
import os
import pathlib
import threading
import time
import urllib.request

import pandas as pd
from prometheus_client import start_http_server
from prometheus_client.core import REGISTRY, CounterMetricFamily, GaugeMetricFamily

from streaming import redis_store
from streaming.settings import bootstrap, cfg, topic

log = logging.getLogger("exporter")

API_URL = os.environ.get("API_URL", "http://api:8000")
PORT = int(os.environ.get("EXPORTER_PORT", "9100"))
LOOP_SEC = 5
SLOT_SEC = redis_store.SLOT_SEC
WATERMARK_SEC = 10 * 60          # configs/streaming.yaml stream.watermark: late events still land
ROLLING_SLOTS = 8                # live MAE averaged over the last 2 hours of slots
ACCURACY_TTL_SEC = 2 * 86400
DEMAND_MODELS = ("demand_h1", "demand_h4")
HORIZONS = (15, 60)


# ------------------------------------------------------------------ helpers
def api_get(path: str, timeout: float = 10.0) -> dict | None:
    try:
        with urllib.request.urlopen(f"{API_URL}{path}", timeout=timeout) as resp:
            return json.loads(resp.read())
    except Exception as exc:                                   # API down or restarting
        log.debug("api %s failed: %s", path, exc)
        return None


def stream_now_s(r) -> int:
    return int(r.hget("stream:stats", "last_event_ms") or 0) // 1000


def score_forecasts(r, model: str, now_s: int) -> int:
    """Score logged forecasts whose target slot is final. Returns how many were scored."""
    done = r.hkeys(f"accuracy:{model}")
    scored = 0
    for key in r.scan_iter(f"forecast:{model}:*", count=500):
        slot = int(key.rsplit(":", 1)[1])
        if slot + SLOT_SEC + WATERMARK_SEC > now_s or str(slot) in done:
            continue                                           # not final yet, or already scored
        fc = {int(z): float(v) for z, v in r.hgetall(key).items()}
        pipe = r.pipeline(transaction=False)
        for z in fc:
            pipe.hget(f"demand:{z}", str(slot))
        actual = [int(v) if v is not None else 0 for v in pipe.execute()]
        pred = list(fc.values())
        errors = [abs(p - a) for p, a in zip(pred, actual)]
        result = {"mae": round(sum(errors) / len(errors), 4), "zones": len(errors), "abs_err": round(sum(errors), 2),
                  "forecast_total": round(sum(pred), 1), "actual_total": sum(actual)}
        iv = r.hgetall(f"forecast_iv:{model}:{slot}")
        if iv:                                                 # share of zones inside their 80% interval
            by_zone = dict(zip(fc, actual))
            inside = [float(v.split(",")[0]) <= by_zone[int(z)] <= float(v.split(",")[1])
                      for z, v in iv.items() if int(z) in by_zone]
            result["coverage_80"] = round(sum(inside) / len(inside), 4) if inside else None
        r.hset(f"accuracy:{model}", str(slot), json.dumps(result))
        r.expire(f"accuracy:{model}", ACCURACY_TTL_SEC)
        scored += 1
    return scored


@functools.lru_cache
def test_wape_by_hour(model: str) -> dict[int, float]:
    """Held-out test WAPE per New York hour of day, from the training report (reports/ml/<model>.json)."""
    p = pathlib.Path(__file__).resolve().parents[1] / "reports" / "ml" / f"{model}.json"
    if not p.exists():
        return {}
    return {int(h): float(v) for h, v in json.loads(p.read_text(encoding="utf-8")).get("test_wape_by_hour", {}).items()}


def error_ratio(model: str, hist: list[tuple[int, dict]]) -> float | None:
    """Live absolute error / the error the test set predicts for the same hours and volume.

    expected = sum over slots of test_WAPE[hour of slot] * actual requests. 1.0 = as tested;
    hour-matched so quiet nights and busy rush hours are judged fairly (raw MAE scales with volume)."""
    wape = test_wape_by_hour(model)
    if not wape or not hist:
        return None
    hours = pd.to_datetime([s for s, _ in hist], unit="s", utc=True).tz_convert("America/New_York").hour
    expected = sum(wape.get(int(h), 0.0) * x["actual_total"] for h, (_, x) in zip(hours, hist))
    actual = sum(x.get("abs_err", x["mae"] * x["zones"]) for _, x in hist)
    return actual / expected if expected > 0 else None


def accuracy_history(r, model: str) -> list[tuple[int, dict]]:
    return sorted((int(s), json.loads(v)) for s, v in r.hgetall(f"accuracy:{model}").items())


def driver_counts(r) -> dict[str, int]:
    """free = in an availability set; busy = latest status says on a trip."""
    pipe = r.pipeline(transaction=False)
    for z in redis_store.ZONES:
        pipe.scard(f"drivers:available:{z}")
    free = sum(pipe.execute())
    keys = list(r.scan_iter("driver:*", count=5000))
    pipe = r.pipeline(transaction=False)
    for k in keys:
        pipe.hget(k, "status")
    statuses = pipe.execute()
    return {"free": free, "busy": sum(s not in (None, "available", "offline") for s in statuses),
            "known": len(keys)}


def kafka_end_offsets() -> dict[str, int]:
    from confluent_kafka import Consumer, TopicPartition
    c = Consumer({"bootstrap.servers": bootstrap(), "group.id": "ride-exporter", "enable.auto.commit": False})
    try:
        out = {}
        for key, spec in cfg()["kafka"]["topics"].items():
            name = topic(key)
            out[name] = sum(c.get_watermark_offsets(TopicPartition(name, p), timeout=5)[1]
                            for p in range(spec["partitions"]))
        return out
    finally:
        c.close()


# ------------------------------------------------------------------ background loop
def loop(r) -> None:
    while True:
        try:
            for h in HORIZONS:
                api_get(f"/forecast?horizon={h}&top=1", timeout=30)     # computes + logs each new slot
            now_s = stream_now_s(r)
            if now_s:
                for m in DEMAND_MODELS:
                    n = score_forecasts(r, m, now_s)
                    if n:
                        log.info("scored %d slot(s) for %s", n, m)
        except Exception:
            log.exception("loop iteration failed")
        time.sleep(LOOP_SEC)


# ------------------------------------------------------------------ scrape-time collector
class PlatformCollector:
    def __init__(self, r):
        self.r = r

    def collect(self):
        r = self.r
        up = GaugeMetricFamily("exporter_source_up", "1 if the source answered this scrape", labels=["source"])

        # stream counters (Spark foreachBatch writes them, streaming/redis_store.bump_stats)
        try:
            s = r.hgetall("stream:stats")
            ev = CounterMetricFamily("stream_events", "Events processed by the stream", labels=["kind"])
            for kind, field in (("ride", "ride_events"), ("driver", "driver_events"), ("dead_letter", "dead_letters")):
                ev.add_metric([kind], float(s.get(field, 0)))
            yield ev
            yield CounterMetricFamily("stream_batches", "Micro-batches with events", value=float(s.get("event_batches", 0)))
            # absent right after a reset: report nothing rather than epoch 0 ("63 years ago")
            if s.get("last_event_ms"):
                yield GaugeMetricFamily("stream_event_time_seconds", "Newest event time seen (UTC epoch s)",
                                        value=int(s["last_event_ms"]) / 1000)
            if s.get("updated_at"):
                yield GaugeMetricFamily("stream_last_update_age_seconds", "Wall seconds since the stream last wrote",
                                        value=max(0.0, time.time() - float(s["updated_at"])))
            up.add_metric(["redis"], 1)
        except Exception:
            up.add_metric(["redis"], 0)

        # Kafka: produced messages per topic (sum of partition end offsets)
        try:
            prod = CounterMetricFamily("kafka_topic_messages", "Messages written to the topic", labels=["topic"])
            for name, off in kafka_end_offsets().items():
                prod.add_metric([name], float(off))
            yield prod
            up.add_metric(["kafka"], 1)
        except Exception:
            up.add_metric(["kafka"], 0)

        # marketplace
        try:
            d = driver_counts(r)
            drv = GaugeMetricFamily("market_drivers", "Drivers by state", labels=["state"])
            drv.add_metric(["free"], d["free"])
            drv.add_metric(["busy"], d["busy"])
            yield drv
            live = redis_store.live_table(r)
            yield GaugeMetricFamily("market_requests_last_slot", "Ride requests in the last complete 15-min slot",
                                    value=sum(int(x.get("requests_prev_slot", 0)) for x in live))
        except Exception:
            log.exception("marketplace metrics failed")
        fc = api_get("/forecast?horizon=15&top=263")
        up.add_metric(["api"], 1 if fc else 0)
        if fc:
            pipe = r.pipeline(transaction=False)
            for z in fc["zones"]:
                pipe.scard(f"drivers:available:{z['zone_id']}")
            gap = [z["forecast_requests"] - free for z, free in zip(fc["zones"], pipe.execute())]
            yield GaugeMetricFamily("market_forecast_shortfall", "Sum over zones of (15-min forecast - free drivers)+",
                                    value=round(sum(g for g in gap if g > 0), 1))
            yield GaugeMetricFamily("market_idle_surplus", "Sum over zones of (free drivers - 15-min forecast)+",
                                    value=round(-sum(g for g in gap if g < 0), 1))
            yield GaugeMetricFamily("market_zones_undersupplied", "Zones whose 15-min forecast exceeds free drivers",
                                    value=sum(g > 0 for g in gap))
            yield GaugeMetricFamily("market_forecast_requests", "City-wide 15-min demand forecast",
                                    value=fc["total_forecast_requests"])

        # live model accuracy
        last = GaugeMetricFamily("model_live_mae", "MAE of the most recent scored slot", labels=["model"])
        avg = GaugeMetricFamily("model_live_mae_avg", f"Mean live MAE, last {ROLLING_SLOTS} scored slots", labels=["model"])
        ratio = GaugeMetricFamily("model_live_error_ratio", f"Live abs error / test error at the same hours, last {ROLLING_SLOTS} slots "
                                  "(1.0 = as tested)", labels=["model"])
        n = GaugeMetricFamily("model_scored_slots", "Slots scored so far", labels=["model"])
        for m in DEMAND_MODELS:
            hist = accuracy_history(r, m)
            n.add_metric([m], len(hist))
            if not hist:
                continue
            last.add_metric([m], hist[-1][1]["mae"])
            mean = sum(x["mae"] for _, x in hist[-ROLLING_SLOTS:]) / len(hist[-ROLLING_SLOTS:])
            avg.add_metric([m], mean)
            er = error_ratio(m, hist[-ROLLING_SLOTS:])
            if er is not None:
                ratio.add_metric([m], er)
        yield from (last, avg, ratio, n, up)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    r = redis_store.client()
    REGISTRY.register(PlatformCollector(r))
    start_http_server(PORT)
    log.info("exporter on :%d, api %s", PORT, API_URL)
    threading.Thread(target=loop, args=(r,), daemon=True).start()
    while True:
        time.sleep(3600)


if __name__ == "__main__":
    main()
