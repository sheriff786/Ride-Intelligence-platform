"""Load test of the running API under a fast replay clock (Week 6: latency check).

A clock driver moves the serving clock forward one 15-minute slot every `--slot-every`
seconds, the way a 60x replay does (one slot per 15 s). Every slot change makes the
forecasts for the new slot due, so this measures what users see while the models
recompute, not just cache hits. Two ways to send load:

  closed loop (default)  `--concurrency` clients, each sends its next request as soon as the
                         last one returns. Measures capacity (requests/s at saturation);
                         latency there is just concurrency / throughput.
  open loop (`--rate`)   requests arrive on a Poisson schedule at a fixed rate, whatever the
                         server does, and latency is measured from the scheduled send time.
                         This is the latency users see at that traffic, without "coordinated
                         omission" (a slow server silently lowering the load it is given).

The clock is the Redis field `stream:stats.last_event_ms`. It is saved before the test and
restored afterwards, so the dashboards return to where they were. Run it with no replay
running (the stream would move the clock too).

    python -m serving.loadtest                                   defaults below
    python -m serving.loadtest --duration 120 --concurrency 16 --max-p95-ms 100
    API_URL=http://localhost:8000 REDIS_URL=redis://localhost:6379/0 python -m serving.loadtest

Writes reports/loadtest/<label>.json and exits 1 if p95 is above --max-p95-ms (if given).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import threading
import time
from collections import defaultdict
from datetime import datetime, timezone

import httpx
import numpy as np
import pandas as pd

from common.config import ROOT
from streaming import redis_store

SLOT_SEC = 15 * 60
ZONES = [161, 236, 132, 138, 230, 237, 162, 170, 48, 79, 68, 107, 186, 100, 234, 142, 239, 141, 263, 249]

# (weight, label, method, path builder, json body builder)
MIX = [
    (35, "/forecast/{zone_id}", "GET", lambda: f"/forecast/{random.choice(ZONES)}?horizon={random.choice((15, 60))}", None),
    (15, "/forecast", "GET", lambda: "/forecast?horizon=15&top=20", None),
    (15, "/zones/{zone_id}/live", "GET", lambda: f"/zones/{random.choice(ZONES)}/live", None),
    (15, "/rebalance", "GET", lambda: "/rebalance?n=10", None),
    (20, "/eta", "POST", lambda: "/eta",
     lambda: {"pickup_zone_id": random.choice(ZONES), "dropoff_zone_id": random.choice(ZONES)}),
]


def _pick():
    weights = [m[0] for m in MIX]
    return random.choices(MIX, weights=weights)[0]


class ClockDriver(threading.Thread):
    """Moves stream:stats.last_event_ms forward one slot every `every` seconds."""

    def __init__(self, r, start_epoch: int, every: float, stop: threading.Event):
        super().__init__(daemon=True)
        self.r, self.slot, self.every, self.stop = r, start_epoch, every, stop
        self.changes = 0

    def set_clock(self) -> None:
        # 1 minute into the slot: that slot is "now", the one before it is the last complete one.
        self.r.hset("stream:stats", "last_event_ms", (self.slot + 60) * 1000)

    def run(self) -> None:
        self.set_clock()
        while not self.stop.wait(self.every):
            self.slot += SLOT_SEC
            self.set_clock()
            self.changes += 1


def worker(api: str, stop: threading.Event, out: list, lock: threading.Lock) -> None:
    client = httpx.Client(base_url=api, timeout=30)
    local = []
    while not stop.is_set():
        _, label, method, path, body = _pick()
        t0 = time.perf_counter()
        try:
            resp = client.request(method, path(), json=body() if body else None)
            status = resp.status_code
        except httpx.HTTPError:
            status = 0
        local.append((label, (time.perf_counter() - t0) * 1000, status, time.time()))
    with lock:
        out.extend(local)


def open_loop(api: str, rate: float, duration: float, stop: threading.Event, out: list, lock: threading.Lock,
              max_inflight: int = 256) -> None:
    """Poisson arrivals at `rate`/s; latency counts from the scheduled time (queueing included)."""
    from concurrent.futures import ThreadPoolExecutor

    client = httpx.Client(base_url=api, timeout=30, limits=httpx.Limits(max_connections=max_inflight))

    def one(scheduled: float, label: str, method: str, path: str, body):
        try:
            status = client.request(method, path, json=body).status_code
        except httpx.HTTPError:
            status = 0
        with lock:
            out.append((label, (time.perf_counter() - scheduled) * 1000, status, time.time()))

    rng = np.random.default_rng(7)
    with ThreadPoolExecutor(max_workers=max_inflight) as pool:
        t = time.perf_counter()
        end = t + duration
        while t < end and not stop.is_set():
            t += rng.exponential(1 / rate)
            delay = t - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            _, label, method, path, body = _pick()
            pool.submit(one, t, label, method, path(), body() if body else None)


def summarize(samples: list[tuple]) -> dict:
    df = pd.DataFrame(samples, columns=["endpoint", "ms", "status", "t"])

    def stats(g: pd.DataFrame) -> dict:
        ms = g["ms"].to_numpy()
        return {"requests": int(len(g)), "errors": int((g["status"] != 200).sum()),
                "p50_ms": round(float(np.percentile(ms, 50)), 1), "p95_ms": round(float(np.percentile(ms, 95)), 1),
                "p99_ms": round(float(np.percentile(ms, 99)), 1), "max_ms": round(float(ms.max()), 1)}

    span = df["t"].max() - df["t"].min()
    return {"overall": {**stats(df), "throughput_rps": round(len(df) / max(span, 1e-9), 1)},
            "by_endpoint": {ep: stats(g) for ep, g in df.groupby("endpoint")}}


def main() -> None:
    p = argparse.ArgumentParser(prog="python -m serving.loadtest")
    p.add_argument("--api", default=os.environ.get("API_URL", "http://api:8000"))
    p.add_argument("--duration", type=float, default=90, help="seconds of load")
    p.add_argument("--concurrency", type=int, default=16, help="closed loop: parallel clients")
    p.add_argument("--rate", type=float, help="open loop: requests per second (Poisson arrivals)")
    p.add_argument("--slot-every", type=float, default=15, help="wall seconds per 15-min slot (15 = 60x replay; 0 = clock fixed)")
    p.add_argument("--start-local", default="2025-03-17 08:00", help="first slot, New York time (needs 7 days of history in Redis)")
    p.add_argument("--label", default="loadtest", help="report name: reports/loadtest/<label>.json")
    p.add_argument("--max-p95-ms", type=float, help="fail (exit 1) if overall p95 is above this")
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()
    random.seed(args.seed)

    r = redis_store.client()
    saved_clock = r.hget("stream:stats", "last_event_ms")
    start = int(pd.Timestamp(args.start_local, tz="America/New_York").tz_convert("UTC").timestamp())
    httpx.get(f"{args.api}/health", timeout=30).raise_for_status()

    stop, lock, samples = threading.Event(), threading.Lock(), []
    clock = ClockDriver(r, start, args.slot_every if args.slot_every > 0 else 1e9, stop)
    mode = f"open loop at {args.rate:g} req/s" if args.rate else f"closed loop, {args.concurrency} clients"
    print(f"load test ({mode}) for {args.duration:.0f}s against {args.api}; "
          f"a new slot every {args.slot_every:g}s from {args.start_local} (NY)", flush=True)
    try:
        clock.start()
        time.sleep(0.2)
        if args.rate:
            open_loop(args.api, args.rate, args.duration, stop, samples, lock)
            stop.set()
        else:
            threads = [threading.Thread(target=worker, args=(args.api, stop, samples, lock), daemon=True)
                       for _ in range(args.concurrency)]
            for t in threads:
                t.start()
            time.sleep(args.duration)
            stop.set()
            for t in threads:
                t.join(timeout=60)
    finally:
        stop.set()
        if saved_clock is not None:
            r.hset("stream:stats", "last_event_ms", saved_clock)
        print(f"clock restored to {saved_clock}", flush=True)

    report = {"label": args.label, "run_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "settings": {k: v for k, v in vars(args).items() if k not in ("api",)},
              "slot_changes": clock.changes, **summarize(samples)}
    out = ROOT / "reports" / "loadtest" / f"{args.label}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    o = report["overall"]
    print(f"\n{o['requests']:,} requests, {o['throughput_rps']} req/s, {o['errors']} errors, "
          f"{clock.changes} slot changes")
    print(f"{'endpoint':24} {'n':>6} {'p50':>8} {'p95':>8} {'p99':>8} {'max':>8}")
    for ep, s in [("ALL", o), *sorted(report["by_endpoint"].items())]:
        print(f"{ep:24} {s['requests']:>6} {s['p50_ms']:>8} {s['p95_ms']:>8} {s['p99_ms']:>8} {s['max_ms']:>8}")
    print(f"report: {out.relative_to(ROOT)}")
    if args.max_p95_ms is not None and o["p95_ms"] > args.max_p95_ms:
        print(f"FAIL: p95 {o['p95_ms']} ms > {args.max_p95_ms} ms")
        sys.exit(1)


if __name__ == "__main__":
    main()
