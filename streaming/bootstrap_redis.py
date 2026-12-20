"""Load the 8 days of 15-min demand before the first replay day from gold/zone_demand into
Redis, so lag features (up to 1 week back) exist from the first live minute.

    python -m streaming.bootstrap_redis            load history
    python -m streaming.bootstrap_redis --reset    also clear all live state first
"""
from __future__ import annotations

import argparse

import pandas as pd

from common import lake
from ml import io
from streaming import redis_store
from streaming.settings import cfg

STATE_PATTERNS = ["demand:*", "driver:*", "drivers:available:*", "live:*", "stream:stats", "trip:*", "dispatch:*",
                  "forecast:*", "forecast_iv:*", "accuracy:*"]          # Week 5 forecast log + live accuracy belong to the replay


def reset(r) -> int:
    n = 0
    for pattern in STATE_PATTERNS:
        keys = list(r.scan_iter(pattern, count=1000))
        for i in range(0, len(keys), 500):
            n += r.delete(*keys[i:i + 500])
    return n


def main() -> None:
    p = argparse.ArgumentParser(prog="python -m streaming.bootstrap_redis")
    p.add_argument("--reset", action="store_true")
    args = p.parse_args()
    r = redis_store.client()
    if args.reset:
        print(f"reset: deleted {reset(r)} keys")

    first = pd.Timestamp(cfg()["replay"]["days"][0])
    start = first - pd.Timedelta(days=cfg()["redis"]["history_days"])
    grid = io.read_parquet(lake.GOLD_ZONE_DEMAND, columns=["zone_id", "slot_start_utc", "slot_start_local", "requests"])
    hist = grid[(grid["slot_start_local"] >= start) & (grid["slot_start_local"] < first)]
    epochs = pd.to_datetime(hist["slot_start_utc"]).astype("datetime64[s]").astype("int64")
    n = redis_store.write_demand(r, zip(hist["zone_id"].astype(int), epochs, hist["requests"].astype(int)))
    print(f"bootstrap: {n:,} zone-slots ({start.date()} .. {first.date()} local, {hist['requests'].sum():,} requests) "
          f"-> Redis demand:*; memory {r.info('memory')['used_memory_human']}")


if __name__ == "__main__":
    main()
