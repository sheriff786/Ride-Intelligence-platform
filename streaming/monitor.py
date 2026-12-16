"""Live view of the marketplace from Redis: busiest zones, free drivers, demand/supply.

    python -m streaming.monitor              refresh every 5 s (Ctrl+C to stop)
    python -m streaming.monitor --once
"""
from __future__ import annotations

import argparse
import time
from datetime import datetime, timezone

from streaming import redis_store


def show(r, zone_names: dict[int, str]) -> None:
    stats = r.hgetall("stream:stats")
    rows = sorted(redis_store.live_table(r), key=lambda x: (-int(x.get("requests_prev_slot", 0)), -int(x.get("requests_slot", 0)),
                                                         -int(x.get("available_drivers", 0))))[:15]
    now = int(stats.get("last_event_ms", 0)) // 1000
    print(f"\nstream time {datetime.fromtimestamp(now, timezone.utc):%Y-%m-%d %H:%M} UTC | "
          f"rides {int(stats.get('ride_events', 0)):,} | driver events {int(stats.get('driver_events', 0)):,} | "
          f"dead letters {int(stats.get('dead_letters', 0)):,} | batches {stats.get('event_batches', 0)}")
    print(f"{'zone':>4}  {'name':28} {'now':>5} {'last 15m':>8} {'free drv':>8} {'ratio':>6}")
    for x in rows:
        z = int(x["zone_id"])
        print(f"{z:>4}  {zone_names.get(z, '')[:28]:28} {x['requests_slot']:>5} {x['requests_prev_slot']:>8} "
              f"{x['available_drivers']:>8} {float(x['demand_supply_ratio']):>6.2f}")


def main() -> None:
    p = argparse.ArgumentParser(prog="python -m streaming.monitor")
    p.add_argument("--once", action="store_true")
    args = p.parse_args()
    from common import lake
    from ml import io

    zones = io.read_parquet(lake.SILVER_ZONES)
    names = dict(zip(zones["zone_id"].astype(int), zones["zone_name"]))
    r = redis_store.client()
    while True:
        show(r, names)
        if args.once:
            break
        time.sleep(5)


if __name__ == "__main__":
    main()
