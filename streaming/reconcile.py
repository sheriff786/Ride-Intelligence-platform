"""End-to-end check of the real-time path after a replay.

Compares what the simulator sent (.tmp/sim_expected_<day>.json) with what the stream wrote:
  * every zone x 15-min slot: Redis demand count == requests sent;
  * ride and driver events counted by the stream == events sent (valid ones);
  * dead letters == broken events injected;
  * and, for full days, the stream's counts == gold/zone_demand (batch) for the same slots.

    python -m streaming.reconcile [--day 2025-03-17]
"""
from __future__ import annotations

import argparse
import json
import sys

import pandas as pd

from common import lake
from common.config import ROOT
from ml import io
from streaming import redis_store
from streaming.settings import cfg


def main() -> None:
    p = argparse.ArgumentParser(prog="python -m streaming.reconcile")
    p.add_argument("--day", default=cfg()["replay"]["days"][0])
    args = p.parse_args()
    sent = json.loads((ROOT / ".tmp" / f"sim_expected_{args.day}.json").read_text(encoding="utf-8"))
    expected = {tuple(map(int, k.split(":"))): v for k, v in sent["expected"].items()}
    r = redis_store.client()

    pipe = r.pipeline(transaction=False)
    keys = sorted(expected)
    for zone, slot in keys:
        pipe.hget(f"demand:{zone}", str(slot))
    got = {k: int(v or 0) for k, v in zip(keys, pipe.execute())}
    diff = {k: (expected[k], got[k]) for k in keys if expected[k] != got[k]}

    stats = r.hgetall("stream:stats")
    s = sent["stats"]
    checks = [
        ("zone-slot counts match", not diff, f"{len(keys) - len(diff):,}/{len(keys):,} zone-slots equal"
         + (f"; first mismatches {list(diff.items())[:3]}" if diff else "")),
        ("ride events", int(stats.get("ride_events", 0)) == s.get("ride_events", 0),
         f"stream {int(stats.get('ride_events', 0)):,} vs sent {s.get('ride_events', 0):,}"),
        ("driver events", int(stats.get("driver_events", 0)) == s.get("driver_events", 0),
         f"stream {int(stats.get('driver_events', 0)):,} vs sent {s.get('driver_events', 0):,}"),
        ("dead letters", int(stats.get("dead_letters", 0)) == s.get("bad_events", 0),
         f"stream {int(stats.get('dead_letters', 0)):,} vs injected {s.get('bad_events', 0):,}"),
    ]

    slots = {slot for _, slot in keys}
    if len(slots) >= 96:      # a full day: compare with the batch Gold table too
        grid = io.read_parquet(lake.GOLD_ZONE_DEMAND, columns=["zone_id", "slot_start_utc", "requests"])
        grid["slot"] = pd.to_datetime(grid["slot_start_utc"]).astype("datetime64[s]").astype("int64")
        g = grid[grid["slot"].isin(slots) & (grid["requests"] > 0)]
        gold = {(int(z), int(t)): int(c) for z, t, c in zip(g["zone_id"], g["slot"], g["requests"])}
        gdiff = [k for k in set(gold) | set(got) if gold.get(k, 0) != got.get(k, 0)]
        checks.append(("stream == batch Gold", not gdiff,
                       f"{len(gold):,} non-empty zone-slots; {len(gdiff)} differ"))

    ok = True
    for name, passed, detail in checks:
        ok &= passed
        print(f"  {'PASS' if passed else 'FAIL'}  {name}: {detail}")
    print(f"served {s.get('served', 0):,}, unserved {s.get('unserved', 0):,} "
          f"({s.get('unserved', 0) / max(s.get('ride_events', 1), 1):.1%}) with {cfg()['fleet']['drivers']:,} drivers")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
