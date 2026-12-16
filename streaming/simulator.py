"""Marketplace simulator: replays a real NYC day as live Kafka events.

Demand is real: every request from the replay day (streaming.prepare_replay) is sent as a
`ride_requested` event at its original time, so the stream's 15-min counts must equal
gold/zone_demand. Supply is simulated, because TLC does not publish driver positions:

  * a fleet of `fleet.drivers` drivers starts spread like the first hour's pickups;
  * each request takes the free driver in the pickup zone, else in the nearest zones
    (by centroid, up to `fleet.match_radius_zones`); if none is free it goes unserved;
  * the driver goes `en_route` at request time, `on_trip` at the real pickup time and
    `available` in the real drop-off zone at the real drop-off time.

`replay.bad_event_rate` extra broken events (bad JSON, unknown zone, missing field, bad
status) are mixed in to exercise the dead-letter path; they never replace real events.
Time runs `replay.speed` times faster than real time (0 = as fast as possible).

    python -m streaming.simulator                          replay.days from configs/streaming.yaml
    python -m streaming.simulator --speed 0 --hours 2      first 2 hours, no pacing (tests)
"""
from __future__ import annotations

import argparse
import heapq
import io
import json
import random
import time
import uuid
from collections import Counter, defaultdict
from datetime import timedelta

import numpy as np
import pandas as pd

from common import lake
from common.config import ROOT
from ml import io as lake_io
from ml.features import haversine_km
from streaming import events
from streaming.prepare_replay import replay_key
from streaming.settings import bootstrap, cfg, topic

SLOT_SEC = 15 * 60
FALLBACK_PICKUP = timedelta(minutes=4)
FALLBACK_TRIP = timedelta(minutes=15)


class Fleet:
    """Free drivers per zone and nearest-zone matching. Pure Python: unit-tested directly."""

    def __init__(self, nearest: dict[int, list[int]]):
        self.nearest = nearest
        self.free: dict[int, list[str]] = defaultdict(list)
        self.zone_of: dict[str, int] = {}

    def place(self, driver_id: str, zone: int) -> None:
        self.free[zone].append(driver_id)
        self.zone_of[driver_id] = zone

    def match(self, pickup_zone: int) -> tuple[str, int] | None:
        """Take a free driver from the pickup zone or the nearest zone that has one."""
        for zone in self.nearest.get(pickup_zone, [pickup_zone]):
            if self.free[zone]:
                return self.free[zone].pop(), zone
        return None

    def available_count(self) -> int:
        return sum(len(v) for v in self.free.values())


def nearest_zones(zones: pd.DataFrame, k: int) -> dict[int, list[int]]:
    z = zones.dropna(subset=["centroid_lat"]).query("1 <= zone_id <= 263")
    ids, lat, lon = z["zone_id"].to_numpy(), z["centroid_lat"].to_numpy(), z["centroid_lon"].to_numpy()
    out = {}
    for i, zid in enumerate(ids):
        d = haversine_km(np.full(len(ids), lat[i]), np.full(len(ids), lon[i]), lat, lon)
        out[int(zid)] = [int(x) for x in ids[np.argsort(d)[:k]]]
    return out


def ride_times(row) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Pickup and drop-off for the driver simulation; repairs missing or impossible times."""
    req = row.request_ts
    pickup = row.pickup_ts if pd.notna(row.pickup_ts) and row.pickup_ts >= req else req + FALLBACK_PICKUP
    dropoff = row.dropoff_ts
    if pd.isna(dropoff) or dropoff <= pickup or dropoff - pickup > timedelta(hours=3):
        dropoff = pickup + FALLBACK_TRIP
    return pickup, dropoff


def corrupt(event: dict, rng: random.Random) -> bytes:
    kind = rng.choice(["malformed_json", "zone_out_of_range", "missing_field", "bad_status"])
    bad = dict(event, event_id=str(uuid.uuid4()))
    if kind == "malformed_json":
        return json.dumps(bad)[:-7].encode()
    if kind == "zone_out_of_range":
        bad["pickup_zone_id" if bad["event_type"] == "ride_requested" else "zone_id"] = 999
    elif kind == "missing_field":
        bad.pop("event_time")
    else:
        bad["event_type"], bad["status"] = "driver_status", "teleporting"
        bad.setdefault("driver_id", "D-bad")
        bad.setdefault("zone_id", 1)
        bad.setdefault("ride_id", None)
    return json.dumps(bad).encode()


def load_day(day: str) -> pd.DataFrame:
    body = lake.client().get_object(Bucket=lake.settings().bucket, Key=replay_key(day))["Body"].read()
    df = pd.read_parquet(io.BytesIO(body))
    for c in ("request_ts", "driver_arrival_ts", "pickup_ts", "dropoff_ts"):
        df[c] = pd.to_datetime(df[c], utc=True)
    return df.sort_values("request_ts").reset_index(drop=True)


def run(day: str, speed: float, hours: float | None, producer, rng: random.Random) -> dict:
    f, r = cfg()["fleet"], cfg()["replay"]
    df = load_day(day)
    t0 = df["request_ts"].iloc[0].floor("15min")
    if hours:
        df = df[df["request_ts"] < t0 + timedelta(hours=hours)]
    fleet = Fleet(nearest_zones(lake_io.read_parquet(lake.SILVER_ZONES), f["match_radius_zones"]))

    first_hour = df[df["request_ts"] < t0 + timedelta(hours=1)]["pickup_zone_id"].to_numpy()
    topics = {"ride": topic("ride_requests"), "driver": topic("driver_status")}
    stats, expected = Counter(), Counter()

    def produce(t: str, key: str, value: bytes) -> None:
        while True:
            try:
                producer.produce(t, key=key.encode(), value=value)
                break
            except BufferError:                      # local queue full: let it drain, then retry
                producer.poll(0.5)
        stats["sent"] += 1
        if stats["sent"] % 5000 == 0:
            producer.poll(0)

    def send(kind: str, key: str, event: dict) -> None:
        produce(topics[kind], key, json.dumps(event).encode())
        stats[f"{kind}_events"] += 1
        if rng.random() < r["bad_event_rate"]:
            produce(topics[kind], key, corrupt(event, rng))
            stats["bad_events"] += 1

    start_ts = t0 - timedelta(seconds=1)
    for i in range(f["drivers"]):
        zone = int(first_hour[rng.randrange(len(first_hour))])
        did = f"D{i:05d}"
        fleet.place(did, zone)
        send("driver", did, events.driver_status(str(uuid.uuid4()), start_ts, did, "available", zone))

    pending: list[tuple] = []          # (time, seq, driver_id, status, zone, ride_id)
    seq = 0
    wall0 = time.monotonic()
    next_report = t0 + timedelta(hours=1)

    def pace(ts) -> None:
        if speed > 0:
            ahead = (ts - t0).total_seconds() / speed - (time.monotonic() - wall0)
            if ahead > 0.005:
                time.sleep(ahead)

    def flush_until(ts) -> None:
        nonlocal seq
        while pending and pending[0][0] <= ts:
            when, _, did, status, zone, ride_id = heapq.heappop(pending)
            pace(when)
            send("driver", did, events.driver_status(str(uuid.uuid4()), when, did, status, zone, ride_id))
            if status == "available":
                fleet.place(did, zone)

    for row in df.itertuples(index=False):
        ts = row.request_ts
        flush_until(ts)
        pace(ts)
        zone = int(row.pickup_zone_id)
        send("ride", str(zone), events.ride_requested(str(uuid.uuid4()), ts, row.ride_id, zone,
                                                      int(row.dropoff_zone_id), bool(row.shared_request),
                                                      bool(row.accessibility_flag)))
        expected[(zone, int(ts.timestamp()) // SLOT_SEC * SLOT_SEC)] += 1

        match = fleet.match(zone)
        if match is None:
            stats["unserved"] += 1
        else:
            did, from_zone = match
            stats["served"] += 1
            pickup, dropoff = ride_times(row)
            drop_zone = int(row.dropoff_zone_id) if 1 <= row.dropoff_zone_id <= 263 else zone
            send("driver", did, events.driver_status(str(uuid.uuid4()), ts, did, "en_route", from_zone, row.ride_id))
            for when, status, z in ((pickup, "on_trip", zone), (dropoff, "available", drop_zone)):
                seq += 1
                heapq.heappush(pending, (when, seq, did, status, z, row.ride_id if status != "available" else None))

        if ts >= next_report:
            producer.poll(0)
            print(f"  {day} {ts.tz_convert('America/New_York'):%H:%M} local | requests {stats['ride_events']:,} | "
                  f"served {stats['served']:,} unserved {stats['unserved']:,} | free drivers {fleet.available_count():,} "
                  f"| bad {stats['bad_events']} | {time.monotonic() - wall0:.0f}s", flush=True)
            next_report += timedelta(hours=1)

    # Full day: let every trip finish. Partial replay (--hours): stop at the cut-off, so the
    # stream's clock ends there too.
    flush_until(t0 + timedelta(hours=hours) if hours else df["request_ts"].iloc[-1] + timedelta(hours=3))
    producer.flush(60)
    stats["wall_sec"] = round(time.monotonic() - wall0, 1)
    return {"day": day, "stats": dict(stats),
            "expected": {f"{z}:{s}": c for (z, s), c in expected.items()}}


class NullProducer:
    """--dry-run: same simulation, nothing sent (for sizing the fleet)."""

    def produce(self, *a, **k): ...
    def poll(self, *a): ...
    def flush(self, *a): ...


def main() -> None:
    from confluent_kafka import Producer

    p = argparse.ArgumentParser(prog="python -m streaming.simulator")
    p.add_argument("--days", nargs="*")
    p.add_argument("--speed", type=float)
    p.add_argument("--hours", type=float, help="replay only the first N hours of each day")
    p.add_argument("--drivers", type=int, help="fleet size (default fleet.drivers)")
    p.add_argument("--dry-run", action="store_true", help="simulate without sending to Kafka")
    args = p.parse_args()
    if args.drivers:
        cfg()["fleet"]["drivers"] = args.drivers
    r = cfg()["replay"]
    speed = r["speed"] if args.speed is None else args.speed
    producer = NullProducer() if args.dry_run else Producer({
        "bootstrap.servers": bootstrap(), "linger.ms": 50, "compression.type": "zstd",
        "acks": "all", "enable.idempotence": True, "queue.buffering.max.messages": 500000})
    rng = random.Random(r["seed"])
    for day in args.days or r["days"]:
        print(f"replaying {day} at {'max' if not speed else f'{speed:g}x'} speed"
              f"{f', first {args.hours:g} h' if args.hours else ''} -> {bootstrap()}")
        result = run(day, speed, args.hours, producer, rng)
        path = ROOT / ".tmp" / f"sim_expected_{day}{'_dryrun' if args.dry_run else ''}.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(result), encoding="utf-8")
        s = result["stats"]
        print(f"done {day}: {s.get('ride_events', 0):,} ride events, {s.get('driver_events', 0):,} driver events, "
              f"{s.get('bad_events', 0):,} bad events, served {s.get('served', 0):,}, unserved {s.get('unserved', 0):,}, "
              f"{s['wall_sec']}s -> {path.name}")


if __name__ == "__main__":
    main()
