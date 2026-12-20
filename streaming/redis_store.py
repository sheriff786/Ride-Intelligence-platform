"""Redis layout of the online feature store, and the only code that reads or writes it.

    demand:{zone}               hash  slot start (UTC epoch s) -> ride requests in that 15-min slot
    drivers:available:{zone}    set   ids of drivers currently free in the zone
    driver:{id}                 hash  status, zone_id, event_ms, ride_id (latest event wins)
    trip:{ride_id}              hash  pickup_zone_id, dropoff_zone_id, request_ms from the request;
                                      driver_id, en_route_ms, on_trip_ms, completed_ms from the
                                      driver events that were applied (expires after TRIP_TTL_SEC)
    live:{zone}                 hash  slot_start, requests_slot, requests_prev_slot,
                                      available_drivers, demand_supply_ratio, updated_at
    stream:stats                hash  batches, ride events, driver events, dead letters,
                                      last event time (the stream's "now" during a replay)

Writes are idempotent: a window count is overwritten with its latest total (Spark update
mode), and a driver event older than the one stored is ignored, so replays and retries are
safe. The Week 4 API reads demand history from here to build the same lag features the
model was trained on (ml/features.py).
"""
from __future__ import annotations

import time
from collections.abc import Iterable

import redis

from streaming.events import MAX_ZONE, MIN_ZONE
from streaming.settings import cfg, redis_url

SLOT_SEC = 15 * 60
TRIP_TTL_SEC = 6 * 3600          # wall-clock: long enough for any trip in a 60x replay
ZONES = range(MIN_ZONE, MAX_ZONE + 1)


def client() -> redis.Redis:
    return redis.Redis.from_url(redis_url(), decode_responses=True)


# ------------------------------------------------------------------ demand counts
def write_demand(r: redis.Redis, rows: Iterable[tuple[int, int, int]]) -> int:
    """rows: (zone_id, slot_start_epoch, count). Overwrites: the latest total wins."""
    pipe, n = r.pipeline(transaction=False), 0
    for zone, slot, count in rows:
        pipe.hset(f"demand:{zone}", str(int(slot)), int(count))
        n += 1
    pipe.execute()
    return n


def trim_demand(r: redis.Redis, now_epoch: int) -> int:
    """Drop slots older than `history_days` before now (event time)."""
    oldest = now_epoch - cfg()["redis"]["history_days"] * 86400
    removed = 0
    for zone in ZONES:
        stale = [f for f in r.hkeys(f"demand:{zone}") if int(f) < oldest]
        if stale:
            removed += r.hdel(f"demand:{zone}", *stale)
    return removed


def demand_history(r: redis.Redis, zone: int, last_slot: int, n_slots: int) -> list[int]:
    """Counts for the n_slots slots ending at last_slot (oldest first); missing slot = 0."""
    fields = [str(last_slot - SLOT_SEC * k) for k in range(n_slots - 1, -1, -1)]
    return [int(v) if v is not None else 0 for v in r.hmget(f"demand:{zone}", fields)]


# ------------------------------------------------------------------ trips
def write_trips(r: redis.Redis, rows: Iterable[dict]) -> int:
    """rows: ride_requested events as {ride_id, pickup_zone_id, dropoff_zone_id, request_ms}.
    The fleet view reads them to know where a busy driver is heading."""
    pipe, n = r.pipeline(transaction=False), 0
    for x in rows:
        key = f"trip:{x['ride_id']}"
        pipe.hset(key, mapping={"pickup_zone_id": int(x["pickup_zone_id"]),
                                "dropoff_zone_id": int(x["dropoff_zone_id"]), "request_ms": int(x["request_ms"])})
        pipe.expire(key, TRIP_TTL_SEC)
        n += 1
        if n % 5000 == 0:
            pipe.execute()
    pipe.execute()
    return n


# ------------------------------------------------------------------ driver supply
def apply_driver_events(r: redis.Redis, events: list[dict]) -> int:
    """events: latest driver_status per driver in a micro-batch, with event_ms.
    Moves each driver between zone availability sets; older-than-stored events are ignored.
    Also stamps the driver's trip: en_route/on_trip on the event's ride, completed on the
    ride the driver had before becoming available."""
    if not events:
        return 0
    pipe = r.pipeline(transaction=False)
    for e in events:
        pipe.hmget(f"driver:{e['driver_id']}", "event_ms", "zone_id", "status", "ride_id")
    current = pipe.execute()

    pipe, applied = r.pipeline(transaction=False), 0
    for e, (event_ms, zone, status, prev_ride) in zip(events, current):
        if event_ms is not None and int(event_ms) > e["event_ms"]:
            continue                                   # out of order: a newer state is stored
        ride = e.get("ride_id")
        if e["status"] in ("en_route", "on_trip") and ride:
            pipe.hset(f"trip:{ride}", mapping={"driver_id": e["driver_id"], f"{e['status']}_ms": e["event_ms"]})
            pipe.expire(f"trip:{ride}", TRIP_TTL_SEC)
        elif e["status"] == "available" and prev_ride:
            pipe.hset(f"trip:{prev_ride}", "completed_ms", e["event_ms"])
            pipe.expire(f"trip:{prev_ride}", TRIP_TTL_SEC)
        if zone is not None and status == "available":
            pipe.srem(f"drivers:available:{zone}", e["driver_id"])
        if e["status"] == "available":
            pipe.sadd(f"drivers:available:{e['zone_id']}", e["driver_id"])
        pipe.hset(f"driver:{e['driver_id']}", mapping={
            "status": e["status"], "zone_id": e["zone_id"], "event_ms": e["event_ms"], "ride_id": e.get("ride_id") or ""})
        applied += 1
    pipe.execute()
    return applied


# ------------------------------------------------------------------ live snapshot + stats
def refresh_live(r: redis.Redis) -> None:
    """Per zone: requests in the current and previous slot, free drivers, demand/supply ratio.
    'Current' is the slot of the newest event seen, so it also works for historical replays."""
    now_ms = int(r.hget("stream:stats", "last_event_ms") or 0)
    if not now_ms:
        return
    slot = (now_ms // 1000) // SLOT_SEC * SLOT_SEC
    pipe = r.pipeline(transaction=False)
    for zone in ZONES:
        pipe.hmget(f"demand:{zone}", str(slot), str(slot - SLOT_SEC))
        pipe.scard(f"drivers:available:{zone}")
    res = pipe.execute()
    pipe = r.pipeline(transaction=False)
    for i, zone in enumerate(ZONES):
        cur, prev = (int(v) if v else 0 for v in res[2 * i])
        free = int(res[2 * i + 1])
        pipe.hset(f"live:{zone}", mapping={
            "slot_start": slot, "requests_slot": cur, "requests_prev_slot": prev, "available_drivers": free,
            "demand_supply_ratio": round(prev / max(free, 1), 3),   # last full slot vs free drivers now
            "updated_at": int(time.time())})
    pipe.execute()


def bump_stats(r: redis.Redis, **counters: int) -> None:
    pipe = r.pipeline(transaction=False)
    for k, v in counters.items():
        if k == "last_event_ms":
            pipe.eval("local c = tonumber(redis.call('HGET', KEYS[1], 'last_event_ms') or '0') "
                      "if tonumber(ARGV[1]) > c then redis.call('HSET', KEYS[1], 'last_event_ms', ARGV[1]) end",
                      1, "stream:stats", int(v))
        elif v:
            pipe.hincrby("stream:stats", k, int(v))
    pipe.hset("stream:stats", "updated_at", int(time.time()))
    pipe.execute()


def live_table(r: redis.Redis) -> list[dict]:
    pipe = r.pipeline(transaction=False)
    for zone in ZONES:
        pipe.hgetall(f"live:{zone}")
    return [{"zone_id": z, **row} for z, row in zip(ZONES, pipe.execute()) if row]
