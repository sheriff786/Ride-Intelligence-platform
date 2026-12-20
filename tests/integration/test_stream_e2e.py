"""End-to-end test of the real-time path: Kafka -> Spark Structured Streaming -> Redis.

Runs the real streaming job (streaming/spark/zone_stream.py) against the real broker and
Redis, isolated from any live replay:

    topics       it-ride-requests, it-driver-status, it-dead-letter   (KAFKA_TOPIC_PREFIX)
    Redis        database 15                                           (REDIS_URL)
    checkpoints  .tmp/checkpoints/integration                          (STREAM_CHECKPOINT_DIR)

Phase 1 sends a hand-made set of events with known answers: ride counts per zone and
15-min slot, driver moves, and one broken event of each kind. Phase 2 restarts the job from
its checkpoint and sends more, including one event too late for the watermark, one late
but still inside it, and a driver event older than the stored state.

    make integration          (inside the pipeline container; needs `make stream-up`)
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timedelta, timezone

import pytest

pytestmark = pytest.mark.integration

ENV = {
    "KAFKA_TOPIC_PREFIX": "it-",
    "REDIS_URL": os.environ.get("IT_REDIS_URL", "redis://redis:6379/15"),
    "STREAM_CHECKPOINT_DIR": ".tmp/checkpoints/integration",
    "KAFKA_BOOTSTRAP": os.environ.get("KAFKA_BOOTSTRAP", "kafka:9092"),
}
os.environ.update(ENV)                                 # before importing streaming.* (cached settings)

from common.config import ROOT  # noqa: E402
from streaming import events as E  # noqa: E402
from streaming import redis_store  # noqa: E402
from streaming.settings import bootstrap, cfg, topic  # noqa: E402

T0 = datetime(2025, 3, 20, 10, 0, tzinfo=timezone.utc)          # slot A 10:00, B 10:15, C 10:30, D 10:45
SLOT = {k: int((T0 + timedelta(minutes=15 * i)).timestamp()) for i, k in enumerate("ABCD")}


def at(minutes: float) -> datetime:
    return T0 + timedelta(minutes=minutes)


# ------------------------------------------------------------------ the events and their answers
def phase1() -> tuple[list[tuple[str, str, bytes]], dict]:
    msgs, n = [], 0

    def ride(minute, zone):
        nonlocal n
        n += 1
        ev = E.ride_requested(f"r{n}", at(minute), f"ride{n}", zone, 132)
        msgs.append(("ride_requests", str(zone), json.dumps(ev).encode()))

    def driver(minute, driver_id, status, zone):
        nonlocal n
        n += 1
        ev = E.driver_status(f"d{n}", at(minute), driver_id, status, zone)
        msgs.append(("driver_status", driver_id, json.dumps(ev).encode()))

    for m in (0, 2, 4, 7, 14):
        ride(m, 161)                                   # 161: 5 in A
    for m in (16, 20, 29):
        ride(m, 161)                                   # 161: 3 in B
    ride(1, 236), ride(9, 236)                         # 236: 2 in A
    for m in (30, 31, 40, 44):
        ride(m, 236)                                   # 236: 4 in C
    ride(22, 132)                                      # 132: 1 in B

    driver(1, "D1", "available", 161)
    driver(5, "D1", "on_trip", 161)                    # D1 busy: not available anywhere
    driver(0, "D2", "en_route", 236)
    driver(2, "D2", "available", 236)                  # newest D2 event wins
    driver(10, "D3", "available", 132)

    good = json.loads(msgs[0][2])
    bad = [
        ("ride_requests", "x", b"{not json", "malformed_json"),
        ("ride_requests", "x", json.dumps({**good, "event_id": "b2", "pickup_zone_id": 999}).encode(), "zone_out_of_range"),
        ("driver_status", "x", json.dumps({k: v for k, v in E.driver_status("b3", at(3), "D9", "available", 161).items()
                                            if k != "event_time"}).encode(), "missing_event_time"),
        ("driver_status", "x", json.dumps(E.driver_status("b4", at(3), "D9", "teleporting", 161)).encode(), "unknown_status"),
        ("ride_requests", "x", json.dumps({**good, "event_id": "b5", "event_type": "ride_cancelled"}).encode(), "unknown_event_type"),
    ]
    msgs += [(t, k, v) for t, k, v, _ in bad]
    expected = {
        "demand": {(161, "A"): 5, (161, "B"): 3, (236, "A"): 2, (236, "C"): 4, (132, "B"): 1},
        "available": {161: set(), 236: {"D2"}, 132: {"D3"}},
        "dead_letter_reasons": Counter(r for *_, r in bad),
        "ride_events": 15,
    }
    return msgs, expected


def phase2() -> tuple[list[tuple[str, str, bytes]], dict]:
    msgs = []

    def ride(eid, minute, zone):
        msgs.append(("ride_requests", str(zone), json.dumps(E.ride_requested(eid, at(minute), eid, zone, 132)).encode()))

    for i, m in enumerate((45, 47, 50)):
        ride(f"p2r{i}", m, 161)                        # 161: 3 in D
    ride("p2late_ok", 33, 236)                         # late, but window C (10:30-10:45) is open: watermark 10:34
    ride("p2too_late", 5, 161)                         # window A closed: dropped by the watermark
    msgs.append(("driver_status", "D1", json.dumps(E.driver_status("p2d1", at(46), "D1", "available", 230)).encode()))
    msgs.append(("driver_status", "D3", json.dumps(E.driver_status("p2d3", at(9), "D3", "offline", 132)).encode()))
    expected = {
        "demand": {(161, "A"): 5, (161, "B"): 3, (161, "D"): 3, (236, "A"): 2, (236, "C"): 5, (132, "B"): 1},
        "available": {161: set(), 236: {"D2"}, 132: {"D3"}, 230: {"D1"}},   # D3's older 'offline' is ignored
    }
    return msgs, expected


# ------------------------------------------------------------------ plumbing
def _kafka_up() -> bool:
    try:
        from confluent_kafka.admin import AdminClient

        AdminClient({"bootstrap.servers": bootstrap()}).list_topics(timeout=5)
        return True
    except Exception:
        return False


def produce(msgs) -> None:
    from confluent_kafka import Producer

    p = Producer({"bootstrap.servers": bootstrap(), "enable.idempotence": True, "acks": "all"})
    for kind, key, value in msgs:
        p.produce(topic(kind), key=key.encode(), value=value)
    assert p.flush(30) == 0


def run_stream(idle_seconds: int = 25) -> str:
    """The real Spark job until it has been idle for a while; returns its output."""
    proc = subprocess.run([sys.executable, "-m", "streaming.spark.zone_stream", "--until-idle", str(idle_seconds)],
                          cwd=ROOT, env={**os.environ, **ENV}, capture_output=True, text=True, timeout=900)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    return proc.stdout


def dead_letters(expected: int, timeout: float = 30) -> list[dict]:
    from confluent_kafka import Consumer

    c = Consumer({"bootstrap.servers": bootstrap(), "group.id": f"it-{time.time_ns()}",
                  "auto.offset.reset": "earliest", "enable.auto.commit": False})
    c.subscribe([topic("dead_letter")])
    out, end = [], time.monotonic() + timeout
    while time.monotonic() < end and len(out) < expected + 5:
        m = c.poll(1.0)
        if m is not None and not m.error():
            out.append(json.loads(m.value()))
        elif m is None and len(out) >= expected:
            break
    c.close()
    return out


def demand(r) -> dict:
    out = {}
    for zone in (161, 236, 132, 230):
        for field, count in r.hgetall(f"demand:{zone}").items():
            slot = next(k for k, v in SLOT.items() if v == int(field))
            out[(zone, slot)] = int(count)
    return out


@pytest.fixture(scope="module")
def isolated():
    if not _kafka_up():
        pytest.skip("Kafka is not reachable: run `make stream-up` first")
    from streaming.topics import ensure_topics

    ensure_topics(reset=True)                          # empty it-* topics
    shutil.rmtree(ROOT / ENV["STREAM_CHECKPOINT_DIR"], ignore_errors=True)
    r = redis_store.client()
    assert r.connection_pool.connection_kwargs.get("db") == 15, "integration test must not use the live Redis db"
    r.flushdb()
    yield r
    r.flushdb()


# ------------------------------------------------------------------ the test
def test_stream_end_to_end(isolated):
    r = isolated
    assert all(t["name"].startswith("it-") for t in cfg()["kafka"]["topics"].values())

    # Phase 1: exact counts, driver state, dead letters
    msgs, exp = phase1()
    produce(msgs)
    run_stream()
    assert demand(r) == exp["demand"]
    for zone, drivers in exp["available"].items():
        assert r.smembers(f"drivers:available:{zone}") == drivers, f"zone {zone}"
    dl = dead_letters(sum(exp["dead_letter_reasons"].values()))
    assert Counter(d["reason"] for d in dl) == exp["dead_letter_reasons"]
    stats = r.hgetall("stream:stats")
    assert int(stats["ride_events"]) == exp["ride_events"]
    assert int(stats["dead_letters"]) == sum(exp["dead_letter_reasons"].values())
    assert int(stats["last_event_ms"]) == int(at(44).timestamp() * 1000)

    # Phase 2: restart from the checkpoint; nothing from phase 1 is counted twice
    msgs, exp = phase2()
    produce(msgs)
    run_stream()
    assert demand(r) == exp["demand"]                  # includes: late-but-open counted, too-late dropped
    for zone, drivers in exp["available"].items():
        assert r.smembers(f"drivers:available:{zone}") == drivers, f"zone {zone}"
    assert int(r.hget("stream:stats", "ride_events")) == 15 + 5   # the job sees all 5; the window drops one
