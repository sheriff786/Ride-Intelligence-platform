"""Week 3: event contract, simulator logic, and Spark/Python validation parity."""
import json
import random
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from streaming import events
from streaming.simulator import Fleet, corrupt, ride_times

T0 = datetime(2025, 3, 17, 12, 0, tzinfo=timezone.utc)


def ride(**kw):
    e = events.ride_requested("e1", T0, "r1", 161, 236)
    e.update(kw)
    return e


def driver(**kw):
    e = events.driver_status("e2", T0, "D00001", "available", 161)
    e.update(kw)
    return e


def test_valid_events_pass():
    for e in (ride(), driver(), driver(status="on_trip", ride_id="r1")):
        assert events.validate(json.dumps(e)) == (e, None)
    assert ride()["event_time"] == "2025-03-17T12:00:00.000Z"


@pytest.mark.parametrize("raw,reason", [
    ('{"event_type": "ride_requested", ', "malformed_json"),
    (json.dumps(ride(event_type="ride_cancelled")), "unknown_event_type"),
    (json.dumps({k: v for k, v in ride().items() if k != "event_time"}), "missing_event_time"),
    (json.dumps(ride(pickup_zone_id=999)), "zone_out_of_range"),
    (json.dumps(ride(pickup_zone_id="161")), "bad_type_pickup_zone_id"),
    (json.dumps(ride(event_time="yesterday")), "bad_event_time"),
    (json.dumps(driver(status="teleporting")), "unknown_status"),
    (json.dumps(ride(schema_version=2)), "unsupported_schema_version"),
])
def test_invalid_events_are_rejected_with_reason(raw, reason):
    assert events.validate(raw) == (None, reason)


def test_dropoff_outside_nyc_is_still_a_valid_request():
    assert events.validate(json.dumps(ride(dropoff_zone_id=265)))[1] is None


def test_every_corruption_is_rejected():
    rng = random.Random(1)
    for _ in range(200):
        assert events.validate(corrupt(ride(), rng))[1] is not None
        assert events.validate(corrupt(driver(), rng))[1] is not None


def test_fleet_prefers_pickup_zone_then_nearest():
    fleet = Fleet({161: [161, 162, 163], 236: [236]})
    fleet.place("A", 162)
    fleet.place("B", 163)
    assert fleet.match(161) == ("A", 162)          # none in 161: nearest zone with a free driver
    fleet.place("C", 161)
    assert fleet.match(161) == ("C", 161)          # own zone first
    assert fleet.match(236) is None                # nobody within reach: unserved
    assert fleet.available_count() == 1


def test_ride_times_repairs_missing_and_impossible_values():
    req = pd.Timestamp("2025-03-17 12:00", tz="UTC")
    row = pd.Series({"request_ts": req, "pickup_ts": pd.NaT, "dropoff_ts": pd.NaT})
    pickup, dropoff = ride_times(row)
    assert pickup == req + timedelta(minutes=4) and dropoff == pickup + timedelta(minutes=15)
    row = pd.Series({"request_ts": req, "pickup_ts": req + timedelta(minutes=3),
                     "dropoff_ts": req + timedelta(minutes=1)})                 # drop-off before pickup
    assert ride_times(row)[1] > ride_times(row)[0]
    row = pd.Series({"request_ts": req, "pickup_ts": req + timedelta(minutes=5),
                     "dropoff_ts": req + timedelta(minutes=25)})
    assert ride_times(row) == (req + timedelta(minutes=5), req + timedelta(minutes=25))


def test_spark_validation_matches_python(spark):
    """The stream must reject exactly what streaming.events.validate rejects."""
    from streaming.spark.zone_stream import parse

    rng = random.Random(3)
    payloads = [json.dumps(ride()), json.dumps(driver()), json.dumps(ride(dropoff_zone_id=265))]
    payloads += [corrupt(ride(), rng).decode() for _ in range(40)] + [corrupt(driver(), rng).decode() for _ in range(40)]
    payloads += [json.dumps(ride(event_type="ride_cancelled")), json.dumps(ride(schema_version=2))]
    df = spark.createDataFrame([("t", p.encode(), T0.replace(tzinfo=None)) for p in payloads],
                               "topic string, value binary, timestamp timestamp")
    spark_ok = [r.reason is None for r in parse(df).select("reason").collect()]
    python_ok = [events.validate(p)[1] is None for p in payloads]
    assert spark_ok == python_ok
    assert sum(python_ok) == 3
