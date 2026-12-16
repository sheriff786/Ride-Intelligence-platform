import datetime as dt

import pytest

from data_processing.spark.canonical import to_canonical
from data_processing.spark.quality_rules import apply_quality_rules, month_bounds_utc


def _rules(make_bronze, **overrides):
    df = apply_quality_rules(to_canonical(make_bronze(overrides), source_file="t"), 2025, 1)
    row = df.first()
    return row.is_valid, set(row.dq_issues)


def test_clean_trip_is_valid(make_bronze):
    assert _rules(make_bronze) == (True, set())


@pytest.mark.parametrize("overrides, rule", [
    ({"PULocationID": 264}, "invalid_pickup_zone"),
    ({"trip_miles": 0.0}, "non_positive_distance"),
    ({"trip_time": 0}, "non_positive_duration"),
    ({"trip_time": 5 * 3600, "dropoff_datetime": dt.datetime(2025, 1, 15, 13, 4)}, "excessive_duration"),
    ({"base_passenger_fare": -3.0}, "negative_fare"),
    ({"trip_miles": 150.0}, "excessive_speed"),
    ({"pickup_datetime": dt.datetime(2025, 2, 1, 0, 30), "dropoff_datetime": dt.datetime(2025, 2, 1, 0, 50)},
     "out_of_period"),
])
def test_critical_rules_invalidate(make_bronze, overrides, rule):
    valid, issues = _rules(make_bronze, **overrides)
    assert not valid and rule in issues


@pytest.mark.parametrize("overrides, rule", [
    ({"DOLocationID": 265}, "dropoff_outside_zones"),  # trips to New Jersey etc. are real trips
    ({"request_datetime": dt.datetime(2025, 1, 15, 8, 10)}, "pickup_before_request"),
    ({"request_datetime": None}, "missing_request_ts"),
    ({"trip_time": 2000}, "duration_mismatch"),
])
def test_warnings_keep_row_valid(make_bronze, overrides, rule):
    valid, issues = _rules(make_bronze, **overrides)
    assert valid and issues == {rule}


def test_month_bounds_follow_new_york_time():
    assert month_bounds_utc(2025, 1) == (
        dt.datetime(2025, 1, 1, 5, tzinfo=dt.timezone.utc), dt.datetime(2025, 2, 1, 5, tzinfo=dt.timezone.utc))
    _, end = month_bounds_utc(2025, 3)
    assert end == dt.datetime(2025, 4, 1, 4, tzinfo=dt.timezone.utc)  # EDT after 9 March
    _, end = month_bounds_utc(2025, 12)
    assert end == dt.datetime(2026, 1, 1, 5, tzinfo=dt.timezone.utc)
