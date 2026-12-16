"""Row-level data-quality rules for Silver rides.

Rows are flagged, never dropped: every row gets `dq_issues` (names of the rules it
breaks) and `is_valid` (no CRITICAL rule broken). Each Gold table chooses its own filter.

Thresholds were checked against January 2025 (20.4M trips): ~1% of trips are picked up
before the request time (pre-booked rides), so that is a warning, not an error, and
~4% end in zone 265 "Outside of NYC", a legitimate destination.
"""
from __future__ import annotations

import datetime as dt
import functools
import operator
from zoneinfo import ZoneInfo

from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F

from data_processing.spark.canonical import SOURCE_TZ

MIN_ZONE, MAX_ZONE = 1, 263          # 264 = Unknown, 265 = Outside of NYC (no polygon)
MAX_DURATION_SEC = 4 * 3600
MAX_TRIP_MILES = 200.0
MAX_SPEED_MPH = 90.0
DURATION_TOLERANCE_SEC = 300         # trip_time vs dropoff - pickup

CRITICAL_RULES = (
    "missing_pickup_ts", "missing_dropoff_ts", "invalid_pickup_zone", "non_positive_duration",
    "excessive_duration", "non_positive_distance", "excessive_distance", "excessive_speed",
    "negative_fare", "out_of_period",
)
WARNING_RULES = ("missing_request_ts", "dropoff_outside_zones", "pickup_before_request", "duration_mismatch")
ALL_RULES = CRITICAL_RULES + WARNING_RULES


def month_bounds_utc(year: int, month: int) -> tuple[dt.datetime, dt.datetime]:
    """The local calendar month [start, end) as timezone-aware UTC datetimes."""
    tz = ZoneInfo(SOURCE_TZ)
    start = dt.datetime(year, month, 1, tzinfo=tz)
    end = dt.datetime(year + (month == 12), month % 12 + 1, 1, tzinfo=tz)
    return start.astimezone(dt.timezone.utc), end.astimezone(dt.timezone.utc)


def valid_zone(col: Column) -> Column:
    return F.coalesce(col.between(MIN_ZONE, MAX_ZONE), F.lit(False))


def rule_conditions(year: int, month: int) -> dict[str, Column]:
    start, end = month_bounds_utc(year, month)
    dur, miles = F.col("trip_duration_sec"), F.col("trip_miles")
    clock_sec = F.unix_timestamp("dropoff_ts") - F.unix_timestamp("pickup_ts")
    return {
        "missing_pickup_ts": F.col("pickup_ts").isNull(),
        "missing_dropoff_ts": F.col("dropoff_ts").isNull(),
        "invalid_pickup_zone": ~valid_zone(F.col("pickup_zone_id")),
        "non_positive_duration": F.coalesce(dur <= 0, F.lit(True)) | F.coalesce(clock_sec <= 0, F.lit(False)),
        "excessive_duration": dur > MAX_DURATION_SEC,
        "non_positive_distance": F.coalesce(miles <= 0, F.lit(True)),
        "excessive_distance": miles > MAX_TRIP_MILES,
        "excessive_speed": (dur > 0) & (miles / (dur / 3600.0) > MAX_SPEED_MPH),
        "negative_fare": F.col("fare") < 0,
        "out_of_period": (F.col("pickup_ts") < F.lit(start)) | (F.col("pickup_ts") >= F.lit(end)),
        "missing_request_ts": F.col("request_ts").isNull(),
        "dropoff_outside_zones": ~valid_zone(F.col("dropoff_zone_id")),
        "pickup_before_request": F.col("pickup_ts") < F.col("request_ts"),
        "duration_mismatch": F.abs(dur - clock_sec) > DURATION_TOLERANCE_SEC,
    }


def apply_quality_rules(df: DataFrame, year: int, month: int) -> DataFrame:
    conds = {name: F.coalesce(c, F.lit(False)) for name, c in rule_conditions(year, month).items()}
    issues = F.filter(
        F.array(*[F.when(c, F.lit(name)) for name, c in conds.items()]), lambda x: x.isNotNull()
    )
    any_critical = functools.reduce(operator.or_, [conds[name] for name in CRITICAL_RULES])
    return df.withColumn("dq_issues", issues).withColumn("is_valid", ~any_critical)
