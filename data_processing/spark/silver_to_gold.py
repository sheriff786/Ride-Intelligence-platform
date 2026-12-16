"""Silver fact_rides -> Gold tables, one local calendar month at a time.

gold/zone_demand    agg_zone_demand_15m: every zone (1-263) x every 15-minute slot of the
                    month, zero-filled. Demand = ride *requests* (request_ts), counted for
                    any row with a known pickup zone: a request is demand even if the trip
                    itself has a data problem.
gold/od_aggregates  agg_zone_od_15m: pickup zone x drop-off zone x 15-minute pickup slot,
                    from valid rides only (input for ETA baselines and travel patterns).

Slots are a regular UTC grid; *_local columns give New York wall-clock time for features.
A request late on the last evening of a month can be picked up after midnight, so it lands
in next month's Silver file: month M reads Silver M and M+1.

    python -m data_processing.spark.silver_to_gold                   every month present in Silver
    python -m data_processing.spark.silver_to_gold --months 2025-01
"""
from __future__ import annotations

import argparse
import sys
import time

from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F

from common import lake, storage_budget
from common.spark import get_spark
from data_processing.spark import data_quality as dq
from data_processing.spark.canonical import SOURCE_TZ
from data_processing.spark.quality_rules import MAX_ZONE, MIN_ZONE, month_bounds_utc, valid_zone

SLOT_SEC = 15 * 60


def slot_start(ts: Column) -> Column:
    return F.timestamp_seconds(F.floor(F.unix_timestamp(ts) / SLOT_SEC) * SLOT_SEC)


def with_local_time(df: DataFrame, year: int, month: int) -> DataFrame:
    local = F.from_utc_timestamp("slot_start_utc", SOURCE_TZ)  # wall clock, read in a UTC session
    return (
        df.withColumn("slot_start_local", local.cast("timestamp_ntz"))
        .withColumn("hour_local", F.hour(local))
        .withColumn("slot_of_day", F.hour(local) * 4 + F.floor(F.minute(local) / 15).cast("int"))
        .withColumn("weekday_local", F.weekday(local))  # 0 = Monday
        .withColumn("year", F.lit(year))
        .withColumn("month", F.lit(month))
    )


def next_period(year: int, month: int) -> tuple[int, int]:
    return (year + 1, 1) if month == 12 else (year, month + 1)


def zone_demand(spark, silver: DataFrame, year: int, month: int) -> tuple[DataFrame, DataFrame]:
    start, end = month_bounds_utc(year, month)
    ny, nm = next_period(year, month)
    eligible = silver.where(
        (((F.col("year") == year) & (F.col("month") == month)) | ((F.col("year") == ny) & (F.col("month") == nm)))
        & F.col("request_ts").isNotNull()
        & valid_zone(F.col("pickup_zone_id"))
        & (F.col("request_ts") >= F.lit(start)) & (F.col("request_ts") < F.lit(end))
    )
    counts = (
        eligible.withColumn("slot_start_utc", slot_start(F.col("request_ts")))
        .groupBy(F.col("pickup_zone_id").alias("zone_id"), "slot_start_utc")
        .agg(
            F.count(F.lit(1)).alias("requests"),
            F.sum(F.col("shared_request").cast("int")).alias("shared_requests"),
            F.sum(F.col("accessibility_flag").cast("int")).alias("wav_requests"),
            F.avg(F.when(F.col("wait_time_sec").between(0, 3600), F.col("wait_time_sec"))).alias("avg_wait_sec"),
        )
    )
    n_slots = int((end - start).total_seconds() // SLOT_SEC)
    grid = (
        spark.range(n_slots)
        .select(F.timestamp_seconds(F.lit(int(start.timestamp())) + F.col("id") * SLOT_SEC).alias("slot_start_utc"))
        .crossJoin(spark.range(MIN_ZONE, MAX_ZONE + 1).select(F.col("id").cast("int").alias("zone_id")))
    )
    demand = (
        grid.join(counts, ["zone_id", "slot_start_utc"], "left")
        .fillna(0, subset=["requests", "shared_requests", "wav_requests"])
        .withColumn("requests", F.col("requests").cast("int"))
        .withColumn("shared_requests", F.col("shared_requests").cast("int"))
        .withColumn("wav_requests", F.col("wav_requests").cast("int"))
    )
    return with_local_time(demand, year, month), eligible


def od_aggregates(silver: DataFrame, year: int, month: int) -> tuple[DataFrame, DataFrame]:
    valid = silver.where((F.col("year") == year) & (F.col("month") == month) & F.col("is_valid"))
    od = (
        valid.withColumn("slot_start_utc", slot_start(F.col("pickup_ts")))
        .groupBy("pickup_zone_id", "dropoff_zone_id", "slot_start_utc")
        .agg(
            F.count(F.lit(1)).cast("int").alias("trips"),
            F.sum("trip_duration_sec").alias("sum_duration_sec"),
            F.avg("trip_duration_sec").alias("avg_duration_sec"),
            F.avg("trip_miles").alias("avg_trip_miles"),
            F.avg("fare").alias("avg_fare"),
        )
    )
    return with_local_time(od, year, month), valid


def process_month(spark, silver: DataFrame, available: set[tuple[int, int]], period: str) -> bool:
    year, month = map(int, period.split("-"))
    started = time.time()
    month_filter = (F.col("year") == year) & (F.col("month") == month)

    month_dir = f"year={year}/month={month}/"
    storage_budget.reserve(
        int(storage_budget.usage_bytes(f"{lake.SILVER_RIDES}/{month_dir}") * storage_budget.GOLD_PER_SILVER),
        replaces_prefix=None,  # old gold for this month is counted in "used"; small enough to ignore
        what=f"gold {period}",
    )
    demand, eligible = zone_demand(spark, silver, year, month)
    demand.repartition(4).write.mode("overwrite").partitionBy("year", "month").parquet(lake.uri(lake.GOLD_ZONE_DEMAND))
    written = spark.read.parquet(lake.uri(lake.GOLD_ZONE_DEMAND)).where(month_filter)
    agg = written.agg(F.count(F.lit(1)).alias("rows"), F.sum("requests").alias("requests"),
                      F.min("requests").alias("min_requests"), F.count_distinct("slot_start_utc").alias("slots")).first()
    zones = MAX_ZONE - MIN_ZONE + 1
    demand_metrics = {
        "gold_rows": agg["rows"], "zones": zones, "slots": agg["slots"], "expected_rows": zones * agg["slots"],
        "gold_requests": int(agg["requests"] or 0), "eligible_requests": eligible.count(),
        "min_requests": agg["min_requests"], "complete_tail": next_period(year, month) in available,
        "runtime_sec": round(time.time() - started, 1),
    }
    ok_demand = dq.record("gold.zone_demand", period, demand_metrics, dq.check_zone_demand(demand_metrics))

    started = time.time()
    od, valid = od_aggregates(silver, year, month)
    od.repartition(8).write.mode("overwrite").partitionBy("year", "month").parquet(lake.uri(lake.GOLD_OD))
    written = spark.read.parquet(lake.uri(lake.GOLD_OD)).where(month_filter)
    agg = written.agg(F.count(F.lit(1)).alias("rows"), F.sum("trips").alias("trips")).first()
    od_metrics = {"od_rows": agg["rows"], "od_trips": int(agg["trips"] or 0), "valid_trips": valid.count(),
                  "runtime_sec": round(time.time() - started, 1)}
    ok_od = dq.record("gold.od_aggregates", period, od_metrics, dq.check_od(od_metrics))

    print(f"gold {period}: {demand_metrics['gold_rows']:,} demand rows, {od_metrics['od_rows']:,} OD rows")
    return ok_demand and ok_od


def main() -> None:
    p = argparse.ArgumentParser(prog="python -m data_processing.spark.silver_to_gold")
    p.add_argument("--months", nargs="*")
    args = p.parse_args()

    spark = get_spark("silver_to_gold")
    silver = spark.read.parquet(lake.uri(lake.SILVER_RIDES))
    available = {(r["year"], r["month"]) for r in silver.select("year", "month").distinct().collect()}
    periods = args.months or [f"{y}-{m:02d}" for y, m in sorted(available)]
    results = [process_month(spark, silver, available, period) for period in periods]
    spark.stop()
    storage_budget.assert_within_cap()
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
