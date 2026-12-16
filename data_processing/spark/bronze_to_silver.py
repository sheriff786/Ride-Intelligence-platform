"""Bronze HVFHV -> Silver fact_rides, one month at a time.

Each month: map to the canonical schema (UTC timestamps, content-hash ride_id), flag
data-quality issues, drop exact duplicates, and overwrite only that month's partition
(dynamic partition overwrite), so re-running a month is safe. Then profile the written
partition and record metrics + checks in Neon and the lake.

    python -m data_processing.spark.bronze_to_silver                  every month loaded in the manifest
    python -m data_processing.spark.bronze_to_silver --months 2025-01
"""
from __future__ import annotations

import argparse
import sys
import time

from pyspark.sql import functions as F

from common import lake, storage_budget
from common.spark import get_spark
from data_ingestion import manifest
from data_ingestion.ingest import local_path
from data_processing.spark import data_quality as dq
from data_processing.spark.canonical import to_canonical
from data_processing.spark.quality_rules import apply_quality_rules

FILES_PER_MONTH = 8


def process_month(spark, period: str) -> bool:
    year, month = map(int, period.split("-"))
    key = lake.bronze_hvfhv_key(period)
    started = time.time()

    # Bronze lives in the lake if it was uploaded, else only on this machine (data/raw/).
    remote_size = lake.object_size(key)
    if remote_size is not None:
        source, bronze_size = lake.uri(key), remote_size
    else:
        local = local_path(period)
        if not local.exists():
            raise FileNotFoundError(f"{period}: Bronze not in the lake nor at {local}; run data_ingestion.ingest")
        source, bronze_size = local.resolve().as_uri(), local.stat().st_size
    storage_budget.reserve(
        int(bronze_size * storage_budget.SILVER_PER_BRONZE),
        replaces_prefix=f"{lake.SILVER_RIDES}/year={year}/month={month}/",
        what=f"silver {period}",
    )
    bronze = spark.read.parquet(source)
    bronze_rows = bronze.count()  # from Parquet footers, cheap
    rides = apply_quality_rules(to_canonical(bronze, source_file=key), year, month)
    rides = (
        rides.dropDuplicates(["ride_id"])
        .withColumn("year", F.lit(year))
        .withColumn("month", F.lit(month))
        .repartition(FILES_PER_MONTH)
        .sortWithinPartitions("pickup_ts")
    )
    rides.write.mode("overwrite").partitionBy("year", "month").parquet(lake.uri(lake.SILVER_RIDES))

    written = spark.read.parquet(lake.uri(lake.SILVER_RIDES)).where((F.col("year") == year) & (F.col("month") == month))
    metrics = dq.profile_silver(written, bronze_rows)
    metrics["runtime_sec"] = round(time.time() - started, 1)
    print(f"silver {period}: {metrics['silver_rows']:,} rows, {metrics['valid_rate']:.2%} valid, "
          f"{metrics['runtime_sec']}s")
    return dq.record("silver.rides", period, metrics, dq.check_silver(written.schema, metrics))


def main() -> None:
    p = argparse.ArgumentParser(prog="python -m data_processing.spark.bronze_to_silver")
    p.add_argument("--months", nargs="*")
    args = p.parse_args()
    periods = args.months or manifest.loaded_periods("hvfhv")
    if not periods:
        sys.exit("no months loaded in Bronze; run python -m data_ingestion.ingest first")

    spark = get_spark("bronze_to_silver")
    results = {period: process_month(spark, period) for period in periods}
    spark.stop()
    storage_budget.assert_within_cap()
    sys.exit(0 if all(results.values()) else 1)


if __name__ == "__main__":
    main()
