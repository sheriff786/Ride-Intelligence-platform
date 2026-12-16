"""Spark job: cut the replay day(s) out of Silver into one small Parquet per day.

Keeps every request the demand Gold table counts (request time known, pickup zone 1-263),
so the live stream reproduces gold/zone_demand exactly, plus the times the driver
simulation needs (driver arrival, pickup, drop-off).

    gold/replay/date=YYYY-MM-DD/replay.parquet        (~700k rows, ~20 MB per day)

    python -m streaming.prepare_replay
"""
from __future__ import annotations

import io

import pandas as pd
from pyspark.sql import functions as F

from common import lake, storage_budget
from common.spark import get_spark
from data_processing.spark.canonical import SOURCE_TZ
from data_processing.spark.quality_rules import MAX_ZONE, MIN_ZONE
from streaming.settings import cfg

COLUMNS = ["ride_id", "request_ts", "driver_arrival_ts", "pickup_ts", "dropoff_ts", "pickup_zone_id",
           "dropoff_zone_id", "shared_request", "accessibility_flag", "is_valid"]


def replay_key(day: str) -> str:
    return f"{cfg()['replay']['prefix']}/date={day}/replay.parquet"


def main() -> None:
    spark = get_spark("prepare_replay")
    spark.conf.set("spark.sql.execution.arrow.pyspark.enabled", "true")
    silver = spark.read.parquet(lake.uri(lake.SILVER_RIDES))
    for day in cfg()["replay"]["days"]:
        d = pd.Timestamp(day)
        months = {(d.year, d.month), ((d + pd.Timedelta(days=1)).year, (d + pd.Timedelta(days=1)).month)}
        in_months = F.lit(False)
        for y, m in months:
            in_months = in_months | ((F.col("year") == y) & (F.col("month") == m))
        local_date = F.to_date(F.from_utc_timestamp("request_ts", SOURCE_TZ))
        pdf = (silver.where(in_months & F.col("request_ts").isNotNull()
                            & F.col("pickup_zone_id").between(MIN_ZONE, MAX_ZONE)
                            & (local_date == F.lit(d.date())))
               .select(*COLUMNS).toPandas().sort_values("request_ts"))
        buf = io.BytesIO()
        pdf.to_parquet(buf, index=False, compression="zstd")
        storage_budget.reserve(len(buf.getvalue()), replaces_prefix=replay_key(day), what=f"replay {day}")
        lake.client().put_object(Bucket=lake.settings().bucket, Key=replay_key(day), Body=buf.getvalue())
        print(f"replay {day}: {len(pdf):,} requests, {len(buf.getvalue()) / 1e6:.1f} MB -> {replay_key(day)}")
    spark.stop()


if __name__ == "__main__":
    main()
