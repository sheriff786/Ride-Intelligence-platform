"""Spark job: sample request-time trip rows for the ETA (trip duration) model.

Reads valid Silver rides whose request falls in the ETA train window through the end of
the data (February-March 2025), keeps only columns known when the ride is requested plus
the target, samples `eta.sample_fraction` of them and writes one Parquet file:

    gold/features/eta_trips/eta_trips.parquet      (~1.6M rows, ~25 MB)

    python -m ml.eta_dataset
"""
from __future__ import annotations

import pandas as pd
from pyspark.sql import functions as F

from common import lake, storage_budget
from common.spark import get_spark
from data_processing.spark.canonical import SOURCE_TZ
from data_processing.spark.quality_rules import MAX_ZONE, MIN_ZONE
from ml.features import cfg

OUT_PREFIX = "gold/features/eta_trips"
OUT_KEY = f"{OUT_PREFIX}/eta_trips.parquet"


def main() -> None:
    e, s = cfg()["eta"], cfg()["splits"]
    start, until = pd.Timestamp(e["train_window"][0]), pd.Timestamp(s["data_until"])
    months = sorted({(p.year, p.month) for p in pd.period_range(start, until, freq="M")})

    spark = get_spark("eta_dataset")
    spark.conf.set("spark.sql.execution.arrow.pyspark.enabled", "true")   # fast toPandas
    rides = spark.read.parquet(lake.uri(lake.SILVER_RIDES))
    in_months = F.lit(False)
    for y, m in months:
        in_months = in_months | ((F.col("year") == y) & (F.col("month") == m))
    request_local = F.from_utc_timestamp("request_ts", SOURCE_TZ).cast("timestamp_ntz")

    sample = (
        rides.where(in_months & F.col("is_valid") & F.col("request_ts").isNotNull())
        .where(F.col("dropoff_zone_id").between(MIN_ZONE, MAX_ZONE))          # needs a centroid
        .where(F.col("trip_duration_sec").between(e["min_duration_sec"], e["max_duration_sec"]))
        .withColumn("request_local", request_local)
        .where((F.col("request_local") >= F.lit(start.to_pydatetime()))
               & (F.col("request_local") < F.lit(until.to_pydatetime())))
        .sample(fraction=e["sample_fraction"], seed=42)
        .select("ride_id", "request_local", "pickup_zone_id", "dropoff_zone_id", "shared_request",
                "provider", "trip_duration_sec", "trip_miles")                 # trip_miles: analysis only
    )
    pdf = sample.toPandas()
    spark.stop()

    import io

    buf = io.BytesIO()
    pdf.to_parquet(buf, index=False, compression="zstd")
    storage_budget.reserve(len(buf.getvalue()), replaces_prefix=OUT_PREFIX, what="eta trips sample")
    lake.client().put_object(Bucket=lake.settings().bucket, Key=OUT_KEY, Body=buf.getvalue())
    print(f"eta sample: {len(pdf):,} trips, {len(buf.getvalue()) / 1e6:.1f} MB -> {OUT_KEY}")
    print(pdf.groupby(pdf["request_local"].dt.month)["trip_duration_sec"].describe().round(0).to_string())


if __name__ == "__main__":
    main()
