"""Bronze HVFHV rows -> the canonical fact_rides schema (Silver).

* Timestamps: TLC writes naive New York local time; Silver stores UTC (session tz is UTC).
* ride_id: the TLC record has no key, so the id is a hash of the record's content. The
  same trip always gets the same id, which makes duplicates detectable and re-runs stable.
* Missing optional source columns (older years) become typed nulls, not errors.
"""
from __future__ import annotations

from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F
from pyspark.sql import types as T

SOURCE_TZ = "America/New_York"
SOURCE_TYPE = "HVFHV"
PROVIDERS = {"HV0002": "Juno", "HV0003": "Uber", "HV0004": "Via", "HV0005": "Lyft"}

# Fields hashed into ride_id: everything that identifies one completed trip.
RIDE_KEY_FIELDS = [
    "hvfhs_license_num", "dispatching_base_num", "request_datetime", "pickup_datetime",
    "dropoff_datetime", "PULocationID", "DOLocationID", "trip_miles", "trip_time",
    "base_passenger_fare", "driver_pay",
]

FACT_RIDES_SCHEMA = T.StructType([
    T.StructField("ride_id", T.StringType(), False),
    T.StructField("source_type", T.StringType(), False),
    T.StructField("provider", T.StringType(), True),
    T.StructField("hvfhs_license_num", T.StringType(), True),
    T.StructField("dispatching_base_num", T.StringType(), True),
    T.StructField("request_ts", T.TimestampType(), True),
    T.StructField("driver_arrival_ts", T.TimestampType(), True),
    T.StructField("pickup_ts", T.TimestampType(), True),
    T.StructField("dropoff_ts", T.TimestampType(), True),
    T.StructField("pickup_zone_id", T.IntegerType(), True),
    T.StructField("dropoff_zone_id", T.IntegerType(), True),
    T.StructField("trip_miles", T.DoubleType(), True),
    T.StructField("trip_duration_sec", T.IntegerType(), True),
    T.StructField("wait_time_sec", T.IntegerType(), True),
    T.StructField("fare", T.DoubleType(), True),
    T.StructField("tolls", T.DoubleType(), True),
    T.StructField("tips", T.DoubleType(), True),
    T.StructField("driver_pay", T.DoubleType(), True),
    T.StructField("congestion_surcharge", T.DoubleType(), True),
    T.StructField("airport_fee", T.DoubleType(), True),
    T.StructField("cbd_congestion_fee", T.DoubleType(), True),
    T.StructField("shared_request", T.BooleanType(), True),
    T.StructField("shared_ride", T.BooleanType(), True),
    T.StructField("accessibility_flag", T.BooleanType(), True),
    T.StructField("wav_match", T.BooleanType(), True),
    T.StructField("access_a_ride", T.BooleanType(), True),
    T.StructField("source_file", T.StringType(), True),
    T.StructField("ingest_date", T.DateType(), True),
])
# Added by quality_rules.apply_quality_rules, then the partition columns.
DQ_FIELDS = [
    T.StructField("dq_issues", T.ArrayType(T.StringType(), False), False),
    T.StructField("is_valid", T.BooleanType(), False),
]
PARTITION_FIELDS = [T.StructField("year", T.IntegerType(), True), T.StructField("month", T.IntegerType(), True)]
SILVER_RIDES_SCHEMA = T.StructType(FACT_RIDES_SCHEMA.fields + DQ_FIELDS + PARTITION_FIELDS)


def _src(df: DataFrame, name: str, dtype: str) -> Column:
    return F.col(name).cast(dtype) if name in df.columns else F.lit(None).cast(dtype)


def local_to_utc(col: Column) -> Column:
    """Naive New York wall-clock time -> UTC instant (needs session tz = UTC)."""
    return F.to_utc_timestamp(col.cast("timestamp"), SOURCE_TZ)


def _flag(df: DataFrame, name: str) -> Column:
    return F.coalesce(F.upper(F.trim(_src(df, name, "string"))) == F.lit("Y"), F.lit(False))


def ride_id(df: DataFrame) -> Column:
    parts = [F.coalesce(_src(df, c, "string"), F.lit("\\N")) for c in RIDE_KEY_FIELDS]
    return F.substring(F.sha2(F.concat_ws("|", *parts), 256), 1, 32)


def to_canonical(bronze: DataFrame, *, source_file: str) -> DataFrame:
    provider = F.create_map(*[F.lit(x) for pair in PROVIDERS.items() for x in pair])
    license_num = _src(bronze, "hvfhs_license_num", "string")
    df = bronze.select(
        ride_id(bronze).alias("ride_id"),
        F.lit(SOURCE_TYPE).alias("source_type"),
        F.coalesce(provider[license_num], F.lit("Other")).alias("provider"),
        license_num.alias("hvfhs_license_num"),
        _src(bronze, "dispatching_base_num", "string").alias("dispatching_base_num"),
        local_to_utc(_src(bronze, "request_datetime", "timestamp")).alias("request_ts"),
        local_to_utc(_src(bronze, "on_scene_datetime", "timestamp")).alias("driver_arrival_ts"),
        local_to_utc(_src(bronze, "pickup_datetime", "timestamp")).alias("pickup_ts"),
        local_to_utc(_src(bronze, "dropoff_datetime", "timestamp")).alias("dropoff_ts"),
        _src(bronze, "PULocationID", "int").alias("pickup_zone_id"),
        _src(bronze, "DOLocationID", "int").alias("dropoff_zone_id"),
        _src(bronze, "trip_miles", "double").alias("trip_miles"),
        _src(bronze, "trip_time", "int").alias("trip_duration_sec"),
        _src(bronze, "base_passenger_fare", "double").alias("fare"),
        _src(bronze, "tolls", "double").alias("tolls"),
        _src(bronze, "tips", "double").alias("tips"),
        _src(bronze, "driver_pay", "double").alias("driver_pay"),
        _src(bronze, "congestion_surcharge", "double").alias("congestion_surcharge"),
        _src(bronze, "airport_fee", "double").alias("airport_fee"),
        _src(bronze, "cbd_congestion_fee", "double").alias("cbd_congestion_fee"),
        _flag(bronze, "shared_request_flag").alias("shared_request"),
        _flag(bronze, "shared_match_flag").alias("shared_ride"),
        _flag(bronze, "wav_request_flag").alias("accessibility_flag"),
        _flag(bronze, "wav_match_flag").alias("wav_match"),
        _flag(bronze, "access_a_ride_flag").alias("access_a_ride"),
        F.lit(source_file).alias("source_file"),
        F.current_date().alias("ingest_date"),
    )
    df = df.withColumn(
        "wait_time_sec",
        (F.unix_timestamp("pickup_ts") - F.unix_timestamp("request_ts")).cast("int"),
    )
    return df.select([F.col(f.name).cast(f.dataType) for f in FACT_RIDES_SCHEMA.fields])
