import datetime as dt

import pytest
from pyspark.sql import types as T

BRONZE_SCHEMA = T.StructType([
    T.StructField("hvfhs_license_num", T.StringType()),
    T.StructField("dispatching_base_num", T.StringType()),
    T.StructField("request_datetime", T.TimestampNTZType()),
    T.StructField("on_scene_datetime", T.TimestampNTZType()),
    T.StructField("pickup_datetime", T.TimestampNTZType()),
    T.StructField("dropoff_datetime", T.TimestampNTZType()),
    T.StructField("PULocationID", T.IntegerType()),
    T.StructField("DOLocationID", T.IntegerType()),
    T.StructField("trip_miles", T.DoubleType()),
    T.StructField("trip_time", T.LongType()),
    T.StructField("base_passenger_fare", T.DoubleType()),
    T.StructField("driver_pay", T.DoubleType()),
    T.StructField("shared_request_flag", T.StringType()),
    T.StructField("shared_match_flag", T.StringType()),
    T.StructField("wav_request_flag", T.StringType()),
])


def bronze_row(**overrides):
    """A plausible January 2025 Uber trip in naive New York time; override any field."""
    row = {
        "hvfhs_license_num": "HV0003", "dispatching_base_num": "B03404",
        "request_datetime": dt.datetime(2025, 1, 15, 8, 0, 0),
        "on_scene_datetime": None,
        "pickup_datetime": dt.datetime(2025, 1, 15, 8, 4, 0),
        "dropoff_datetime": dt.datetime(2025, 1, 15, 8, 24, 0),
        "PULocationID": 161, "DOLocationID": 236, "trip_miles": 3.2, "trip_time": 1200,
        "base_passenger_fare": 21.5, "driver_pay": 16.0,
        "shared_request_flag": "N", "shared_match_flag": "N", "wav_request_flag": "N",
    }
    row.update(overrides)
    return row


@pytest.fixture(scope="session")
def spark():
    from common.spark import get_spark

    s = get_spark("unit-tests", s3=False)
    yield s
    s.stop()


@pytest.fixture
def make_bronze(spark):
    def _make(*rows):
        return spark.createDataFrame([bronze_row(**r) for r in rows], BRONZE_SCHEMA)
    return _make
