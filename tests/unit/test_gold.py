import datetime as dt

from pyspark.sql import functions as F

from data_processing.spark.canonical import to_canonical
from data_processing.spark.quality_rules import apply_quality_rules
from data_processing.spark.silver_to_gold import od_aggregates, zone_demand

JAN_SLOTS = 31 * 24 * 4


def _silver(make_bronze, *rows):
    df = apply_quality_rules(to_canonical(make_bronze(*rows), source_file="t"), 2025, 1)
    return df.withColumn("year", F.lit(2025)).withColumn("month", F.lit(1))


def test_zone_demand_is_a_dense_zero_filled_grid(spark, make_bronze):
    silver = _silver(make_bronze, {}, {}, {"PULocationID": 264}, {"trip_miles": 0.0})
    demand, eligible = zone_demand(spark, silver, 2025, 1)
    assert demand.count() == 263 * JAN_SLOTS
    # Zone 264 has no polygon, so it is not demand; the 0-mile trip still was a request.
    assert eligible.count() == 3
    total = demand.agg(F.sum("requests")).first()[0]
    assert total == 3


def test_requests_land_in_their_local_slot(spark, make_bronze):
    silver = _silver(make_bronze, {"request_datetime": dt.datetime(2025, 1, 15, 8, 7)})
    demand, _ = zone_demand(spark, silver, 2025, 1)
    hit = demand.where(F.col("requests") > 0).first()
    assert hit.zone_id == 161
    assert hit.slot_start_utc == dt.datetime(2025, 1, 15, 13, 0)
    assert hit.slot_start_local == dt.datetime(2025, 1, 15, 8, 0)
    assert (hit.hour_local, hit.slot_of_day, hit.weekday_local) == (8, 32, 2)  # a Wednesday


def test_od_uses_valid_trips_only(spark, make_bronze):
    silver = _silver(make_bronze, {}, {"PULocationID": 264})
    od, valid = od_aggregates(silver, 2025, 1)
    assert valid.count() == 1
    row = od.first()
    assert (row.pickup_zone_id, row.dropoff_zone_id, row.trips, row.avg_duration_sec) == (161, 236, 1, 1200.0)
