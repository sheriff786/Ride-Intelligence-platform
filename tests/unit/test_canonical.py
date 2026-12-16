import datetime as dt

from data_processing.spark.canonical import FACT_RIDES_SCHEMA, to_canonical


def _one(df):
    return to_canonical(df, source_file="test").first()


def test_winter_local_time_becomes_utc_plus_5(make_bronze):
    row = _one(make_bronze({}))
    assert row.request_ts == dt.datetime(2025, 1, 15, 13, 0, 0)  # 08:00 EST
    assert row.pickup_ts == dt.datetime(2025, 1, 15, 13, 4, 0)


def test_summer_time_after_dst_switch_is_utc_plus_4(make_bronze):
    row = _one(make_bronze({"request_datetime": dt.datetime(2025, 3, 20, 8, 0, 0),
                            "pickup_datetime": dt.datetime(2025, 3, 20, 8, 5, 0),
                            "dropoff_datetime": dt.datetime(2025, 3, 20, 8, 25, 0)}))
    assert row.request_ts == dt.datetime(2025, 3, 20, 12, 0, 0)  # 08:00 EDT


def test_ride_id_is_deterministic_and_content_based(make_bronze):
    ids = [r.ride_id for r in to_canonical(make_bronze({}, {}, {"trip_miles": 3.3}), source_file="t").collect()]
    assert ids[0] == ids[1], "identical records must share an id"
    assert ids[0] != ids[2], "a different trip must get a different id"
    assert len(ids[0]) == 32


def test_wait_time_provider_and_flags(make_bronze):
    row = _one(make_bronze({"shared_request_flag": "Y", "wav_request_flag": None}))
    assert row.wait_time_sec == 240
    assert row.provider == "Uber"
    assert row.shared_request is True and row.shared_ride is False
    assert row.accessibility_flag is False  # missing flag -> False, never null


def test_missing_optional_columns_become_nulls(make_bronze):
    df = make_bronze({}).drop("driver_pay", "on_scene_datetime")  # e.g. an older schema
    row = _one(df)
    assert row.driver_pay is None and row.cbd_congestion_fee is None and row.driver_arrival_ts is None


def test_output_matches_contract(make_bronze):
    out = to_canonical(make_bronze({}), source_file="t")
    assert [(f.name, f.dataType) for f in out.schema] == [(f.name, f.dataType) for f in FACT_RIDES_SCHEMA]
