"""Leakage and correctness checks for the shared ML feature definitions."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("holidays")

from ml import features as F  # noqa: E402
from ml import metrics  # noqa: E402


@pytest.fixture
def grid():
    """2 zones x 8 days of 15-min slots; requests = slot index, so lags are easy to check."""
    local = pd.date_range("2025-01-01", periods=96 * 8, freq="15min")
    rows = []
    for z in (161, 236):
        rows.append(pd.DataFrame({"zone_id": z, "slot_start_local": local,
                                  "slot_start_utc": local + pd.Timedelta(hours=5),
                                  "requests": np.arange(len(local), dtype=float) + z}))
    return pd.concat(rows, ignore_index=True)


@pytest.fixture
def zones():
    return pd.DataFrame({"zone_id": [161, 236], "borough": ["Manhattan", "Manhattan"], "is_airport": [False, False],
                         "centroid_lat": [40.758, 40.776], "centroid_lon": [-73.978, -73.956]})


@pytest.mark.parametrize("h", [1, 4])
def test_lags_never_shorter_than_horizon(h):
    assert min(F.demand_lags(h)) >= h
    assert {h, 96, 672} <= set(F.demand_lags(h))


@pytest.mark.parametrize("h", [1, 4])
def test_lag_k_is_exactly_k_slots_back_within_zone(grid, zones, h):
    df = F.build_demand_features(grid, zones, h)
    z = df[df.zone_id == 161].sort_values("slot_start_utc").reset_index(drop=True)
    i = 700
    for k in F.demand_lags(h):
        assert z.loc[i, f"lag_{k}"] == z.loc[i - k, "requests"]
    # rolling mean ends at lag H: it must not include the current or any newer slot
    assert z.loc[i, "roll_mean_4"] == pytest.approx(z.loc[i - h - 3:i - h, "requests"].mean())
    # no value crosses from one zone into the other
    assert df[df.zone_id == 236].sort_values("slot_start_utc")["lag_1" if h == 1 else f"lag_{h}"].iloc[0] != \
        z["requests"].iloc[-1]


def test_calendar_and_holiday(grid, zones):
    df = F.add_calendar(grid.copy())
    jan1 = df[df.slot_start_local == pd.Timestamp("2025-01-01 23:45")].iloc[0]
    assert (jan1.hour, jan1.slot_of_day, jan1.dow, jan1.is_holiday) == (23, 95, 2, 1)   # Wednesday, New Year
    assert df[df.slot_start_local == pd.Timestamp("2025-01-02 00:00")].iloc[0].is_holiday == 0


def test_target_encoding_uses_train_rows_only_and_leave_one_out():
    df = pd.DataFrame({"zone_id": 1, "dow": 0, "slot_of_day": 0, "requests": [10.0, 20.0, 30.0, 1000.0]})
    is_train = np.array([True, True, True, False])
    out = F.add_target_encoding(df, is_train)
    # train rows: mean of the OTHER train rows; test row: mean of all train rows
    assert out["zone_dow_slot_mean_train"].tolist() == [25.0, 20.0, 15.0, 20.0]
    assert 1000.0 not in out["zone_mean_train"].tolist()             # the test target never leaks in


def test_od_history_shrinks_rare_pairs_toward_pickup_mean():
    od = pd.DataFrame({"pickup_zone_id": [1, 1], "dropoff_zone_id": [2, 3], "hour_local": [8, 8],
                       "trips": [1000, 1], "sum_duration_sec": [600_000, 3_000], "avg_trip_miles": [2.0, 5.0]})
    pair, hourly = F.od_history(od, smoothing=20)
    common = pair.set_index("dropoff_zone_id")["od_mean_duration"]
    assert common[2] == pytest.approx(600, rel=0.02)                 # well-observed pair keeps its own mean
    assert common[3] < 1500                                          # 1 trip of 3000 s is pulled to the zone mean
    assert set(hourly.columns) == {"pickup_zone_id", "dropoff_zone_id", "hour", "od_hour_mean_duration"}


def test_metrics():
    m = metrics.regression([10, 20, 30], [12, 18, 30])
    assert m["mae"] == pytest.approx(4 / 3) and m["bias"] == 0 and m["wape"] == pytest.approx(4 / 60)
    assert metrics.gain(4.0, 5.0) == pytest.approx(0.2)
