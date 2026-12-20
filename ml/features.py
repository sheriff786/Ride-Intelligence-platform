"""Feature definitions shared by training (batch) and serving (Week 4 API / streaming).

Training builds features from Gold; the online path will call the same functions on the
recent history it keeps in Redis. One definition, so training and serving cannot drift.

Leakage rules enforced here:
  * a demand feature for horizon H only uses slots at least H steps in the past;
  * target encodings (zone x weekday x slot means) are computed from the train split only
    (see `add_target_encoding`), with leave-one-out on the train rows themselves;
  * ETA features use only what is known when the ride is requested (no actual duration,
    distance driven or final fare).
"""
from __future__ import annotations

import functools

import numpy as np
import pandas as pd

from common.config import ROOT, load_config

SLOTS_PER_DAY = 96
# Fixed order, so the integer codes never change between training and serving.
BOROUGHS = ["Bronx", "Brooklyn", "EWR", "Manhattan", "N/A", "Queens", "Staten Island", "Unknown"]


@functools.lru_cache
def cfg() -> dict:
    return load_config("ml")


# ---------------------------------------------------------------- calendar + context
@functools.lru_cache
def holiday_dates(years: tuple[int, ...] = (2024, 2025, 2026)) -> frozenset:
    import holidays

    return frozenset(holidays.country_holidays("US", subdiv="NY", years=list(years)).keys())


def add_calendar(df: pd.DataFrame, ts_local: str = "slot_start_local") -> pd.DataFrame:
    """Hour, 15-min slot, weekday, weekend/holiday flags and a cyclical time-of-day."""
    ts = pd.to_datetime(df[ts_local])
    df["hour"] = ts.dt.hour.astype("int8")
    df["slot_of_day"] = (ts.dt.hour * 4 + ts.dt.minute // 15).astype("int16")
    df["dow"] = ts.dt.day_of_week.astype("int8")                      # Monday = 0
    df["is_weekend"] = (df["dow"] >= 5).astype("int8")
    df["is_holiday"] = ts.dt.date.isin(list(holiday_dates())).astype("int8")
    angle = 2 * np.pi * df["slot_of_day"] / SLOTS_PER_DAY            # 23:45 sits next to 00:00
    df["slot_sin"] = np.sin(angle).astype("float32")
    df["slot_cos"] = np.cos(angle).astype("float32")
    return df


@functools.lru_cache
def weather_table() -> pd.DataFrame:
    """Open-Meteo hourly weather, New York local time, one row per hour."""
    w = cfg()["weather"]
    path = ROOT / w["path"]
    lines = path.read_text(encoding="utf-8").splitlines()
    header = next(i for i, line in enumerate(lines) if line.startswith("time,"))
    df = pd.read_csv(path, skiprows=header, encoding="utf-8")
    df.columns = [c.split(" (")[0] for c in df.columns]
    df["_wx_hour"] = pd.to_datetime(df.pop("time"))
    return df[["_wx_hour", *w["columns"]]].astype({c: "float32" for c in w["columns"]})


def add_weather(df: pd.DataFrame, ts_local: str = "slot_start_local") -> pd.DataFrame:
    """Join the weather of the local hour the slot (or request) falls in."""
    hour = pd.to_datetime(df[ts_local]).dt.floor("h").astype("datetime64[us]")
    wx = weather_table().astype({"_wx_hour": "datetime64[us]"})
    return df.assign(_wx_hour=hour).merge(wx, on="_wx_hour", how="left").drop(columns="_wx_hour")


def zone_attributes(zones: pd.DataFrame) -> pd.DataFrame:
    """zone_id -> is_airport, borough_code, centroid (from silver/taxi_zones)."""
    z = zones[["zone_id", "borough", "is_airport", "centroid_lat", "centroid_lon"]].copy()
    z["borough_code"] = z["borough"].map({b: i for i, b in enumerate(BOROUGHS)}).fillna(-1).astype("int8")
    z["is_airport"] = z["is_airport"].astype("int8")
    return z.drop(columns="borough")


# ---------------------------------------------------------------- demand
def demand_lags(horizon: int) -> list[int]:
    d = cfg()["demand"]
    lags = sorted({horizon, *(horizon + k for k in d["lags_extra"]), *d["seasonal_lags"]})
    assert min(lags) >= horizon, "leakage: a lag shorter than the horizon"
    return lags


def build_demand_features(grid: pd.DataFrame, zones: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """One row per zone x 15-min slot: target `requests` plus features available `horizon`
    slots earlier. `grid` is gold/zone_demand: dense (every zone, every slot), so a shift by
    k rows within a zone is exactly k x 15 minutes back."""
    df = grid.sort_values(["zone_id", "slot_start_utc"]).reset_index(drop=True)
    df["requests"] = df["requests"].astype("float32")
    by_zone = df.groupby("zone_id", sort=False)["requests"]

    for k in demand_lags(horizon):
        df[f"lag_{k}"] = by_zone.shift(k).astype("float32")

    latest = by_zone.shift(horizon)                     # newest value allowed at this horizon
    roll = latest.groupby(df["zone_id"], sort=False)
    for w in cfg()["demand"]["rolling_windows"]:
        df[f"roll_mean_{w}"] = roll.transform(lambda s, w=w: s.rolling(w, min_periods=1).mean()).astype("float32")
    df["roll_std_16"] = roll.transform(lambda s: s.rolling(16, min_periods=2).std()).astype("float32")
    df["wk_trend"] = (df[f"lag_{horizon}"] - df["lag_672"]).astype("float32")

    df = add_calendar(df)
    df = add_weather(df)
    df = df.merge(zone_attributes(zones)[["zone_id", "is_airport", "borough_code"]], on="zone_id", how="left")
    df["horizon"] = horizon
    return df


def assign_split(df: pd.DataFrame, ts_local: str = "slot_start_local") -> pd.DataFrame:
    s = cfg()["splits"]
    ts = pd.to_datetime(df[ts_local])
    keep = (ts >= s["train_from"]) & (ts < pd.Timestamp(s["data_until"]))
    df = df[keep].copy()
    ts = ts[keep]
    df["split"] = np.select([ts < s["val_from"], ts < s["test_from"]], ["train", "val"], default="test")
    return df


def add_target_encoding(df: pd.DataFrame, is_train: np.ndarray) -> pd.DataFrame:
    """Historical means per zone x weekday x slot and per zone, from training rows only.
    Train rows get leave-one-out values so they never see their own target."""
    df = df.reset_index(drop=True)
    is_tr = np.asarray(is_train, dtype=bool)
    y = df["requests"].to_numpy()
    tr = df[is_tr]
    keys = ["zone_id", "dow", "slot_of_day"]
    fine = tr.groupby(keys)["requests"].agg(s="sum", n="count").reset_index()
    coarse = tr.groupby("zone_id")["requests"].agg(zs="sum", zn="count").reset_index()
    df = df.merge(fine, on=keys, how="left").merge(coarse, on="zone_id", how="left")   # left merge keeps row order
    df["zone_dow_slot_mean_train"] = np.where(
        is_tr, (df["s"] - y) / (df["n"] - 1).clip(lower=1), df["s"] / df["n"]).astype("float32")
    df["zone_mean_train"] = np.where(
        is_tr, (df["zs"] - y) / (df["zn"] - 1).clip(lower=1), df["zs"] / df["zn"]).astype("float32")
    return df.drop(columns=["s", "n", "zs", "zn"])


def demand_feature_columns(horizon: int) -> list[str]:
    w = cfg()["weather"]["columns"]
    lags = [f"lag_{k}" for k in demand_lags(horizon)]
    rolls = [f"roll_mean_{x}" for x in cfg()["demand"]["rolling_windows"]] + ["roll_std_16", "wk_trend"]
    return ["zone_id", "borough_code", "is_airport",
            "hour", "slot_of_day", "dow", "is_weekend", "is_holiday", "slot_sin", "slot_cos",
            *w, *lags, *rolls, "zone_dow_slot_mean_train", "zone_mean_train"]


# ---------------------------------------------------------------- ETA
def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return (2 * 6371.0 * np.arcsin(np.sqrt(a))).astype("float32")


def od_history(od: pd.DataFrame, smoothing: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Historical zone-pair travel times from gold/od_aggregates over the stats window.
    Rare pairs are shrunk toward their pickup zone's mean (smoothing = pseudo-trips)."""
    od = od.assign(sum_miles=od["avg_trip_miles"] * od["trips"])
    pu = od.groupby("pickup_zone_id").agg(pt=("trips", "sum"), pd_=("sum_duration_sec", "sum"))
    pu["pu_mean"] = pu["pd_"] / pu["pt"]
    pair = od.groupby(["pickup_zone_id", "dropoff_zone_id"]).agg(
        od_trips=("trips", "sum"), dur=("sum_duration_sec", "sum"), miles=("sum_miles", "sum")).reset_index()
    pair = pair.merge(pu[["pu_mean"]], left_on="pickup_zone_id", right_index=True, how="left")
    pair["od_mean_duration"] = ((pair["dur"] + smoothing * pair["pu_mean"]) / (pair["od_trips"] + smoothing)).astype("float32")
    pair["od_speed_kmh"] = (pair["miles"] * 1.609344 / (pair["dur"] / 3600)).replace([np.inf, -np.inf], np.nan).astype("float32")
    pair = pair[["pickup_zone_id", "dropoff_zone_id", "od_trips", "od_mean_duration", "od_speed_kmh"]]

    hourly = od.groupby(["pickup_zone_id", "dropoff_zone_id", "hour_local"]).agg(
        t=("trips", "sum"), d=("sum_duration_sec", "sum")).reset_index()
    hourly = hourly.merge(pair[["pickup_zone_id", "dropoff_zone_id", "od_mean_duration"]],
                          on=["pickup_zone_id", "dropoff_zone_id"], how="left")
    hourly["od_hour_mean_duration"] = ((hourly["d"] + smoothing * hourly["od_mean_duration"])
                                       / (hourly["t"] + smoothing)).astype("float32")
    hourly = hourly.rename(columns={"hour_local": "hour"})[
        ["pickup_zone_id", "dropoff_zone_id", "hour", "od_hour_mean_duration"]]
    return pair, hourly


MAX_ZONE_ID = 265            # TLC zone ids run 1..265 (264/265 = unknown); dense tables are sized by this


def _dense(df: pd.DataFrame, keys: list[str], col: str, shape: tuple) -> np.ndarray:
    """One value column of a zone-pair table as a dense array indexed by its keys (NaN = no row)."""
    dtype = df[col].dtype if pd.api.types.is_float_dtype(df[col]) else np.float64
    arr = np.full(shape, np.nan, dtype=dtype)
    idx = tuple(df[k].to_numpy().astype(np.int64) for k in keys)
    ok = np.logical_and.reduce([(i >= 0) & (i < n) for i, n in zip(idx, shape)])
    arr[tuple(i[ok] for i in idx)] = df[col].to_numpy()[ok]
    return arr


def _take(arr: np.ndarray, *idx: pd.Series) -> np.ndarray:
    """arr[idx...] with NaN where a key is outside the table: a left join by array indexing."""
    keys = [np.asarray(i, dtype=np.int64) for i in idx]
    ok = np.logical_and.reduce([(k >= 0) & (k < n) for k, n in zip(keys, arr.shape)])
    out = np.full(len(keys[0]), np.nan, dtype=arr.dtype)
    out[ok] = arr[tuple(k[ok] for k in keys)]
    return out


def eta_lookups(zones: pd.DataFrame, pair: pd.DataFrame, hourly: pd.DataFrame) -> dict:
    """The lookup tables of the ETA features, prepared for fast left joins.

    Zone attributes are indexed by zone id; the zone-pair history (59k pairs, 850k
    pair x hour rows) becomes dense arrays indexed [pickup, dropoff(, hour)], so a lookup is
    array indexing instead of a hash join. Serving builds this once per model
    (serving.online_features.eta_rows); training builds it per call in `build_eta_features`."""
    z = zone_attributes(zones)
    n = MAX_ZONE_ID + 1
    pk = ["pickup_zone_id", "dropoff_zone_id"]
    return {"pu": z.add_prefix("pu_").set_index("pu_zone_id"),
            "do": z.add_prefix("do_").set_index("do_zone_id"),
            "pair": {c: _dense(pair, pk, c, (n, n)) for c in ("od_trips", "od_mean_duration", "od_speed_kmh")},
            "hourly": _dense(hourly, [*pk, "hour"], "od_hour_mean_duration", (n, n, 24))}


def build_eta_features(trips: pd.DataFrame, zones: pd.DataFrame,
                       pair: pd.DataFrame, hourly: pd.DataFrame) -> pd.DataFrame:
    """Request-time features for trip duration: where from, where to, when, weather,
    straight-line distance between zone centroids, historical zone-pair travel times."""
    return eta_features_from_lookups(trips, eta_lookups(zones, pair, hourly))


def eta_features_from_lookups(trips: pd.DataFrame, lk: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """`build_eta_features` with prebuilt `eta_lookups`: the one implementation both use."""
    df = trips.join(lk["pu"], on="pickup_zone_id").join(lk["do"], on="dropoff_zone_id")
    df["centroid_km"] = haversine_km(df["pu_centroid_lat"], df["pu_centroid_lon"],
                                     df["do_centroid_lat"], df["do_centroid_lon"])
    df["same_zone"] = (df["pickup_zone_id"] == df["dropoff_zone_id"]).astype("int8")
    df["shared_request"] = df["shared_request"].fillna(False).astype("int8")
    df = add_calendar(df, ts_local="request_local")
    df = add_weather(df, ts_local="request_local")
    pu, do = df["pickup_zone_id"], df["dropoff_zone_id"]
    for col, arr in lk["pair"].items():
        df[col] = _take(arr, pu, do)
    df["od_hour_mean_duration"] = _take(lk["hourly"], pu, do, df["hour"])
    df["od_trips"] = df["od_trips"].fillna(0).astype("float32")
    return df.reset_index(drop=True)


def eta_feature_columns() -> list[str]:
    w = cfg()["weather"]["columns"]
    return ["pickup_zone_id", "dropoff_zone_id", "pu_borough_code", "do_borough_code",
            "pu_is_airport", "do_is_airport", "centroid_km", "same_zone", "shared_request",
            "hour", "slot_of_day", "dow", "is_weekend", "is_holiday", "slot_sin", "slot_cos",
            *w, "od_trips", "od_mean_duration", "od_speed_kmh", "od_hour_mean_duration"]
