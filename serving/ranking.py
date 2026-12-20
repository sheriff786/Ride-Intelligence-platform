"""Driver repositioning: where should an idle driver go next?

For every zone, compare forecast demand for the next 15 minutes with the drivers free there
now:  shortfall = max(forecast - free drivers, 0).  An idle driver is offered the
`ranking.candidate_zones` nearest zones (its own included), each scored

    score = shortfall / (1 + travel_minutes / travel_penalty_minutes)

so a large shortage far away competes fairly with a smaller one next door. Travel time is
straight-line centroid distance at `travel_speed_kmh`. The functions below are pure (no
Redis, no models) so the rule is unit-tested directly.
"""
from __future__ import annotations

import functools

import numpy as np
import pandas as pd

from ml.features import haversine_km
from serving.model_store import cfg


@functools.lru_cache
def distance_matrix(zones_key: tuple) -> pd.DataFrame:
    """Centroid distance (km) between every pair of zones with a centroid."""
    ids, lat, lon = map(np.array, zip(*zones_key))
    d = haversine_km(lat[:, None], lon[:, None], lat[None, :], lon[None, :])
    return pd.DataFrame(d, index=ids, columns=ids)


def zones_key(zones: pd.DataFrame) -> tuple:
    z = zones.dropna(subset=["centroid_lat"]).query("1 <= zone_id <= 263")
    return tuple(zip(z["zone_id"].astype(int), z["centroid_lat"], z["centroid_lon"]))


def zone_balance(forecast: pd.DataFrame, free: dict[int, int]) -> pd.DataFrame:
    """forecast: zone_id, forecast -> + free_drivers, shortfall, surplus."""
    b = forecast[["zone_id", "forecast"]].copy()
    b["free_drivers"] = b["zone_id"].map(free).fillna(0).astype(int)
    b["shortfall"] = (b["forecast"] - b["free_drivers"]).clip(lower=0).round(2)
    b["surplus"] = (b["free_drivers"] - b["forecast"]).clip(lower=0).round(2)
    return b


def score(forecast: np.ndarray, supply: np.ndarray, travel_minutes: np.ndarray, penalty_minutes: float) -> np.ndarray:
    """The ranking rule on arrays (one entry per candidate zone):
    max(forecast - supply, 0) / (1 + travel_minutes / penalty_minutes).
    Used by the offline policy evaluation (ml/policy_eval.py); `recommend` applies the same rule."""
    shortfall = np.clip(np.asarray(forecast, dtype=np.float64) - supply, 0, None)
    return shortfall / (1 + np.asarray(travel_minutes, dtype=np.float64) / penalty_minutes)


def recommend(driver_zone: int, balance: pd.DataFrame, dist: pd.DataFrame) -> list[dict]:
    r = cfg()["ranking"]
    if driver_zone not in dist.index:
        return []
    near = dist.loc[driver_zone].nsmallest(r["candidate_zones"])
    cand = balance.set_index("zone_id").reindex(near.index).dropna(subset=["forecast"])
    minutes = near.reindex(cand.index).astype("float64") / r["travel_speed_kmh"] * 60
    cand = cand.assign(travel_minutes=minutes.round(1),
                       score=(cand["shortfall"] / (1 + minutes / r["travel_penalty_minutes"])).round(3))
    best = cand[cand["score"] > 0].sort_values("score", ascending=False).head(r["top_k"])
    return [{"zone_id": int(z), "score": float(x.score), "forecast_requests": float(x.forecast),
             "free_drivers": int(x.free_drivers), "shortfall": float(x.shortfall),
             "travel_minutes": float(x.travel_minutes)} for z, x in best.iterrows()]


def hotspots(balance: pd.DataFrame, n: int = 10) -> dict:
    short = balance.sort_values("shortfall", ascending=False).head(n)
    surplus = balance.sort_values("surplus", ascending=False).head(n)
    cols = ["zone_id", "forecast", "free_drivers"]
    return {"undersupplied": short[cols + ["shortfall"]].to_dict("records"),
            "oversupplied": surplus[cols + ["surplus"]].to_dict("records"),
            "total_shortfall": float(balance["shortfall"].sum()),
            "total_idle_surplus": float(balance["surplus"].sum())}
