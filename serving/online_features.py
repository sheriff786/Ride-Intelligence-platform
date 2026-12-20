"""Online features: the model inputs for "now", built from Redis with the training code.

Demand. To forecast slot T (H slots after the last complete slot L = T - H) the model needs
counts back to T - 672 (one week). They are read from Redis `demand:{zone}` into the same
dense zone x slot table that gold/zone_demand is, slots after L get a placeholder, and
`ml.features.build_demand_features` computes every lag, rolling mean, calendar and weather
column exactly as in training. Placeholders are never read for row T: every lag and rolling
window there ends at L or earlier (the leakage rule `min(lags) >= H`). Target encodings
come from the model's own training rows (serving.model_store).

ETA. The same feature code as training (`ml.features.eta_features_from_lookups`), with the
zone-pair history the model was trained with, indexed once per model (`eta_lookups`).
"""
from __future__ import annotations

import functools
import time

import pandas as pd

from common import lake
from ml import features as F
from ml import io as lake_io
from serving.model_store import LoadedModel, cfg
from streaming import redis_store

SLOT_SEC = redis_store.SLOT_SEC
WEEK_SLOTS = 672
TZ = "America/New_York"


@functools.lru_cache
def zones() -> pd.DataFrame:
    return lake_io.read_parquet(lake.SILVER_ZONES)


def now_ms(r) -> int:
    """The serving clock: newest event seen by the stream during a replay, else wall time."""
    if cfg()["clock"]["source"] == "stream":
        ms = r.hget("stream:stats", "last_event_ms")
        if ms:
            return int(ms)
    return int(time.time() * 1000)


def last_complete_slot(ms: int) -> int:
    """Start (UTC epoch s) of the newest 15-min slot that has fully ended."""
    return (ms // 1000) // SLOT_SEC * SLOT_SEC - SLOT_SEC


def to_local(epoch_s) -> pd.Series:
    return pd.to_datetime(pd.Series(epoch_s), unit="s", utc=True).dt.tz_convert(TZ).dt.tz_localize(None)


def history_grid(r, zone_ids: list[int], first_slot: int, last_slot: int) -> pd.DataFrame:
    """Dense zone x slot table of request counts from Redis (missing slot = 0)."""
    slots = list(range(first_slot, last_slot + SLOT_SEC, SLOT_SEC))
    fields = [str(s) for s in slots]
    pipe = r.pipeline(transaction=False)
    for z in zone_ids:
        pipe.hmget(f"demand:{z}", fields)
    counts = pipe.execute()
    rows = len(slots)
    df = pd.DataFrame({
        "zone_id": [z for z in zone_ids for _ in range(rows)],
        "slot_epoch": slots * len(zone_ids),
        "requests": [int(v) if v is not None else 0 for vals in counts for v in vals],
    })
    df["slot_start_utc"] = pd.to_datetime(df["slot_epoch"], unit="s")
    df["slot_start_local"] = to_local(df["slot_epoch"]).to_numpy()
    return df


def demand_rows(model: LoadedModel, r, last_slot: int, zone_ids: list[int] | None = None) -> pd.DataFrame:
    """One feature row per zone for target slot T = last_slot + H slots."""
    h = int(model.meta["horizon_slots"])
    zone_ids = zone_ids or [int(z) for z in zones()["zone_id"] if 1 <= z <= 263]
    target = last_slot + h * SLOT_SEC
    grid = history_grid(r, zone_ids, target - WEEK_SLOTS * SLOT_SEC, last_slot)
    future = [last_slot + k * SLOT_SEC for k in range(1, h + 1)]           # unknown yet: placeholders
    pad = pd.DataFrame({"zone_id": [z for z in zone_ids for _ in future], "slot_epoch": future * len(zone_ids),
                        "requests": 0})
    pad["slot_start_utc"] = pd.to_datetime(pad["slot_epoch"], unit="s")
    pad["slot_start_local"] = to_local(pad["slot_epoch"]).to_numpy()
    grid = pd.concat([grid, pad], ignore_index=True)

    feats = F.build_demand_features(grid, zones(), h)
    rows = feats[feats["slot_epoch"] == target].drop(columns=["requests"])
    rows = rows.merge(model.extras["fine"], on=["zone_id", "dow", "slot_of_day"], how="left") \
               .merge(model.extras["coarse"], on="zone_id", how="left")
    return rows.reset_index(drop=True)


def eta_rows(model: LoadedModel, requests: pd.DataFrame) -> pd.DataFrame:
    """requests: pickup_zone_id, dropoff_zone_id, request_local (NY time), shared_request."""
    lk = model.extras.get("lookups")
    if lk is None:                                     # built once per model, then reused
        lk = model.extras["lookups"] = F.eta_lookups(zones(), model.extras["pair"], model.extras["hourly"])
    return F.eta_features_from_lookups(requests, lk)
