"""Demand forecasts for every zone, computed once per 15-min slot and cached.

All 263 zones are predicted in one vectorised call when a new slot completes; requests
for any zone in that slot are then a dictionary lookup. The cache key includes the model
version, so a new champion takes effect at the next request.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from serving import metrics
from serving import online_features as OF
from serving.model_store import LoadedModel


@dataclass
class SlotForecast:
    model: str
    version: int
    horizon_minutes: int
    based_on_slot: int          # last complete slot (UTC epoch s): the newest data used
    target_slot: int            # slot being forecast
    table: pd.DataFrame         # zone_id, forecast, last_slot_actual, + model features
    computed_ms: float


class Forecaster:
    def __init__(self):
        self._cache: dict[tuple, SlotForecast] = {}
        self._lock = threading.Lock()

    def for_slot(self, model: LoadedModel, r, last_slot: int) -> SlotForecast:
        key = (model.name, model.version, last_slot)
        with self._lock:
            hit = self._cache.get(key)
            if hit is not None:
                metrics.FORECAST_CACHE.labels(model.name, "hit").inc()
                return hit
            metrics.FORECAST_CACHE.labels(model.name, "miss").inc()
            t0 = time.perf_counter()
            rows = OF.demand_rows(model, r, last_slot)
            pred = np.clip(model.predict(rows), 0, None)          # counts cannot be negative
            h = int(model.meta["horizon_slots"])
            table = rows.assign(forecast=pred.round(2), last_slot_actual=rows[f"lag_{h}"].astype(int))
            fc = SlotForecast(model.name, model.version, 15 * h, last_slot, last_slot + h * OF.SLOT_SEC,
                              table, round((time.perf_counter() - t0) * 1000, 1))
            self._cache = {k: v for k, v in self._cache.items() if k[2] >= last_slot - OF.SLOT_SEC}  # keep it small
            self._cache[key] = fc
            metrics.FORECAST_COMPUTE.labels(model.name).observe(fc.computed_ms / 1000)
            try:
                metrics.log_forecast(r, model.name, fc.target_slot, table)   # scored later: live MAE
            except Exception:
                pass                                                        # never fail a request on logging
            return fc

    @staticmethod
    def zone(fc: SlotForecast, zone_id: int) -> dict:
        row = fc.table[fc.table["zone_id"] == zone_id]
        if row.empty:
            raise KeyError(zone_id)
        x = row.iloc[0]
        return {"zone_id": zone_id, "forecast_requests": float(x["forecast"]),
                "last_slot_requests": int(x["last_slot_actual"]),
                "same_slot_last_week": float(x["lag_672"]), "typical_for_slot": float(x["zone_dow_slot_mean_train"])}
