"""Demand forecasts for every zone, computed once per 15-min slot and cached.

All 263 zones are predicted in one vectorised call when a new slot completes; requests
for any zone in that slot are then a dictionary lookup. The cache key includes the model
version, so a new champion takes effect at the next request.

Keeping slow work off the request path (Week 6):

  * Precompute. `Refresher` (a background thread started by the API) watches the serving
    clock and computes the new slot for every demand model as soon as the slot closes, so
    requests normally find it ready.
  * Single flight. Each (model, version, slot) is computed by one thread; others that need
    the same key wait for that result instead of computing it again. Keys are locked
    separately, so a recompute of one model never blocks cache hits on another.
  * Stale while revalidate. If a request arrives while its slot is still being computed and
    the previous slot's forecast is in the cache, it gets that one at once (the response
    says which slot it is based on) instead of waiting. Set `forecast.serve_stale: false`
    to always wait for the new slot.
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ml.uncertainty import interval
from serving import metrics
from serving import online_features as OF
from serving.model_store import LoadedModel

log = logging.getLogger(__name__)


@dataclass
class SlotForecast:
    model: str
    version: int
    horizon_minutes: int
    based_on_slot: int          # last complete slot (UTC epoch s): the newest data used
    target_slot: int            # slot being forecast
    table: pd.DataFrame         # zone_id, forecast, last_slot_actual, + model features
    computed_ms: float
    by_zone: dict = field(default_factory=dict, repr=False)   # zone_id -> response fields


class Forecaster:
    def __init__(self, serve_stale: bool = True):
        self.serve_stale = serve_stale
        self._cache: dict[tuple, SlotForecast] = {}
        self._inflight: dict[tuple, threading.Event] = {}
        self._lock = threading.Lock()                  # guards the two dicts only, never held while computing

    # ------------------------------------------------------------------ cache
    def _latest(self, model: LoadedModel, before_slot: int) -> SlotForecast | None:
        older = [v for (n, ver, s), v in self._cache.items()
                 if n == model.name and ver == model.version and s < before_slot]
        return max(older, key=lambda f: f.based_on_slot) if older else None

    def for_slot(self, model: LoadedModel, r, last_slot: int, allow_stale: bool | None = None) -> SlotForecast:
        key = (model.name, model.version, last_slot)
        allow_stale = self.serve_stale if allow_stale is None else allow_stale
        while True:
            with self._lock:
                hit = self._cache.get(key)
                if hit is not None:
                    metrics.FORECAST_CACHE.labels(model.name, "hit").inc()
                    return hit
                pending = self._inflight.get(key)
                if pending is None:                    # nobody is computing it: this thread will
                    pending = self._inflight[key] = threading.Event()
                    owner = True
                else:
                    owner = False
                    stale = self._latest(model, last_slot) if allow_stale else None
                    if stale is not None:
                        metrics.FORECAST_CACHE.labels(model.name, "stale").inc()
                        return stale
            if owner:
                break
            pending.wait(timeout=30)                   # another thread is computing this key

        try:
            metrics.FORECAST_CACHE.labels(model.name, "miss").inc()
            fc = self._compute(model, r, last_slot)
            with self._lock:
                # keep this slot and the one before it (stale answers during the next recompute)
                self._cache = {k: v for k, v in self._cache.items() if k[2] >= last_slot - OF.SLOT_SEC}
                self._cache[key] = fc
            return fc
        finally:
            with self._lock:
                self._inflight.pop(key, None)
            pending.set()

    def _compute(self, model: LoadedModel, r, last_slot: int) -> SlotForecast:
        t0 = time.perf_counter()
        rows = OF.demand_rows(model, r, last_slot)
        pred = np.clip(model.predict(rows), 0, None)              # counts cannot be negative
        h = int(model.meta["horizon_slots"])
        table = rows.assign(forecast=pred.round(2), last_slot_actual=rows[f"lag_{h}"].astype(int))
        conf = model.extras.get("conformal")
        if conf:                                       # split-conformal intervals (ml/uncertainty.py)
            for level, q in conf["quantiles"].items():
                lo, hi = interval(pred, q, conf["method"])
                pct = int(round(float(level) * 100))
                table[f"lo{pct}"], table[f"hi{pct}"] = lo.round(1), hi.round(1)
        fc = SlotForecast(model.name, model.version, 15 * h, last_slot, last_slot + h * OF.SLOT_SEC,
                          table, round((time.perf_counter() - t0) * 1000, 1))
        fc.by_zone = {
            int(z): {"zone_id": int(z), "forecast_requests": float(f), "last_slot_requests": int(a),
                     "same_slot_last_week": float(w), "typical_for_slot": float(t)}
            for z, f, a, w, t in zip(table["zone_id"], table["forecast"], table["last_slot_actual"],
                                     table["lag_672"], table["zone_dow_slot_mean_train"])}
        for pct in (80, 90):
            if f"lo{pct}" in table:
                for z, lo, hi in zip(table["zone_id"], table[f"lo{pct}"], table[f"hi{pct}"]):
                    fc.by_zone[int(z)][f"interval_{pct}"] = [float(lo), float(hi)]
        metrics.FORECAST_COMPUTE.labels(model.name).observe(fc.computed_ms / 1000)
        try:
            metrics.log_forecast(r, model.name, fc.target_slot, table)   # scored later: live MAE
        except Exception:
            pass                                                        # never fail a request on logging
        return fc

    @staticmethod
    def zone(fc: SlotForecast, zone_id: int) -> dict:
        if zone_id not in fc.by_zone:
            raise KeyError(zone_id)
        return dict(fc.by_zone[zone_id])


class Refresher(threading.Thread):
    """Computes each new slot for every demand model as soon as the serving clock reaches it."""

    def __init__(self, forecaster: Forecaster, models: callable, r, clock: callable, interval: float = 1.0):
        super().__init__(daemon=True, name="forecast-refresher")
        self.forecaster, self.models, self.r, self.clock, self.interval = forecaster, models, r, clock, interval
        self.stop_event = threading.Event()
        self.refreshes = 0

    def run(self) -> None:
        while not self.stop_event.is_set():
            try:
                last_slot = self.clock()
                for model in self.models():
                    self.forecaster.for_slot(model, self.r, last_slot, allow_stale=False)
                self.refreshes += 1
            except Exception:                         # Redis down, model reload in progress...
                log.exception("forecast refresh failed; retrying")
            self.stop_event.wait(self.interval)

    def stop(self) -> None:
        self.stop_event.set()
