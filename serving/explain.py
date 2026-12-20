"""Why did the model forecast this? Exact per-feature attributions (TreeSHAP).

LightGBM and XGBoost compute SHAP values for tree models natively (`pred_contrib`), so no
extra library is needed. The values add up exactly to the model's raw score:

    raw = base + Σ contribution_f

The demand models use a Poisson objective with a log link, so the forecast is
exp(raw) = exp(base) × Π exp(contribution_f): every feature *multiplies* the typical
forecast by a factor ("last 15 minutes: ×1.32"). For an identity link (squared error) the
contributions add instead ("+3.1 requests"). Features are also summed into readable groups
(recent demand, weekly pattern, zone history, time of day, weather, zone).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from serving.model_store import LoadedModel

LOG_LINK_OBJECTIVES = {"poisson", "tweedie", "gamma", "count:poisson", "reg:tweedie", "reg:gamma"}

GROUPS = {
    "recent demand": ("lag_1", "lag_2", "lag_3", "lag_4", "lag_5", "lag_6", "lag_8", "roll_mean_", "roll_std_"),
    "same time yesterday / last week": ("lag_96", "lag_672", "wk_trend"),
    "zone history (training means)": ("zone_dow_slot_mean_train", "zone_mean_train"),
    "time of day / calendar": ("hour", "slot_of_day", "dow", "is_weekend", "is_holiday", "slot_sin", "slot_cos"),
    "weather": ("temperature_2m", "precipitation", "rain", "snowfall", "wind_speed_10m", "weather_code"),
    "zone": ("zone_id", "borough_code", "is_airport"),
}


def group_of(feature: str) -> str:
    for group, prefixes in GROUPS.items():
        if any(feature == p or (p.endswith("_") and feature.startswith(p)) for p in prefixes):
            return group
    return "other"


def is_log_link(model: LoadedModel) -> bool:
    params = model.meta.get("params") or {}
    return str(params.get("objective", "")).lower() in LOG_LINK_OBJECTIVES


def contributions(model: LoadedModel, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(n x features) SHAP values and (n,) base values, in the model's raw (link) space."""
    X = model.frame(rows)
    if model.algorithm == "lightgbm":
        c = np.asarray(model.booster.predict(X, pred_contrib=True))
    else:
        import xgboost as xgb

        c = model.booster.predict(xgb.DMatrix(X, enable_categorical=True), pred_contribs=True)
    return c[:, :-1], c[:, -1]


def explain_row(model: LoadedModel, row: pd.DataFrame, top: int = 8) -> dict:
    """Attribution of one forecast row (a one-row DataFrame with the model's features)."""
    contrib, base = contributions(model, row)
    c, b = contrib[0], float(base[0])
    log = is_log_link(model)
    raw = b + float(c.sum())
    pred = math.exp(raw) if log else raw

    def effect(v: float) -> dict:
        return {"factor": round(math.exp(v), 3)} if log else {"delta": round(v, 3)}

    order = np.argsort(-np.abs(c))[:top]
    feats = [{"feature": model.features[i], "value": _plain(row.iloc[0][model.features[i]]),
              "group": group_of(model.features[i]), "shap": round(float(c[i]), 4), **effect(float(c[i]))}
             for i in order]
    by_group: dict[str, float] = {}
    for f, v in zip(model.features, c):
        by_group[group_of(f)] = by_group.get(group_of(f), 0.0) + float(v)
    groups = [{"group": g, "shap": round(v, 4), **effect(v)}
              for g, v in sorted(by_group.items(), key=lambda kv: -abs(kv[1]))]
    model_pred = float(np.asarray(model.predict(row))[0])
    return {"link": "log (effects multiply)" if log else "identity (effects add)",
            "base_value": round(math.exp(b) if log else b, 3), "prediction": round(pred, 3),
            "model_prediction": round(model_pred, 3), "additivity_error": round(abs(pred - model_pred), 6),
            "top_features": feats, "by_group": groups}


def _plain(v):
    if isinstance(v, (np.floating, float)):
        return None if np.isnan(v) else round(float(v), 3)
    if isinstance(v, (np.integer,)):
        return int(v)
    return v if isinstance(v, (int, str, bool)) or v is None else str(v)
