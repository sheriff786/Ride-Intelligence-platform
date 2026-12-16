"""Fit, save and log XGBoost / LightGBM models the same way for every task."""
from __future__ import annotations

import json
import os
import pathlib
import time

import numpy as np
import pandas as pd

from common.config import ROOT

ARTIFACT_DIR = ROOT / ".tmp" / "ml_artifacts"


def as_categorical(df: pd.DataFrame, categories: dict[str, list]) -> pd.DataFrame:
    """Fixed category lists (stored in the model metadata) so codes match at serving time."""
    for col, cats in categories.items():
        df[col] = pd.Categorical(df[col], categories=cats)
    return df


def fit_xgboost(params: dict, X_tr, y_tr, X_va, y_va):
    import xgboost as xgb

    p = dict(params)
    model = xgb.XGBRegressor(enable_categorical=True, n_jobs=os.cpu_count(), **p)
    t0 = time.time()
    model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    return model, {"best_iteration": int(model.best_iteration), "fit_sec": round(time.time() - t0, 1)}


def fit_lightgbm(params: dict, X_tr, y_tr, X_va, y_va):
    import lightgbm as lgb

    p = dict(params)
    stop = p.pop("early_stopping_rounds")
    model = lgb.LGBMRegressor(n_jobs=os.cpu_count(), **p)
    t0 = time.time()
    model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], eval_metric="l1",
              callbacks=[lgb.early_stopping(stop, verbose=False)])
    return model, {"best_iteration": int(model.best_iteration_), "fit_sec": round(time.time() - t0, 1)}


FITTERS = {"xgboost": fit_xgboost, "lightgbm": fit_lightgbm}


def importance(model, algorithm: str, features: list[str], top: int = 15) -> dict[str, float]:
    if algorithm == "xgboost":
        gain = model.get_booster().get_score(importance_type="total_gain")
    else:
        gain = dict(zip(features, model.booster_.feature_importance(importance_type="gain")))
    total = sum(gain.values()) or 1.0
    ranked = sorted(((k, v / total) for k, v in gain.items()), key=lambda kv: -kv[1])[:top]
    return {k: round(float(v), 4) for k, v in ranked}


def save(model, algorithm: str, name: str, meta: dict) -> list[pathlib.Path]:
    """Model file + metadata JSON (features, categories, metrics) in .tmp/ml_artifacts/<name>/."""
    out = ARTIFACT_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    if algorithm == "xgboost":
        model_path = out / "model.json"
        model.save_model(model_path)
    else:
        model_path = out / "model.txt"
        model.booster_.save_model(str(model_path), num_iteration=model.best_iteration_)
    meta_path = out / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, default=_json_default), encoding="utf-8")
    return [model_path, meta_path]


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    return str(o)


def mlflow_run(experiment: str, run_name: str):
    import mlflow

    from ml.features import cfg

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", cfg()["mlflow"]["tracking_uri"]))
    mlflow.set_experiment(experiment)
    return mlflow.start_run(run_name=run_name)


def log_model(model, algorithm: str, registered_name: str, promoted: bool) -> None:
    """Log the model to MLflow's registry; the champion also gets the 'champion' alias there."""
    import mlflow
    from mlflow import MlflowClient

    flavor = mlflow.xgboost if algorithm == "xgboost" else mlflow.lightgbm
    info = flavor.log_model(model, name="model", registered_model_name=registered_name)
    if promoted and info.registered_model_version is not None:
        MlflowClient().set_registered_model_alias(registered_name, "champion", info.registered_model_version)
