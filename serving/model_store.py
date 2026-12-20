"""Load the champion models the API serves.

For each model name the registry (Neon meta.model_registry) says which version is the
champion and where its files are (Neon Object Storage, models/<name>/v<N>/). Files are
downloaded once into `models.cache_dir` and reused; a new champion is a new folder, so a
reload never mixes versions.

A LoadedModel carries everything needed to predict exactly as in training:
  * the booster (LightGBM model.txt or XGBoost model.json);
  * the ordered feature list and the category lists (meta.json);
  * demand: target-encoding tables rebuilt from the model's training rows;
  * ETA: the zone-pair history it was trained with (od_history.parquet).
"""
from __future__ import annotations

import functools
import json
import pathlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from common import neon
from common.config import ROOT, load_config
from ml import io as lake_io
from ml import registry


@functools.lru_cache
def cfg() -> dict:
    return load_config("serving")


@dataclass
class LoadedModel:
    name: str
    version: int
    algorithm: str
    meta: dict
    booster: object
    extras: dict = field(default_factory=dict)

    @property
    def features(self) -> list[str]:
        return self.meta["features"]

    def frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """Columns in training order, categoricals with the training category lists."""
        X = df[self.features].copy()
        for col, cats in self.meta["categories"].items():
            X[col] = pd.Categorical(X[col], categories=cats)
        return X

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = self.frame(df)
        if self.algorithm == "lightgbm":
            return self.booster.predict(X)
        # inplace_predict skips building a DMatrix: same numbers, ~2x faster for small batches.
        return self.booster.inplace_predict(X)

    def info(self) -> dict:
        m = self.meta.get("metrics", {})
        return {"name": self.name, "version": self.version, "algorithm": self.algorithm,
                "test_mae": m.get("test", {}).get("mae"), "features": len(self.features),
                "train_window": self.meta.get("train_window")}


def _download(name: str, version: int) -> pathlib.Path:
    """models/<name>/v<N>/* from Neon Object Storage -> cache_dir/<name>/v<N>/ (once)."""
    target = ROOT / cfg()["models"]["cache_dir"] / name / f"v{version}"
    if (target / "meta.json").exists():
        return target
    target.mkdir(parents=True, exist_ok=True)
    s3, bucket = neon.storage_client(), neon.artifact_bucket()
    prefix = f"models/{name}/v{version}/"
    for obj in s3.list_objects_v2(Bucket=bucket, Prefix=prefix).get("Contents", []):
        s3.download_file(bucket, obj["Key"], str(target / obj["Key"][len(prefix):]))
    if not (target / "meta.json").exists():
        raise FileNotFoundError(f"no model files under {bucket}/{prefix}")
    return target


def _booster(path: pathlib.Path, algorithm: str):
    if algorithm == "lightgbm":
        import lightgbm as lgb

        return lgb.Booster(model_file=str(path / "model.txt"))
    import xgboost as xgb

    booster = xgb.Booster()
    booster.load_model(str(path / "model.json"))
    return booster


def _demand_target_encoding(meta: dict, folder: pathlib.Path) -> dict[str, pd.DataFrame]:
    """Zone x weekday x slot and zone means over the model's training rows: the values the
    model saw for every non-training row (ml.features.add_target_encoding)."""
    cache = folder / "target_encoding.parquet"
    if not cache.exists():
        folder_key = meta["feature_table"].rsplit("/", 1)[0]          # .../demand_h1/features.parquet -> folder
        t = lake_io.read_parquet(folder_key, columns=["split", "zone_id", "dow", "slot_of_day", "requests"])
        t = t[t["split"] == "train"]
        fine = t.groupby(["zone_id", "dow", "slot_of_day"])["requests"].mean().rename("zone_dow_slot_mean_train")
        coarse = t.groupby("zone_id")["requests"].mean().rename("zone_mean_train")
        fine.reset_index().merge(coarse.reset_index(), on="zone_id").to_parquet(cache, index=False)
    te = pd.read_parquet(cache)
    return {"fine": te[["zone_id", "dow", "slot_of_day", "zone_dow_slot_mean_train"]].astype(
                {"zone_dow_slot_mean_train": "float32"}),
            "coarse": te[["zone_id", "zone_mean_train"]].drop_duplicates().astype({"zone_mean_train": "float32"})}


def _conformal(name: str, version: int, folder: pathlib.Path) -> dict | None:
    """Prediction-interval calibration (ml/uncertainty.py), if one was made for this version."""
    path = folder / "conformal.json"
    if not path.exists():
        try:                                           # made after the model files were cached
            neon.storage_client().download_file(neon.artifact_bucket(), f"models/{name}/v{version}/conformal.json", str(path))
        except Exception:
            return None
    c = json.loads(path.read_text(encoding="utf-8"))
    return c if c.get("version") == version else None


def _eta_history(folder: pathlib.Path) -> dict[str, pd.DataFrame]:
    h = pd.read_parquet(folder / "od_history.parquet")
    pair = h[["pickup_zone_id", "dropoff_zone_id", "od_trips", "od_mean_duration", "od_speed_kmh"]].drop_duplicates(
        ["pickup_zone_id", "dropoff_zone_id"])
    hourly = h[["pickup_zone_id", "dropoff_zone_id", "hour", "od_hour_mean_duration"]].dropna(subset=["hour"])
    return {"pair": pair, "hourly": hourly.astype({"hour": "int8"})}


def load(name: str) -> LoadedModel:
    champ = registry.champion(name)
    if champ is None:
        raise LookupError(f"no champion registered for {name}")
    folder = _download(name, champ["version"])
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    model = LoadedModel(name, champ["version"], champ["algorithm"], meta, _booster(folder, champ["algorithm"]))
    if name.startswith("demand"):
        model.extras = _demand_target_encoding(meta, folder)
        model.extras["conformal"] = _conformal(name, champ["version"], folder)
    elif name == "eta":
        model.extras = _eta_history(folder)
    return model


def load_all() -> dict[str, LoadedModel]:
    m = cfg()["models"]
    names = [*m["demand"].values(), m["eta"]]
    return {n: load(n) for n in names}
