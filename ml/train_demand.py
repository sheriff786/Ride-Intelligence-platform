"""Train the demand forecast: ride requests per zone per 15-min slot, H slots ahead.

For each horizon in configs/ml.yaml (`demand.horizons`):
  1. build features from gold/zone_demand + weather + zones (ml/features.py);
  2. split by time: train Jan 8-Feb 28, val Mar 1-15, test Mar 16-31 (New York dates);
  3. score three simple baselines (last value, same slot last week, zone x weekday x slot mean);
  4. fit XGBoost and LightGBM (Poisson), early-stopped on val; keep the better one on val;
  5. score it once on test, with slices by hour and airport/non-airport;
  6. log everything to MLflow, write the feature table to the lake, and register the model
     in Neon (champion only if it passes the promotion rule).

    python -m ml.train_demand                 every horizon
    python -m ml.train_demand --horizons 1
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from common import lake
from ml import io, metrics, registry, trainers
from ml.features import (BOROUGHS, add_target_encoding, assign_split, build_demand_features, cfg,
                         demand_feature_columns)

FEATURE_PREFIX = "gold/features/demand_h{h}"
REPORT_DIR = trainers.ROOT / "reports" / "ml"


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    grid = io.read_parquet(lake.GOLD_ZONE_DEMAND, columns=["zone_id", "slot_start_utc", "slot_start_local", "requests"])
    zones = io.read_parquet(lake.SILVER_ZONES)
    return grid, zones


def train_horizon(grid: pd.DataFrame, zones: pd.DataFrame, h: int) -> dict:
    d, s = cfg()["demand"], cfg()["splits"]
    name = f"demand_h{h}"
    df = assign_split(build_demand_features(grid, zones, h))
    df = add_target_encoding(df, df["split"].eq("train").to_numpy())
    features = demand_feature_columns(h)

    key = f"{FEATURE_PREFIX.format(h=h)}/features.parquet"
    size = io.write_parquet(df[["slot_start_utc", "slot_start_local", "split", "requests", *features]], key,
                            what=f"features {name}")
    print(f"{name}: {len(df):,} rows x {len(features)} features -> {key} ({size / 1e6:.1f} MB)")

    categories = {"zone_id": sorted(int(z) for z in zones["zone_id"] if 1 <= z <= 263),
                  "borough_code": list(range(-1, len(BOROUGHS)))}
    df = trainers.as_categorical(df, categories)
    parts = {k: df[df["split"] == k] for k in ("train", "val", "test")}
    X = {k: v[features] for k, v in parts.items()}
    y = {k: v["requests"].to_numpy() for k, v in parts.items()}

    baselines = {
        f"last_value_lag_{h}": f"lag_{h}",
        "same_slot_last_week": "lag_672",
        "zone_dow_slot_mean": "zone_dow_slot_mean_train",
    }
    base_scores = {split: {b: metrics.regression(y[split], parts[split][col]) for b, col in baselines.items()}
                   for split in ("val", "test")}
    best_base = min(baselines, key=lambda b: base_scores["val"][b]["mae"])

    window = {"train": [s["train_from"], s["val_from"]], "val": [s["val_from"], s["test_from"]],
              "test": [s["test_from"], s["data_until"]]}
    candidates = {}
    for algo in ("xgboost", "lightgbm"):
        model, info = trainers.FITTERS[algo](d[algo], X["train"], y["train"], X["val"], y["val"])
        candidates[algo] = (model, info, metrics.regression(y["val"], model.predict(X["val"])))
        print(f"  {algo:8} val MAE {candidates[algo][2]['mae']:.4f}  ({info['best_iteration']} trees, {info['fit_sec']}s)")
    algo = min(candidates, key=lambda a: candidates[a][2]["mae"])
    model, info, val_scores = candidates[algo]

    pred_test = model.predict(X["test"])
    test_scores = metrics.regression(y["test"], pred_test)
    sliced = pd.DataFrame({"y": y["test"], "p": pred_test, "hour": parts["test"]["hour"].to_numpy(),
                           "airport": parts["test"]["is_airport"].to_numpy()})
    result = {
        "model_name": name, "horizon_slots": h, "horizon_minutes": 15 * h, "algorithm": algo,
        "val": val_scores, "test": test_scores,
        "candidates_val_mae": {a: c[2]["mae"] for a, c in candidates.items()},
        "baselines": base_scores, "best_baseline": best_base,
        "gain_vs_baseline_test": metrics.gain(test_scores["mae"], base_scores["test"][best_base]["mae"]),
        "test_wape_by_hour": metrics.wape_by(sliced, "hour"),
        "test_wape_by_airport": metrics.wape_by(sliced, "airport"),
        "importance": trainers.importance(model, algo, features),
        "rows": {k: int(len(v)) for k, v in parts.items()},
        "train_window": window,
    }
    params = {**d[algo], **info}
    meta = {"model_name": name, "algorithm": algo, "target": d["target"], "horizon_slots": h,
            "features": features, "categories": categories, "params": params,
            "metrics": {"val": val_scores, "test": test_scores}, "train_window": window,
            "feature_table": key}
    files = trainers.save(model, algo, name, meta)

    with trainers.mlflow_run(cfg()["mlflow"]["experiments"]["demand"], name) as run:
        import mlflow

        mlflow.log_params({"horizon_slots": h, "algorithm": algo, **{k: v for k, v in params.items()}})
        mlflow.log_metrics({f"val_{k}": v for k, v in val_scores.items() if k != "rows"})
        mlflow.log_metrics({f"test_{k}": v for k, v in test_scores.items() if k != "rows"})
        mlflow.log_metrics({f"test_baseline_{b}_mae": v["mae"] for b, v in base_scores["test"].items()})
        mlflow.log_metric("test_gain_vs_baseline", result["gain_vs_baseline_test"])
        mlflow.log_dict(result, "result.json")
        mlflow.log_dict(meta, "meta.json")
        reg = registry.register(
            model_name=name, algorithm=algo, files=files, params=params,
            metrics={"val": val_scores, "test": test_scores, "baseline_test": base_scores["test"][best_base],
                     "best_baseline": best_base, "gain_vs_baseline": result["gain_vs_baseline_test"]},
            features={"columns": features, "categories": categories}, train_window=window,
            mlflow_run_id=run.info.run_id, test_mae=test_scores["mae"],
            baseline_mae=base_scores["test"][best_base]["mae"])
        trainers.log_model(model, algo, name, reg["promoted"])
        mlflow.set_tags({"registry_version": reg["version"], "decision": reg["decision"]})
    result["registry"] = reg

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / f"{name}.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    print(f"  {name}: {algo} test MAE {test_scores['mae']:.4f} vs baseline {best_base} "
          f"{base_scores['test'][best_base]['mae']:.4f} ({result['gain_vs_baseline_test']:+.1%})")
    return result


def main() -> None:
    p = argparse.ArgumentParser(prog="python -m ml.train_demand")
    p.add_argument("--horizons", nargs="*", type=int)
    args = p.parse_args()
    grid, zones = load_inputs()
    print(f"gold/zone_demand: {len(grid):,} rows, {grid['zone_id'].nunique()} zones")
    for h in args.horizons or cfg()["demand"]["horizons"]:
        train_horizon(grid, zones, h)


if __name__ == "__main__":
    main()
