"""Rolling-origin backtest of the demand model.

One split can be lucky. Here the model is re-trained at each weekly cutoff in
configs/ml.yaml (`backtest.cutoffs`) on everything before it, then predicts the next 7 days;
the same is done for the baselines. Target encodings are re-computed per fold from that
fold's training rows only. Tree count is fixed to the champion's best iteration, so there
is no early stopping on future data.

    python -m ml.backtest                 every demand horizon
    python -m ml.backtest --horizons 1
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from ml import metrics, registry, trainers
from ml.features import BOROUGHS, add_target_encoding, build_demand_features, cfg, demand_feature_columns
from ml.train_demand import REPORT_DIR, load_inputs


def run(grid: pd.DataFrame, zones: pd.DataFrame, h: int) -> dict:
    name, b, s = f"demand_h{h}", cfg()["backtest"], cfg()["splits"]
    # XGBoost with the tree count the trained model settled on (early stopping on val).
    champ = registry.champion(name)
    params = dict(cfg()["demand"]["xgboost"])
    params.pop("early_stopping_rounds")
    if champ and champ["algorithm"] == "xgboost":
        params["n_estimators"] = int(champ["params"]["best_iteration"]) + 1
    else:
        params["n_estimators"] = 500

    base = build_demand_features(grid, zones, h)
    ts = pd.to_datetime(base["slot_start_local"])
    base = base[(ts >= s["train_from"]) & (ts < pd.Timestamp(s["data_until"]))].reset_index(drop=True)
    ts = pd.to_datetime(base["slot_start_local"])
    features = demand_feature_columns(h)
    categories = {"zone_id": sorted(int(z) for z in zones["zone_id"] if 1 <= z <= 263),
                  "borough_code": list(range(-1, len(BOROUGHS)))}

    folds = []
    for cutoff in map(pd.Timestamp, b["cutoffs"]):
        end = min(cutoff + pd.Timedelta(days=b["fold_days"]), pd.Timestamp(s["data_until"]))
        is_train = (ts < cutoff).to_numpy()
        in_test = ((ts >= cutoff) & (ts < end)).to_numpy()
        df = add_target_encoding(base.copy(), is_train)
        df = trainers.as_categorical(df, categories)
        tr, te = df[is_train], df[in_test]
        import xgboost as xgb

        model = xgb.XGBRegressor(enable_categorical=True, n_jobs=-1, **params)
        model.fit(tr[features], tr["requests"])
        y = te["requests"].to_numpy()
        fold = {
            "cutoff": str(cutoff.date()), "test_days": f"{cutoff.date()} .. {end.date()}",
            "train_rows": int(len(tr)), "test_rows": int(len(te)),
            "model": metrics.regression(y, model.predict(te[features])),
            "same_slot_last_week": metrics.regression(y, te["lag_672"]),
            "zone_dow_slot_mean": metrics.regression(y, te["zone_dow_slot_mean_train"]),
        }
        fold["gain_vs_best_baseline"] = metrics.gain(
            fold["model"]["mae"], min(fold["same_slot_last_week"]["mae"], fold["zone_dow_slot_mean"]["mae"]))
        folds.append(fold)
        print(f"  {name} fold {fold['test_days']}: model MAE {fold['model']['mae']:.3f} | "
              f"last week {fold['same_slot_last_week']['mae']:.3f} | zone avg {fold['zone_dow_slot_mean']['mae']:.3f} "
              f"| gain {fold['gain_vs_best_baseline']:+.1%}")

    maes = np.array([f["model"]["mae"] for f in folds])
    gains = np.array([f["gain_vs_best_baseline"] for f in folds])
    summary = {"model_name": name, "trees": params["n_estimators"], "folds": folds,
               "mae_mean": float(maes.mean()), "mae_std": float(maes.std()),
               "gain_mean": float(gains.mean()), "gain_min": float(gains.min()),
               "folds_beating_baseline": int((gains > 0).sum()), "n_folds": len(folds)}

    with trainers.mlflow_run(cfg()["mlflow"]["experiments"]["demand"], f"backtest_{name}"):
        import mlflow

        mlflow.log_params({"kind": "rolling_origin_backtest", "horizon_slots": h, "trees": params["n_estimators"],
                           "cutoffs": ",".join(b["cutoffs"]), "fold_days": b["fold_days"]})
        for i, f in enumerate(folds):
            mlflow.log_metric("fold_mae", f["model"]["mae"], step=i)
            mlflow.log_metric("fold_gain_vs_baseline", f["gain_vs_best_baseline"], step=i)
        mlflow.log_metrics({k: summary[k] for k in ("mae_mean", "mae_std", "gain_mean", "gain_min")})
        mlflow.log_dict(summary, "backtest.json")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / f"backtest_{name}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"  {name}: MAE {summary['mae_mean']:.3f} ± {summary['mae_std']:.3f}, beats baseline in "
          f"{summary['folds_beating_baseline']}/{summary['n_folds']} folds (mean gain {summary['gain_mean']:+.1%})")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(prog="python -m ml.backtest")
    p.add_argument("--horizons", nargs="*", type=int)
    args = p.parse_args()
    grid, zones = load_inputs()
    for h in args.horizons or cfg()["demand"]["horizons"]:
        run(grid, zones, h)


if __name__ == "__main__":
    main()
