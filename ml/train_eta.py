"""Train the ETA model: trip duration (pickup -> drop-off, seconds), predicted at request time.

  1. zone-pair travel-time history from gold/od_aggregates over the stats window (January);
  2. request-time features for the sampled trips (ml/eta_dataset.py): February = train,
     Mar 1-15 = val, Mar 16-31 = test; history never overlaps the training trips;
  3. baselines: zone-pair mean, zone-pair x hour mean, centroid distance at the city's median speed;
  4. XGBoost with an absolute-error objective, early-stopped on val;
  5. MLflow + Neon registry exactly like the demand model.

    python -m ml.train_eta
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from common import lake
from ml import io, metrics, registry, trainers
from ml.eta_dataset import OUT_PREFIX as ETA_TRIPS
from ml.features import BOROUGHS, build_eta_features, cfg, eta_feature_columns, od_history

NAME = "eta"
REPORT_DIR = trainers.ROOT / "reports" / "ml"


def main() -> None:
    e, s = cfg()["eta"], cfg()["splits"]
    stats_from, stats_to = map(pd.Timestamp, e["stats_window"])

    cols = ["pickup_zone_id", "dropoff_zone_id", "slot_start_local", "hour_local",
            "trips", "sum_duration_sec", "avg_trip_miles"]
    months = pd.period_range(stats_from, stats_to - pd.Timedelta(seconds=1), freq="M")
    od = pd.concat([io.read_parquet(f"{lake.GOLD_OD}/year={m.year}/month={m.month}", columns=cols) for m in months])
    od = od[(od["slot_start_local"] >= stats_from) & (od["slot_start_local"] < stats_to)]
    pair, hourly = od_history(od, e["od_smoothing"])
    print(f"zone-pair history ({e['stats_window'][0]} .. {e['stats_window'][1]}): "
          f"{len(od):,} OD slots -> {len(pair):,} pairs, {len(hourly):,} pair-hours")
    del od

    trips = io.read_parquet(ETA_TRIPS)
    df = build_eta_features(trips, io.read_parquet(lake.SILVER_ZONES), pair, hourly)
    ts = pd.to_datetime(df["request_local"])
    df["split"] = np.select([ts < e["train_window"][1], ts < s["test_from"]], ["train", "val"], default="test")
    df = df[ts >= e["train_window"][0]]

    features = eta_feature_columns()
    zone_ids = list(range(1, 264))
    categories = {"pickup_zone_id": zone_ids, "dropoff_zone_id": zone_ids,
                  "pu_borough_code": list(range(-1, len(BOROUGHS))), "do_borough_code": list(range(-1, len(BOROUGHS)))}
    df = trainers.as_categorical(df, categories)
    parts = {k: df[df["split"] == k] for k in ("train", "val", "test")}
    X = {k: v[features] for k, v in parts.items()}
    y = {k: v[e["target"]].to_numpy(dtype=float) for k, v in parts.items()}
    print("rows:", {k: len(v) for k, v in parts.items()})

    tr = parts["train"]
    city_speed_kmh = float(np.median(tr["centroid_km"] / (tr[e["target"]] / 3600)))
    fallback = float(np.median(y["train"]))

    def base(split: str) -> dict:
        p = parts[split]
        return {
            "zone_pair_mean": p["od_mean_duration"].fillna(fallback).to_numpy(),
            "zone_pair_hour_mean": p["od_hour_mean_duration"].fillna(p["od_mean_duration"]).fillna(fallback).to_numpy(),
            "distance_at_city_speed": (p["centroid_km"] / city_speed_kmh * 3600).clip(lower=120).fillna(fallback).to_numpy(),
        }

    base_scores = {split: {b: metrics.regression(y[split], pred) for b, pred in base(split).items()}
                   for split in ("val", "test")}
    best_base = min(base_scores["val"], key=lambda b: base_scores["val"][b]["mae"])

    model, info = trainers.fit_xgboost(e["xgboost"], X["train"], y["train"], X["val"], y["val"])
    val_scores = metrics.regression(y["val"], model.predict(X["val"]))
    pred_test = model.predict(X["test"])
    test_scores = metrics.regression(y["test"], pred_test)
    print(f"  xgboost val MAE {val_scores['mae']:.1f}s ({info['best_iteration']} trees, {info['fit_sec']}s)")

    t = parts["test"]
    sliced = pd.DataFrame({"y": y["test"], "p": pred_test, "hour": t["hour"].to_numpy(),
                           "airport": (t["pu_is_airport"].astype(int) | t["do_is_airport"].astype(int)).to_numpy(),
                           "length": pd.cut(y["test"], [0, 600, 1200, 2400, 1e9],
                                            labels=["<10 min", "10-20 min", "20-40 min", "40+ min"]).astype(str)})
    window = {"stats": e["stats_window"], "train": e["train_window"], "val": [s["val_from"], s["test_from"]],
              "test": [s["test_from"], s["data_until"]]}
    params = {**e["xgboost"], **info, "city_speed_kmh": round(city_speed_kmh, 2)}
    result = {
        "model_name": NAME, "algorithm": "xgboost", "unit": "seconds", "val": val_scores, "test": test_scores,
        "baselines": base_scores, "best_baseline": best_base,
        "gain_vs_baseline_test": metrics.gain(test_scores["mae"], base_scores["test"][best_base]["mae"]),
        "test_mape": float(np.mean(np.abs(pred_test - y["test"]) / y["test"])),
        "test_wape_by_hour": metrics.wape_by(sliced, "hour"),
        "test_wape_by_airport": metrics.wape_by(sliced, "airport"),
        "test_wape_by_trip_length": metrics.wape_by(sliced, "length"),
        "importance": trainers.importance(model, "xgboost", features),
        "rows": {k: int(len(v)) for k, v in parts.items()}, "train_window": window,
    }
    meta = {"model_name": NAME, "algorithm": "xgboost", "target": e["target"], "features": features,
            "categories": categories, "params": params, "metrics": {"val": val_scores, "test": test_scores},
            "train_window": window, "od_history": "recompute with ml.features.od_history over the latest stats window"}
    files = trainers.save(model, "xgboost", NAME, meta)

    # Zone-pair history is part of the model at serving time: ship it with the model.
    hist_path = files[0].parent / "od_history.parquet"
    pair.merge(hourly, on=["pickup_zone_id", "dropoff_zone_id"], how="left").to_parquet(hist_path, index=False)
    files.append(hist_path)

    with trainers.mlflow_run(cfg()["mlflow"]["experiments"]["eta"], NAME) as run:
        import mlflow

        mlflow.log_params({k: v for k, v in params.items()})
        mlflow.log_metrics({f"val_{k}": v for k, v in val_scores.items() if k != "rows"})
        mlflow.log_metrics({f"test_{k}": v for k, v in test_scores.items() if k != "rows"})
        mlflow.log_metrics({f"test_baseline_{b}_mae": v["mae"] for b, v in base_scores["test"].items()})
        mlflow.log_metric("test_gain_vs_baseline", result["gain_vs_baseline_test"])
        mlflow.log_dict(result, "result.json")
        mlflow.log_dict(meta, "meta.json")
        reg = registry.register(
            model_name=NAME, algorithm="xgboost", files=files, params=params,
            metrics={"val": val_scores, "test": test_scores, "baseline_test": base_scores["test"][best_base],
                     "best_baseline": best_base, "gain_vs_baseline": result["gain_vs_baseline_test"]},
            features={"columns": features, "categories": categories}, train_window=window,
            mlflow_run_id=run.info.run_id, test_mae=test_scores["mae"],
            baseline_mae=base_scores["test"][best_base]["mae"])
        trainers.log_model(model, "xgboost", NAME, reg["promoted"])
        mlflow.set_tags({"registry_version": reg["version"], "decision": reg["decision"]})
    result["registry"] = reg

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / f"{NAME}.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    print(f"  eta: test MAE {test_scores['mae']:.1f}s vs baseline {best_base} "
          f"{base_scores['test'][best_base]['mae']:.1f}s ({result['gain_vs_baseline_test']:+.1%})")


if __name__ == "__main__":
    main()
