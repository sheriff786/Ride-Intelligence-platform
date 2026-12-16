"""ETA actual-vs-predicted sample for the dashboard's ETA Analytics page (Week 5).

    python -m monitoring.eta_eval            (make eta-eval)  -> reports/ml/eta_test_sample.parquet

Takes held-out TEST trips (from splits.test_from, never seen in training) out of
gold/features/eta_trips, predicts each through the serving code path (serving.eta.predict,
the same one POST /eta uses, with the champion model), and keeps request, actual and
predicted duration. ~5,000 rows, a few hundred KB, stored locally (not in R2 or Neon).
"""
from __future__ import annotations

import pathlib

import pandas as pd

from ml import io as lake_io
from ml.features import cfg as ml_cfg
from serving import eta as eta_service
from serving import model_store

OUT = pathlib.Path(__file__).resolve().parents[1] / "reports" / "ml" / "eta_test_sample.parquet"
N = 5000
SEED = 7


def main() -> None:
    test_from = pd.Timestamp(ml_cfg()["splits"]["test_from"])
    trips = lake_io.read_parquet("gold/features/eta_trips")
    test = trips[trips["request_local"] >= test_from].sample(n=N, random_state=SEED).reset_index(drop=True)

    model = model_store.load(model_store.cfg()["models"]["eta"])
    when = (test["request_local"].dt.tz_localize("America/New_York", ambiguous="NaT", nonexistent="shift_forward")
            .dt.tz_convert("UTC"))
    test, when = test[when.notna()].reset_index(drop=True), when[when.notna()].reset_index(drop=True)
    preds = eta_service.predict(model, [
        {"pickup_zone_id": int(p), "dropoff_zone_id": int(d), "shared_request": bool(s), "request_time": w.to_pydatetime()}
        for p, d, s, w in zip(test["pickup_zone_id"], test["dropoff_zone_id"], test["shared_request"], when)])

    out = pd.DataFrame({
        "request_local": test["request_local"],
        "pickup_zone_id": test["pickup_zone_id"].astype(int),
        "dropoff_zone_id": test["dropoff_zone_id"].astype(int),
        "shared_request": test["shared_request"].astype(bool),
        "trip_miles": test["trip_miles"].astype(float),
        "actual_sec": test["trip_duration_sec"].astype(int),
        "predicted_sec": [p["eta_seconds"] for p in preds],
        "historical_mean_sec": [p["historical_mean_seconds"] for p in preds],
    })
    out["model_version"] = model.version
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT, index=False)
    mae = (out["actual_sec"] - out["predicted_sec"]).abs().mean()
    print(f"{len(out):,} test trips -> {OUT.relative_to(OUT.parents[2])} | MAE {mae:.1f} s "
          f"(report: {model.info()['test_mae']:.1f} s)")


if __name__ == "__main__":
    main()
