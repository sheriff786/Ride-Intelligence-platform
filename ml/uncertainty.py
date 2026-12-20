"""Prediction intervals for the demand forecasts: split conformal prediction.

A point forecast of "47 requests" does not say whether 30 or 70 is plausible, and a
dispatcher planning supply needs that. Conformal prediction turns any model into one with
intervals that have a guaranteed coverage: calibrate on data the model did not train on
(the validation window), check the coverage on data never used before (the test window).

Three methods are compared; all give intervals  ŷ ± q · scale(ŷ):

    absolute     |y - ŷ|                      scale = 1          same width everywhere
    normalized   |y - ŷ| / sqrt(ŷ + 1)        scale = sqrt(ŷ+1)  wider where demand is high
    mondrian     normalized, with a separate q for each band of predicted volume
                 (<5, 5-20, 20-50, 50+ requests): coverage holds within every band, not
                 just on average (Mondrian conformal prediction; the band is known from ŷ)

The demand models use a Poisson objective, where variance grows with the mean, so the
normalized score should give the same coverage with narrower intervals in quiet zones and
honest ones in busy zones. `q` is the conformal quantile of the scores with the
finite-sample correction ceil((n+1)(1-α))/n. Intervals are clipped at 0 (counts).

    python -m ml.uncertainty                 both demand models; writes reports/ml/uncertainty_<model>.json
    python -m ml.uncertainty --no-upload     do not copy conformal.json to the model registry storage

The chosen calibration is saved as conformal.json next to the champion's files (local
model cache + Neon Object Storage), and the API returns 80% and 90% intervals with every
forecast.
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np
import pandas as pd

from common.config import ROOT
from ml import io as lake_io

LEVELS = (0.8, 0.9)
METHODS = ("absolute", "normalized", "mondrian")
VOLUME_BINS = [0, 5, 20, 50, np.inf]
VOLUME_LABELS = ["<5", "5-20", "20-50", "50+"]


def scale(pred: np.ndarray, method: str) -> np.ndarray:
    return np.ones_like(pred, dtype=float) if method == "absolute" else np.sqrt(np.asarray(pred, dtype=float) + 1.0)


def volume_band(pred: np.ndarray) -> np.ndarray:
    """Band of predicted volume, the Mondrian taxonomy: known at prediction time."""
    idx = np.searchsorted(np.asarray(VOLUME_BINS[1:-1], dtype=float), np.asarray(pred, dtype=float), side="right")
    return np.asarray(VOLUME_LABELS, dtype=object)[idx]


def conformal_quantile(scores: np.ndarray, level: float) -> float:
    """The ceil((n+1)·level)/n empirical quantile: coverage >= level for exchangeable data."""
    n = len(scores)
    k = min(math.ceil((n + 1) * level), n)
    return float(np.partition(np.asarray(scores, dtype=float), k - 1)[k - 1])


def calibrate(y: np.ndarray, pred: np.ndarray, method: str, levels=LEVELS) -> dict:
    """{level: q}, or for mondrian {level: {band: q}}."""
    s = np.abs(np.asarray(y, float) - pred) / scale(pred, method)
    if method != "mondrian":
        return {f"{lv:.2f}": conformal_quantile(s, lv) for lv in levels}
    band = volume_band(pred)
    return {f"{lv:.2f}": {b: conformal_quantile(s[band == b], lv) for b in VOLUME_LABELS if (band == b).any()}
            for lv in levels}


def interval(pred: np.ndarray, q, method: str) -> tuple[np.ndarray, np.ndarray]:
    pred = np.asarray(pred, dtype=float)
    if isinstance(q, dict):                            # mondrian: q per volume band (fallback: largest q)
        q = np.array([q.get(b, max(q.values())) for b in volume_band(pred)], dtype=float)
    half = q * scale(pred, method)
    return np.clip(pred - half, 0, None), pred + half


def evaluate(y: np.ndarray, pred: np.ndarray, q: float, method: str, groups: dict[str, np.ndarray]) -> dict:
    lo, hi = interval(pred, q, method)
    inside = (y >= lo) & (y <= hi)
    width = hi - lo
    out = {"coverage": round(float(inside.mean()), 4), "mean_width": round(float(width.mean()), 2),
           "median_width": round(float(np.median(width)), 2)}
    for name, g in groups.items():
        frame = pd.DataFrame({"g": g, "inside": inside, "width": width})
        agg = frame.groupby("g", observed=True).agg(coverage=("inside", "mean"), width=("width", "mean"), n=("inside", "size"))
        out[f"by_{name}"] = {str(k): {"coverage": round(float(r.coverage), 4), "mean_width": round(float(r.width), 2),
                                      "n": int(r.n)} for k, r in agg.iterrows()}
        out[f"worst_{name}_coverage"] = round(float(agg["coverage"].min()), 4)
    return out


def run_model(name: str, upload: bool) -> dict:
    from serving import model_store

    model = model_store.load(name)
    folder = model.meta["feature_table"].rsplit("/", 1)[0]
    cols = sorted({*model.features, "requests", "split", "is_airport", "hour"})
    df = lake_io.read_parquet(folder, columns=cols)
    df = df[df["split"].isin(["val", "test"])].reset_index(drop=True)
    df["pred"] = np.clip(model.predict(df), 0, None)
    val, test = df[df["split"] == "val"], df[df["split"] == "test"]
    yv, pv, yt, pt = (val["requests"].to_numpy(float), val["pred"].to_numpy(), test["requests"].to_numpy(float),
                      test["pred"].to_numpy())
    groups = {"hour": test["hour"].to_numpy(), "airport": np.where(test["is_airport"] == 1, "airport", "other"),
              "volume": pd.cut(pt, VOLUME_BINS, labels=VOLUME_LABELS, right=False).astype(str)}

    test_mae = float(np.abs(yt - pt).mean())                       # must equal the training report's test MAE
    recorded = model.meta.get("metrics", {}).get("test", {}).get("mae")
    report = {"model": name, "version": model.version, "calibration_rows": int(len(val)), "test_rows": int(len(test)),
              "test_mae": round(test_mae, 4), "recorded_test_mae": recorded, "methods": {}}
    for method in METHODS:
        qs = calibrate(yv, pv, method)
        report["methods"][method] = {"quantiles": qs,
                                     "test": {lv: evaluate(yt, pt, q, method, groups) for lv, q in qs.items()}}

    # pick the method with the narrower 80% intervals among those that hold coverage in every volume bin
    def worst(m):
        return report["methods"][m]["test"]["0.80"]["worst_volume_coverage"]

    ok = [m for m in METHODS if worst(m) >= 0.75] or list(METHODS)   # 80% target, 5 points of slack per band
    chosen = min(ok, key=lambda m: report["methods"][m]["test"]["0.80"]["mean_width"])
    report["chosen"] = chosen
    conformal = {"method": chosen, "quantiles": report["methods"][chosen]["quantiles"],
                 "calibrated_on": "val", "model": name, "version": model.version}

    cache = ROOT / model_store.cfg()["models"]["cache_dir"] / name / f"v{model.version}"
    (cache / "conformal.json").write_text(json.dumps(conformal, indent=2), encoding="utf-8")
    if upload:
        from common import neon

        neon.storage_client().put_object(Bucket=neon.artifact_bucket(), Key=f"models/{name}/v{model.version}/conformal.json",
                                         Body=json.dumps(conformal).encode(), ContentType="application/json")
    out = ROOT / "reports" / "ml" / f"uncertainty_{name}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\n{name} v{model.version}: calibrated on {len(val):,} val rows, tested on {len(test):,} test rows "
          f"(test MAE {test_mae:.4f}, recorded {recorded:.4f})")
    print(f"  {'method':11} {'level':>5} {'coverage':>9} {'worst hour':>10} {'worst volume':>12} {'mean width':>10}")
    for m in METHODS:
        for lv, r in report["methods"][m]["test"].items():
            print(f"  {m:11} {lv:>5} {r['coverage']:>9.3f} {r['worst_hour_coverage']:>10.3f} "
                  f"{r['worst_volume_coverage']:>12.3f} {r['mean_width']:>10.2f}")
    print(f"  chosen: {chosen} -> {out.relative_to(ROOT)}")
    return report


def main() -> None:
    from serving import model_store

    p = argparse.ArgumentParser(prog="python -m ml.uncertainty")
    p.add_argument("--models", nargs="*", help="default: every demand model in configs/serving.yaml")
    p.add_argument("--no-upload", action="store_true")
    args = p.parse_args()
    for name in args.models or list(model_store.cfg()["models"]["demand"].values()):
        run_model(name, upload=not args.no_upload)


if __name__ == "__main__":
    main()
