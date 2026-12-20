"""A calibrated "delayed" rule for the fleet console, from the ETA model's held-out errors.

    python -m ml.eta_delay        (make eta-delay)  -> reports/ml/eta_delay_rule.json

A trip is delayed once its elapsed time passes what LEVEL (90%) of comparable trips take:
elapsed > predicted * q, where q is the split-conformal quantile of actual / predicted on
held-out trips. Ratios, not seconds, because trip-time errors grow with the trip. One q per
band of predicted duration (Mondrian), because short trips overrun proportionally more: on
held-out trips the 90% ratio is ~1.56 under 10 minutes and ~1.32 above 20.

Data: reports/ml/eta_test_sample.parquet (`make eta-eval`): 5,000 TEST trips the model never
saw, predicted through the serving path. Calibrated on the first half of the test window,
measured on the second half: the share of trips flagged there should be close to 1 - LEVEL
in every band. The rule shipped is the one fitted on the calibration half.
"""
from __future__ import annotations

import json
import math
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "reports" / "ml" / "eta_test_sample.parquet"
OUT = ROOT / "reports" / "ml" / "eta_delay_rule.json"
LEVEL = 0.9
BAND_EDGES = [0, 600, 1200, 2400]          # predicted seconds: <10, 10-20, 20-40, >40 min
BAND_NAMES = ["<10 min", "10-20 min", "20-40 min", ">40 min"]


def band_of(pred_sec: np.ndarray) -> np.ndarray:
    return np.searchsorted(BAND_EDGES, np.asarray(pred_sec, dtype=float), side="right") - 1


def conformal_q(scores: np.ndarray, level: float) -> float:
    """Finite-sample split-conformal quantile: the ceil((n+1) * level)-th smallest score."""
    s = np.sort(np.asarray(scores, dtype=float))
    k = min(math.ceil((len(s) + 1) * level), len(s))
    return float(s[k - 1])


def fit(pred: np.ndarray, actual: np.ndarray, level: float = LEVEL) -> dict:
    ratio, band = actual / pred, band_of(pred)
    overall = conformal_q(ratio, level)
    qs = [conformal_q(ratio[band == b], level) if (band == b).sum() >= 50 else overall
          for b in range(len(BAND_EDGES))]
    return {"level": level, "band_edges_sec": BAND_EDGES, "band_names": BAND_NAMES, "ratio_q": qs,
            "overall_q": overall}


def late_after(pred_sec: np.ndarray, rule: dict) -> np.ndarray:
    """Seconds after which a leg predicted to take pred_sec is delayed."""
    pred = np.asarray(pred_sec, dtype=float)
    return pred * np.asarray(rule["ratio_q"])[np.clip(band_of(pred), 0, len(rule["ratio_q"]) - 1)]


def evaluate(pred: np.ndarray, actual: np.ndarray, rule: dict) -> dict:
    flagged, band = actual > late_after(pred, rule), band_of(pred)
    return {"n": int(len(pred)), "flagged_share": round(float(flagged.mean()), 4),
            "by_band": {BAND_NAMES[b]: {"n": int((band == b).sum()),
                                        "flagged_share": round(float(flagged[band == b].mean()), 4)}
                        for b in range(len(BAND_EDGES)) if (band == b).any()}}


def main() -> None:
    d = pd.read_parquet(SAMPLE).sort_values("request_local")
    d = d[(d["actual_sec"] > 0) & (d["predicted_sec"] > 0)]
    split = d["request_local"].quantile(0.5)
    cal, test = d[d["request_local"] < split], d[d["request_local"] >= split]
    rule = fit(cal["predicted_sec"].to_numpy(), cal["actual_sec"].to_numpy())
    fixed = {**rule, "ratio_q": [1.15] * len(BAND_EDGES)}          # the first, uncalibrated guess
    out = {**rule,
           "calibration": {"n": len(cal), "from": str(cal["request_local"].min()), "to": str(cal["request_local"].max())},
           "test": {"from": str(test["request_local"].min()), "to": str(test["request_local"].max()),
                    "mondrian": evaluate(test["predicted_sec"].to_numpy(), test["actual_sec"].to_numpy(), rule),
                    "single_q": evaluate(test["predicted_sec"].to_numpy(), test["actual_sec"].to_numpy(),
                                         {**rule, "ratio_q": [rule["overall_q"]] * len(BAND_EDGES)}),
                    "fixed_1.15": evaluate(test["predicted_sec"].to_numpy(), test["actual_sec"].to_numpy(), fixed)}}
    OUT.write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("ratio_q", "overall_q", "test")}, indent=2))
    print(f"-> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
