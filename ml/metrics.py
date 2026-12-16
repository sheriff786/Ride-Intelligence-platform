"""Error metrics used for every model, baseline and backtest fold."""
from __future__ import annotations

import numpy as np
import pandas as pd


def regression(y, p) -> dict[str, float]:
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    ok = ~np.isnan(p)
    y, p = y[ok], p[ok]
    err = p - y
    return {
        "mae": float(np.abs(err).mean()),                     # main metric: same unit as the target
        "rmse": float(np.sqrt((err ** 2).mean())),
        "wape": float(np.abs(err).sum() / max(np.abs(y).sum(), 1e-9)),   # MAE relative to volume
        "bias": float(err.mean()),                            # + over-forecast, - under-forecast
        "p90_abs_err": float(np.quantile(np.abs(err), 0.9)),
        "rows": int(ok.sum()),
    }


def wape_by(frame: pd.DataFrame, by: str, y: str = "y", p: str = "p") -> dict:
    g = frame.assign(ae=(frame[p] - frame[y]).abs()).groupby(by)
    return {str(k): round(float(v), 4) for k, v in (g["ae"].sum() / g[y].sum().clip(lower=1e-9)).items()}


def gain(model_mae: float, baseline_mae: float) -> float:
    """Fraction of the baseline's error removed: 0.15 = 15% lower MAE."""
    return 1 - model_mae / baseline_mae
