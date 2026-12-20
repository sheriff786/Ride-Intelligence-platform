"""Split conformal prediction intervals for demand (ml/uncertainty.py)."""
import numpy as np
import pandas as pd

from ml import uncertainty as U


def poisson_data(n, seed):
    rng = np.random.default_rng(seed)
    mu = rng.choice([1.0, 3.0, 10.0, 40.0, 120.0], size=n)     # quiet zones to airports
    return rng.poisson(mu).astype(float), mu


def test_conformal_quantile_finite_sample_rank():
    scores = np.arange(1, 101, dtype=float)                       # n = 100
    assert U.conformal_quantile(scores, 0.8) == 81.0               # ceil(101 * 0.8) = 81st smallest
    assert U.conformal_quantile(scores, 0.999) == 100.0            # capped at the largest score


def test_both_methods_hold_coverage_on_new_data():
    y_cal, mu_cal = poisson_data(20000, 0)
    y_new, mu_new = poisson_data(20000, 1)
    for method in U.METHODS:
        qs = U.calibrate(y_cal, mu_cal, method)
        for level, q in qs.items():
            lo, hi = U.interval(mu_new, q, method)
            cov = ((y_new >= lo) & (y_new <= hi)).mean()
            assert cov >= float(level) - 0.01, (method, level, cov)


def test_normalized_is_narrower_in_quiet_zones_and_fair_across_volume():
    y_cal, mu_cal = poisson_data(20000, 2)
    y_new, mu_new = poisson_data(20000, 3)
    groups = {"volume": pd.cut(mu_new, U.VOLUME_BINS, labels=U.VOLUME_LABELS, right=False).astype(str)}
    res = {m: U.evaluate(y_new, mu_new, U.calibrate(y_cal, mu_cal, m)["0.80"], m, groups) for m in U.METHODS}
    quiet = "<5"
    # one width for everyone over-covers quiet zones and under-covers busy ones
    assert res["absolute"]["by_volume"][quiet]["mean_width"] > res["normalized"]["by_volume"][quiet]["mean_width"]
    assert res["normalized"]["worst_volume_coverage"] > res["absolute"]["worst_volume_coverage"]


def test_intervals_never_go_below_zero():
    lo, hi = U.interval(np.array([0.0, 0.5, 2.0]), 3.0, "normalized")
    assert (lo >= 0).all() and (hi > lo).all()


def test_mondrian_holds_coverage_in_every_volume_band():
    """Heteroscedastic beyond sqrt(mean): normalized under-covers busy zones, Mondrian does not."""
    rng = np.random.default_rng(4)
    mu = rng.choice([1.0, 3.0, 10.0, 40.0, 120.0], size=40000)
    y = rng.negative_binomial(5, 5 / (5 + mu)).astype(float)    # overdispersed counts, like airports
    cal, new = slice(0, 20000), slice(20000, None)
    groups = {"volume": U.volume_band(mu[new])}
    res = {m: U.evaluate(y[new], mu[new], U.calibrate(y[cal], mu[cal], m)["0.80"], m, groups) for m in U.METHODS}
    assert res["mondrian"]["worst_volume_coverage"] >= 0.78
    assert res["mondrian"]["worst_volume_coverage"] > res["normalized"]["worst_volume_coverage"]
