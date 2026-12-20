"""TreeSHAP attributions of a forecast add up exactly to the prediction (serving/explain.py)."""
import math

import numpy as np
import pandas as pd
import pytest

lgb = pytest.importorskip("lightgbm")

from serving import explain  # noqa: E402
from serving.model_store import LoadedModel  # noqa: E402


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    n = 3000
    X = pd.DataFrame({"lag_1": rng.poisson(20, n).astype(float), "lag_672": rng.poisson(20, n).astype(float),
                      "hour": rng.integers(0, 24, n), "rain": rng.random(n)})
    mu = np.exp(0.5 + 0.04 * X["lag_1"] + 0.02 * X["lag_672"] + 0.3 * (X["hour"].between(7, 9)))
    return X, rng.poisson(mu).astype(float)


def model_for(X, y, objective):
    booster = lgb.train({"objective": objective, "verbose": -1, "num_leaves": 15},
                        lgb.Dataset(X, y), num_boost_round=60)
    meta = {"features": list(X.columns), "categories": {}, "params": {"objective": objective}}
    return LoadedModel("demand_test", 1, "lightgbm", meta, booster)


@pytest.mark.parametrize("objective", ["poisson", "regression"])
def test_attributions_reproduce_the_prediction(data, objective):
    X, y = data
    model = model_for(X, y, objective)
    out = explain.explain_row(model, X.iloc[[5]])
    assert out["additivity_error"] < 1e-6
    if objective == "poisson":                         # base x product of factors = forecast
        prod = out["base_value"] * math.prod(g["factor"] for g in out["by_group"])
        assert prod == pytest.approx(out["prediction"], rel=1e-2)
    else:                                              # base + sum of deltas = forecast
        assert out["base_value"] + sum(g["delta"] for g in out["by_group"]) == pytest.approx(out["prediction"], abs=1e-2)


def test_recent_demand_drives_the_forecast(data):
    X, y = data
    out = explain.explain_row(model_for(X, y, "poisson"), X.iloc[[0]], top=2)
    assert out["top_features"][0]["feature"] in ("lag_1", "lag_672", "hour")
    assert {g["group"] for g in out["by_group"]} >= {"recent demand", "same time yesterday / last week"}


def test_feature_groups():
    assert explain.group_of("roll_mean_16") == "recent demand"
    assert explain.group_of("lag_672") == "same time yesterday / last week"
    assert explain.group_of("snowfall") == "weather"
    assert explain.group_of("zone_dow_slot_mean_train") == "zone history (training means)"
