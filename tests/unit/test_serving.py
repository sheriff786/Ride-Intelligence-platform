"""Week 4 serving: training/serving feature parity, slot clock, forecast cache, repositioning."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("holidays")

from ml import features as F  # noqa: E402
from serving import online_features as OF  # noqa: E402
from serving import ranking  # noqa: E402
from serving.forecaster import Forecaster  # noqa: E402
from serving.model_store import LoadedModel  # noqa: E402

ZONES = pd.DataFrame({"zone_id": [161, 236, 132], "borough": ["Manhattan", "Manhattan", "Queens"],
                      "zone_name": ["Midtown Center", "Upper East Side North", "JFK Airport"],
                      "is_airport": [False, False, True], "service_zone": ["Yellow Zone", "Yellow Zone", "Airports"],
                      "centroid_lat": [40.758, 40.776, 40.646], "centroid_lon": [-73.978, -73.956, -73.786]})
START = pd.Timestamp("2025-03-09 05:00")       # UTC; 9 days of history
SLOTS = 96 * 9


class FakeRedis:
    """The few Redis calls the serving path makes, backed by dicts."""

    def __init__(self):
        self.h = {}

    def hset(self, key, field, value):
        self.h.setdefault(key, {})[str(field)] = str(value)

    def hget(self, key, field):
        return self.h.get(key, {}).get(field)

    def pipeline(self, transaction=False):
        return FakePipe(self)


class FakePipe:
    def __init__(self, r):
        self.r, self.ops = r, []

    def hmget(self, key, fields):
        self.ops.append([self.r.h.get(key, {}).get(f) for f in fields])

    def execute(self):
        return self.ops


@pytest.fixture
def grid():
    rng = np.random.default_rng(0)
    utc = pd.date_range(START, periods=SLOTS, freq="15min")
    rows = []
    for z in (161, 236, 132):
        rows.append(pd.DataFrame({"zone_id": z, "slot_start_utc": utc,
                                  "slot_start_local": OF.to_local((utc - pd.Timestamp(0)) // pd.Timedelta("1s")).to_numpy(),
                                  "requests": rng.poisson(20, SLOTS).astype(float)}))
    return pd.concat(rows, ignore_index=True)


@pytest.fixture
def redis_with(grid):
    r = FakeRedis()
    for z, t, c in zip(grid["zone_id"], grid["slot_start_utc"], grid["requests"]):
        r.hset(f"demand:{z}", int(t.timestamp()), int(c))
    return r


def model_stub(h):
    te_fine = pd.DataFrame({"zone_id": [161], "dow": [0], "slot_of_day": [0], "zone_dow_slot_mean_train": [1.0]})
    te_coarse = pd.DataFrame({"zone_id": [161, 236, 132], "zone_mean_train": [1.0, 2.0, 3.0]})
    meta = {"horizon_slots": h, "features": F.demand_feature_columns(h), "categories": {}}
    return LoadedModel(f"demand_h{h}", 1, "stub", meta, booster=None,
                       extras={"fine": te_fine, "coarse": te_coarse.astype({"zone_mean_train": "float32"})})


@pytest.mark.parametrize("h", [1, 4])
def test_online_features_equal_training_features(monkeypatch, grid, redis_with, h):
    monkeypatch.setattr(OF, "zones", lambda: ZONES)
    last = int(grid["slot_start_utc"].iloc[SLOTS - 1 - 30].timestamp())      # a slot well inside the data
    target = last + h * OF.SLOT_SEC

    online = OF.demand_rows(model_stub(h), redis_with, last, [161, 236, 132]).set_index("zone_id")
    batch = F.build_demand_features(grid, ZONES, h)
    batch = batch[batch["slot_start_utc"] == pd.to_datetime(target, unit="s")].set_index("zone_id")

    cols = [c for c in F.demand_feature_columns(h) if not c.endswith("_train") and c != "zone_id"]
    pd.testing.assert_frame_equal(online.loc[batch.index, cols], batch[cols], check_dtype=False)


def test_last_complete_slot():
    t = int(pd.Timestamp("2025-03-17 12:52:10", tz="UTC").timestamp() * 1000)
    assert OF.last_complete_slot(t) == int(pd.Timestamp("2025-03-17 12:30", tz="UTC").timestamp())


def test_forecaster_predicts_all_zones_once_per_slot(monkeypatch, redis_with, grid):
    monkeypatch.setattr(OF, "zones", lambda: ZONES)
    calls = []
    model = model_stub(1)
    model.predict = lambda rows: calls.append(len(rows)) or rows["lag_1"].to_numpy()
    fc, last = Forecaster(), int(grid["slot_start_utc"].iloc[500].timestamp())
    first = fc.for_slot(model, redis_with, last)
    assert fc.for_slot(model, redis_with, last) is first and calls == [3]      # cached: one batch call
    assert Forecaster.zone(first, 161)["forecast_requests"] == Forecaster.zone(first, 161)["last_slot_requests"]
    fc.for_slot(model, redis_with, last + OF.SLOT_SEC)
    assert calls == [3, 3]                                                     # next slot: recomputed


def test_repositioning_prefers_close_shortage():
    dist = ranking.distance_matrix(ranking.zones_key(ZONES))
    forecast = pd.DataFrame({"zone_id": [161, 236, 132], "forecast": [5.0, 30.0, 40.0]})
    balance = ranking.zone_balance(forecast, {161: 20, 236: 2, 132: 0})
    assert balance.set_index("zone_id")["shortfall"].to_dict() == {161: 0.0, 236: 28.0, 132: 40.0}
    recs = ranking.recommend(161, balance, dist)
    # JFK is short by more, but ~20 km away; Upper East Side is 2.5 km away and wins
    assert [r["zone_id"] for r in recs] == [236, 132]
    assert recs[0]["travel_minutes"] < recs[1]["travel_minutes"]


def test_no_recommendation_without_shortage():
    dist = ranking.distance_matrix(ranking.zones_key(ZONES))
    balance = ranking.zone_balance(pd.DataFrame({"zone_id": [161, 236, 132], "forecast": [1.0, 1.0, 1.0]}),
                                   {161: 5, 236: 5, 132: 5})
    assert ranking.recommend(161, balance, dist) == []
    spots = ranking.hotspots(balance, 2)
    assert spots["total_shortfall"] == 0 and spots["total_idle_surplus"] == 12.0


# ------------------------------------------------------------------ Week 6: forecaster under load
def _slow_model(calls, delay=0.3):
    import time as _t

    model = model_stub(1)

    def predict(rows):
        calls.append(len(rows))
        _t.sleep(delay)                                # a slow recompute
        return rows["lag_1"].to_numpy()

    model.predict = predict
    return model


def test_forecaster_single_flight(monkeypatch, redis_with, grid):
    """Many requests for a new slot at once: one computation, everyone gets its result."""
    import threading

    monkeypatch.setattr(OF, "zones", lambda: ZONES)
    calls = []
    model, fc = _slow_model(calls), Forecaster(serve_stale=False)
    last = int(grid["slot_start_utc"].iloc[500].timestamp())
    out = []
    threads = [threading.Thread(target=lambda: out.append(fc.for_slot(model, redis_with, last))) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert calls == [3] and len(out) == 8 and all(o is out[0] for o in out)


def test_forecaster_serves_previous_slot_while_recomputing(monkeypatch, redis_with, grid):
    import threading
    import time as _t

    monkeypatch.setattr(OF, "zones", lambda: ZONES)
    calls = []
    model, fc = _slow_model(calls), Forecaster(serve_stale=True)
    last = int(grid["slot_start_utc"].iloc[500].timestamp())
    old = fc.for_slot(model, redis_with, last)

    nxt = last + OF.SLOT_SEC
    worker = threading.Thread(target=lambda: fc.for_slot(model, redis_with, nxt, allow_stale=False))
    worker.start()
    _t.sleep(0.05)                                     # the recompute of the next slot is under way
    t0 = _t.perf_counter()
    got = fc.for_slot(model, redis_with, nxt)
    assert got is old and _t.perf_counter() - t0 < 0.1  # answered at once from the previous slot
    worker.join()
    new = fc.for_slot(model, redis_with, nxt)
    assert new.based_on_slot == nxt and calls == [3, 3]


def test_refresher_precomputes_new_slots(monkeypatch, redis_with, grid):
    import time as _t

    from serving.forecaster import Refresher

    monkeypatch.setattr(OF, "zones", lambda: ZONES)
    calls = []
    model, fc = _slow_model(calls, delay=0), Forecaster()
    slot = {"v": int(grid["slot_start_utc"].iloc[500].timestamp())}
    ref = Refresher(fc, lambda: [model], redis_with, lambda: slot["v"], interval=0.02)
    ref.start()
    _t.sleep(0.15)
    slot["v"] += OF.SLOT_SEC
    _t.sleep(0.15)
    ref.stop()
    ref.join(timeout=2)
    assert calls == [3, 3]                             # each slot computed once, before any request
    assert fc.for_slot(model, redis_with, slot["v"]).based_on_slot == slot["v"] and calls == [3, 3]


def test_array_score_matches_recommend():
    """ml/policy_eval.py uses ranking.score; it must rank exactly like the API's recommend()."""
    from serving.model_store import cfg

    dist = ranking.distance_matrix(ranking.zones_key(ZONES))
    forecast = pd.DataFrame({"zone_id": [161, 236, 132], "forecast": [5.0, 30.0, 40.0]})
    free = {161: 20, 236: 2, 132: 0}
    recs = ranking.recommend(161, ranking.zone_balance(forecast, free), dist)
    r = cfg()["ranking"]
    near = dist.loc[161].nsmallest(r["candidate_zones"])
    s = ranking.score(forecast.set_index("zone_id").loc[near.index, "forecast"].to_numpy(),
                      np.array([free[z] for z in near.index]), near.to_numpy() / r["travel_speed_kmh"] * 60,
                      r["travel_penalty_minutes"])
    by_zone = dict(zip(near.index, s))
    assert [x["zone_id"] for x in recs] == [z for z in sorted(by_zone, key=lambda z: -by_zone[z]) if by_zone[z] > 0]
    assert all(abs(by_zone[x["zone_id"]] - x["score"]) < 1e-3 for x in recs)
