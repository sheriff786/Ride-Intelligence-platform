"""Fleet console: synthetic identities, map positions, on-time/delayed, filters, trip records."""
import numpy as np
import pandas as pd
import pytest

from serving import fleet as FL
from serving import online_features as OF
from streaming import redis_store

NOW = 1_742_234_400_000          # 2025-03-17 14:00 New York
RULE = {"band_edges_sec": [0, 600], "ratio_q": [2.0, 1.5]}     # <10 min: 2x, longer: 1.5x


class FakeRedis:
    """Hashes, sets and a pipeline: the calls fleet.py and redis_store's trip code make."""

    def __init__(self):
        self.h, self.s, self.ttl = {}, {}, {}

    def hset(self, key, field=None, value=None, mapping=None):
        d = self.h.setdefault(key, {})
        for k, v in (mapping or {field: value}).items():
            d[str(k)] = str(v)

    def hget(self, key, field):
        return self.h.get(key, {}).get(field)

    def hmget(self, key, *fields):
        fields = fields[0] if len(fields) == 1 and isinstance(fields[0], list) else fields
        return [self.h.get(key, {}).get(f) for f in fields]

    def hgetall(self, key):
        return dict(self.h.get(key, {}))

    def expire(self, key, sec):
        self.ttl[key] = sec

    def sadd(self, key, v):
        self.s.setdefault(key, set()).add(v)

    def srem(self, key, v):
        self.s.get(key, set()).discard(v)

    def scan_iter(self, pattern, count=None):
        prefix = pattern.rstrip("*")
        return [k for k in self.h if k.startswith(prefix)]

    def pipeline(self, transaction=False):
        return FakePipe(self)

    def eval(self, script, numkeys, *args):
        assert script == FL.DRIVER_STATES_LUA        # the only script used: emulate it
        return "\n".join("|".join(v or "" for v in self.hmget(f"driver:{d}", "status", "zone_id", "event_ms", "ride_id"))
                         for d in args)


class FakePipe:
    def __init__(self, r):
        self.r, self.out = r, []

    def __getattr__(self, name):
        def call(*a, **k):
            self.out.append(getattr(self.r, name)(*a, **k))
        return call

    def execute(self):
        out, self.out = self.out, []
        return out


class EtaStub:
    """An ETA 'model' that predicts a fixed trip time."""
    name, version = "eta_stub", 1

    def __init__(self, seconds):
        self.seconds = seconds

    def predict(self, rows):
        return np.full(len(rows), float(self.seconds))


def geometry() -> FL.ZoneGeometry:
    pts = np.zeros((FL.MAX_ZONE + 1, FL.POINTS_PER_ZONE, 2))
    for z in range(FL.MAX_ZONE + 1):                      # zone z sits at lon -74 + z/100, lat 40.7
        pts[z, :, 0], pts[z, :, 1] = -74 + z / 100, 40.7
    return FL.ZoneGeometry(pts, {"type": "FeatureCollection", "features": []})


@pytest.fixture
def fleet(monkeypatch):
    monkeypatch.setattr(OF, "now_ms", lambda r: NOW)
    monkeypatch.setattr(OF, "eta_rows", lambda model, df: df)
    r = FakeRedis()
    minute = 60_000
    drivers = {                                           # id: status, zone, since, ride
        "D1": ("available", 10, NOW - 30 * minute, ""),
        "D2": ("on_trip", 20, NOW - 5 * minute, "r2"),      # 5 of 10 predicted minutes: halfway
        "D3": ("on_trip", 20, NOW - 30 * minute, "r3"),     # 30 > 10 * 1.5: delayed
        "D4": ("en_route", 30, NOW - 2 * minute, "r4"),     # driving to the pickup in zone 40
        "D5": ("on_trip", 50, NOW - 1 * minute, "lost"),    # trip record expired
    }
    for d, (status, zone, since, ride) in drivers.items():
        r.hset(f"driver:{d}", mapping={"status": status, "zone_id": zone, "event_ms": since, "ride_id": ride})
    for ride, pu, do in (("r2", 20, 60), ("r3", 20, 70), ("r4", 40, 80)):
        r.hset(f"trip:{ride}", mapping={"pickup_zone_id": pu, "dropoff_zone_id": do, "request_ms": NOW})
    fl = FL.Fleet(geometry(), refresh_seconds=0, background=False, delay_rule=RULE)
    return r, fl, fl.snapshot(r, EtaStub(600))


def test_profile_is_stable_and_marked_synthetic():
    a, b = FL.profile("D00042"), FL.profile("D00042")
    assert a == b and a["synthetic"] is True
    assert a["plate"].startswith("T") and a["plate"].endswith("C") and len(a["plate"]) == 8
    assert FL.profile("D00043")["plate"] != a["plate"]


def test_counts(fleet):
    _, _, snap = fleet
    c = snap.counts()
    assert c == {"all": 5, "driving": 4, "available": 1, "en_route": 1, "on_trip": 3, "offline": 0, "delayed": 1}


def test_on_trip_driver_is_placed_along_the_trip(fleet):
    _, fl, snap = fleet
    i = snap.index["D2"]
    pu, do = snap.trips["r2"]["pickup_point"], snap.trips["r2"]["dropoff_point"]
    assert snap.progress[i] == pytest.approx(0.5)
    assert snap.lon[i] == pytest.approx((pu[0] + do[0]) / 2)
    assert snap.eta_ms[i] == NOW + 5 * 60_000 and not snap.delayed[i]
    assert snap.target[i] == 60


def test_late_leg_is_delayed_and_stops_short_of_the_dropoff(fleet):
    _, _, snap = fleet
    i = snap.index["D3"]
    assert snap.delayed[i] and snap.progress[i] == FL.PROGRESS_CAP


def test_en_route_driver_heads_to_the_pickup_point(fleet):
    _, fl, snap = fleet
    i = snap.index["D4"]
    start, pickup = fl.idle_point("D4", 30), snap.trips["r4"]["pickup_point"]
    assert snap.progress[i] == pytest.approx(0.2)
    assert snap.lon[i] == pytest.approx(start[0] + 0.2 * (pickup[0] - start[0]))
    assert snap.target[i] == 40


def test_unknown_trip_keeps_the_driver_in_their_zone(fleet):
    _, fl, snap = fleet
    i = snap.index["D5"]
    assert np.isnan(snap.progress[i]) and not snap.delayed[i]
    assert snap.lon[i] == pytest.approx(fl.idle_point("D5", 50)[0])
    row = FL.row(snap, i, fl, {})
    assert row["trip"]["known"] is False and row["trip"]["on_time"] is None


def test_route_and_row_views(fleet):
    _, fl, snap = fleet
    names = {20: "Pickup Zone", 60: "Dropoff Zone"}
    row = FL.row(snap, snap.index["D2"], fl, names)
    assert row["trip"]["pickup_zone_name"] == "Pickup Zone" and row["trip"]["on_time"] is True
    assert row["trip"]["minutes_left"] == 5.0
    route = FL.route(snap, snap.index["D2"], fl)
    assert route["todo"][0] == [row["lon"], row["lat"]] and route["after"] is None
    assert FL.route(snap, snap.index["D1"], fl) is None
    assert FL.route(snap, snap.index["D4"], fl)["after"] is not None


@pytest.mark.parametrize("status,expect", [("all", 5), ("driving", 4), ("available", 1), ("delayed", 1), ("en_route", 1)])
def test_status_filters(fleet, status, expect):
    _, fl, snap = fleet
    assert len(FL.search(snap, fl, {}, status, "")) == expect


def test_search_by_name_plate_and_zone(fleet):
    _, fl, snap = fleet
    p = fl.profile("D3")
    assert [snap.ids[i] for i in FL.search(snap, fl, {}, "all", p["plate"].lower())] == ["D3"]
    assert "D3" in [snap.ids[i] for i in FL.search(snap, fl, {}, "all", p["name"].split()[0])]
    assert [snap.ids[i] for i in FL.search(snap, fl, {10: "Astoria"}, "all", "astor")] == ["D1"]


def test_leg_etas_are_predicted_once(fleet, monkeypatch):
    r, fl, _ = fleet
    calls = []
    monkeypatch.setattr(OF, "eta_rows", lambda model, df: calls.append(len(df)) or df)
    fl.snapshot(r, EtaStub(600))
    assert calls == []                                    # every leg already has a prediction


# ------------------------------------------------------------------ stream side: trip records
def test_stream_writes_and_stamps_trips():
    r = FakeRedis()
    redis_store.write_trips(r, [{"ride_id": "x", "pickup_zone_id": 1, "dropoff_zone_id": 2, "request_ms": 100}])
    redis_store.apply_driver_events(r, [{"driver_id": "D", "status": "en_route", "zone_id": 5, "ride_id": "x", "event_ms": 110}])
    redis_store.apply_driver_events(r, [{"driver_id": "D", "status": "on_trip", "zone_id": 1, "ride_id": "x", "event_ms": 200}])
    redis_store.apply_driver_events(r, [{"driver_id": "D", "status": "available", "zone_id": 2, "ride_id": None, "event_ms": 900}])
    assert r.hgetall("trip:x") == {"pickup_zone_id": "1", "dropoff_zone_id": "2", "request_ms": "100", "driver_id": "D",
                                   "en_route_ms": "110", "on_trip_ms": "200", "completed_ms": "900"}
    assert r.ttl["trip:x"] == redis_store.TRIP_TTL_SEC
    assert r.s["drivers:available:2"] == {"D"}


def test_late_driver_event_does_not_touch_the_trip():
    r = FakeRedis()
    redis_store.apply_driver_events(r, [{"driver_id": "D", "status": "on_trip", "zone_id": 1, "ride_id": "x", "event_ms": 200}])
    redis_store.apply_driver_events(r, [{"driver_id": "D", "status": "en_route", "zone_id": 5, "ride_id": "x", "event_ms": 110}])
    assert "en_route_ms" not in r.hgetall("trip:x")


def test_delay_threshold_comes_from_the_band_rule(fleet):
    _, fl, snap = fleet
    assert snap.trips["r2"]["late_on_trip"] == pytest.approx(600 * 1.5)        # 10 min predicted: band 2
    assert snap.trips["r4"]["late_en_route"] == pytest.approx(600 * 1.5)


def test_eta_delay_rule_calibration():
    from ml import eta_delay
    rng = np.random.default_rng(0)
    pred = rng.uniform(120, 3600, 20_000)
    ratio = np.where(pred < 600, rng.lognormal(0, 0.4, pred.size), rng.lognormal(0, 0.2, pred.size))
    rule = eta_delay.fit(pred, pred * ratio, level=0.9)
    assert rule["ratio_q"][0] > rule["ratio_q"][2]                   # short trips get more slack
    ev = eta_delay.evaluate(pred, pred * ratio, rule)
    assert all(abs(b["flagged_share"] - 0.1) < 0.02 for b in ev["by_band"].values())
    assert eta_delay.conformal_q(np.arange(1, 10), 0.9) == 9                # ceil(10 * 0.9) = 9th smallest


def test_read_states_marks_missing_fields_as_none():
    r = FakeRedis()
    r.hset("driver:A", mapping={"status": "available", "zone_id": 7, "event_ms": 5})
    assert FL.read_states(r, ["A", "B"]) == [["available", "7", "5", None], [None, None, None, None]]


def test_stale_snapshot_is_served_while_a_rebuild_runs(fleet, monkeypatch):
    r, fl, first = fleet
    fl.background, started = True, []
    monkeypatch.setattr(FL.threading, "Thread", lambda target, args, **k: type("T", (), {"start": lambda self: started.append(args)})())
    assert fl.snapshot(r, EtaStub(600)) is first and len(started) == 1
    assert fl.snapshot(r, EtaStub(600)) is first and len(started) == 1      # rebuild in flight: no second one


def test_a_stuck_rebuild_is_given_up_and_cannot_overwrite_a_newer_one(fleet, monkeypatch):
    r, fl, first = fleet
    fl.background, started = True, []
    monkeypatch.setattr(FL.threading, "Thread", lambda target, args, **k: type("T", (), {"start": lambda self: started.append(args)})())
    fl.snapshot(r, EtaStub(600))
    fl._build_started -= FL.BUILD_TIMEOUT_SEC + 1                           # the first rebuild hangs
    fl.snapshot(r, EtaStub(600))
    (_, _, stuck_gen), (_, _, new_gen) = started
    assert new_gen > stuck_gen
    fl._rebuild(r, EtaStub(600), new_gen)
    newer = fl._snap
    assert newer is not first and fl._build_started == 0.0
    fl._rebuild(r, EtaStub(600), stuck_gen)                                  # finally returns: discarded
    assert fl._snap is newer


def test_snapshot_handles_an_empty_fleet(monkeypatch):
    monkeypatch.setattr(OF, "now_ms", lambda r: NOW)
    snap = FL.Fleet(geometry(), refresh_seconds=0, background=False, delay_rule=RULE).snapshot(FakeRedis(), None)
    assert snap.counts()["all"] == 0 and len(snap.lon) == 0
    assert isinstance(pd.Series(snap.status), pd.Series)
