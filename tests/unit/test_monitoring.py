"""Week 5: forecast log + live scoring, metric labels, map colours, Grafana/Prometheus config."""
from __future__ import annotations

import json
import pathlib
import re
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml

from monitoring import exporter
from serving import metrics

ROOT = pathlib.Path(__file__).resolve().parents[2]
SLOT = exporter.SLOT_SEC


class FakeRedis:
    """Hashes only: the calls serving.metrics and monitoring.exporter make."""

    def __init__(self):
        self.h: dict[str, dict[str, str]] = {}

    def hset(self, key, field=None, value=None, mapping=None):
        d = self.h.setdefault(key, {})
        if mapping:
            d.update({str(k): str(v) for k, v in mapping.items()})
        if field is not None:
            d[str(field)] = str(value)

    def hget(self, key, field):
        return self.h.get(key, {}).get(str(field))

    def hgetall(self, key):
        return dict(self.h.get(key, {}))

    def hkeys(self, key):
        return list(self.h.get(key, {}))

    def expire(self, key, ttl):
        return True

    def scan_iter(self, pattern, count=None):
        rx = re.compile("^" + re.escape(pattern).replace(r"\*", ".*") + "$")
        return [k for k in list(self.h) if rx.match(k)]

    def pipeline(self, transaction=False):
        return FakePipe(self)


class FakePipe:
    def __init__(self, r):
        self.r, self.ops = r, []

    def __getattr__(self, name):
        fn = getattr(self.r, name)
        return lambda *a, **k: self.ops.append(fn(*a, **k))

    def execute(self):
        out, self.ops = self.ops, []
        return out


T = 1_742_212_800          # a slot start (2025-03-17 12:00 UTC)


@pytest.fixture
def r():
    r = FakeRedis()
    table = pd.DataFrame({"zone_id": [1, 2, 3], "forecast": [10.0, 4.0, 0.0]})
    metrics.log_forecast(r, "demand_h1", T, table)
    for zone, actual in ((1, 12), (2, 4)):            # zone 3 had no requests: missing = 0
        r.hset(f"demand:{zone}", T, actual)
    return r


def test_forecast_is_logged_per_zone(r):
    assert r.hgetall(f"forecast:demand_h1:{T}") == {"1": "10.0", "2": "4.0", "3": "0.0"}


def test_not_scored_until_slot_is_final(r):
    # slot end + watermark not reached yet: late events could still change the actual count
    assert exporter.score_forecasts(r, "demand_h1", T + SLOT + exporter.WATERMARK_SEC - 1) == 0
    assert exporter.accuracy_history(r, "demand_h1") == []


def test_scoring_mae_and_totals(r):
    assert exporter.score_forecasts(r, "demand_h1", T + SLOT + exporter.WATERMARK_SEC) == 1
    [(slot, res)] = exporter.accuracy_history(r, "demand_h1")
    assert slot == T
    assert res["mae"] == pytest.approx((2 + 0 + 0) / 3, abs=1e-4)
    assert res["forecast_total"] == 14.0 and res["actual_total"] == 16 and res["zones"] == 3


def test_scoring_is_idempotent(r):
    now = T + 10 * SLOT
    assert exporter.score_forecasts(r, "demand_h1", now) == 1
    assert exporter.score_forecasts(r, "demand_h1", now) == 0      # already scored
    assert len(exporter.accuracy_history(r, "demand_h1")) == 1


def test_endpoint_label_is_route_template():
    req = SimpleNamespace(scope={"route": SimpleNamespace(path="/forecast/{zone_id}")}, method="GET")
    assert metrics.route_label(req) == "/forecast/{zone_id}"
    assert metrics.route_label(SimpleNamespace(scope={}, method="GET")) == "unmatched"
    before = metrics.REQUESTS.labels("/metrics", "GET", "200")._value.get()
    metrics.observe_request(SimpleNamespace(scope={"route": SimpleNamespace(path="/metrics")}, method="GET"), 200, 0.01)
    assert metrics.REQUESTS.labels("/metrics", "GET", "200")._value.get() == before   # scraper not counted


def test_map_colours():
    from dashboard import viz as V
    assert V.diverging(pd.Series([0.0]))[0] == V._rgb("#383838")            # balanced = neutral gray
    assert V.diverging(pd.Series([1.0]))[0] == V._rgb(V.DIVERGING[-1])      # shortage end
    assert V.diverging(pd.Series([-1.0]))[0] == V._rgb(V.DIVERGING[0])      # surplus end
    assert V.ramp_color(float("nan"), V.SEQ_BLUE) == V._rgb("#2a2a2a")     # no data: neutral, not "low"
    colors, vmax = V.sequential(pd.Series([0, 50, 100]), V.SEQ_BLUE, vmax=100)
    assert colors[0] == V._rgb(V.SEQ_BLUE[0]) and colors[-1] == V._rgb(V.SEQ_BLUE[-1]) and vmax == 100


def test_grafana_dashboard_palette_and_single_axis():
    dash = json.loads((ROOT / "infrastructure/grafana/dashboards/ride_platform.json").read_text(encoding="utf-8"))
    allowed = {"#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263",
               "#5a5a5a", "#fbb315", "#dc3c3d", "text", "transparent"}
    for p in dash["panels"]:
        text = json.dumps(p)
        for c in re.findall(r'"(?:fixedColor|color)": "([^"]+)"', text):
            assert c in allowed, f"{p['title']}: colour {c} not in palette"
        assert '"axisPlacement": "right"' not in text, f"{p['title']}: second y-axis"


def test_alert_rules_use_exported_metrics():
    rules = yaml.safe_load((ROOT / "infrastructure/prometheus/alerts.yml").read_text(encoding="utf-8"))
    source = (ROOT / "monitoring/exporter.py").read_text(encoding="utf-8") + (ROOT / "serving/metrics.py").read_text(encoding="utf-8")
    names = 0
    for g in rules["groups"]:
        for rule in g["rules"]:
            assert rule["labels"]["severity"] in ("warning", "critical")
            assert rule["annotations"]["summary"]
            for m in re.findall(r"\b([a-z_]+)(?:_total|_bucket)?\{|\b([a-z_]+_ratio|[a-z_]+_seconds|[a-z_]+_slots)\b", rule["expr"]):
                metric = (m[0] or m[1]).removesuffix("_bucket").removesuffix("_total")
                if metric in ("up",):
                    continue
                assert metric in source, f"{rule['alert']}: {metric} is not exported"
                names += 1
    assert names >= 6


def test_error_ratio_is_hour_matched(monkeypatch):
    # test WAPE 20% at 03:00, 10% at 08:00 (New York). 2025-03-17 07:00 UTC = 03:00 EDT, 12:00 UTC = 08:00 EDT
    monkeypatch.setattr(exporter, "test_wape_by_hour", lambda m: {3: 0.20, 8: 0.10})
    night, rush = 1_742_194_800, 1_742_212_800
    as_tested = [(night, {"abs_err": 20.0, "actual_total": 100, "mae": 0, "zones": 1}),
                 (rush, {"abs_err": 100.0, "actual_total": 1000, "mae": 0, "zones": 1})]
    assert exporter.error_ratio("demand_h1", as_tested) == pytest.approx(1.0)
    worse = [(rush, {"abs_err": 150.0, "actual_total": 1000, "mae": 0, "zones": 1})]
    assert exporter.error_ratio("demand_h1", worse) == pytest.approx(1.5)
    assert exporter.error_ratio("demand_h1", []) is None
