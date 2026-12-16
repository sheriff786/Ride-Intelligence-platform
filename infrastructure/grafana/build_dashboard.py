"""Builds infrastructure/grafana/dashboards/ride_platform.json (Grafana provisions it at start).

    python infrastructure/grafana/build_dashboard.py infrastructure/grafana/dashboards/ride_platform.json

Generated rather than hand-edited so every panel shares one palette, line width and unit style.
"""
import json, sys
# dataviz reference palette, dark-mode steps (Grafana runs dark): fixed order, never cycled
S1, S2, S3 = "#338ced", "#e76624", "#00a888"
SLOTS = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]
OTHER = "#5a5a5a"
# a series keeps its slot by NAME (never by rank), so a quiet endpoint does not repaint the others
ENDPOINTS = ["/forecast", "/forecast/{zone_id}", "/eta", "/drivers/{driver_id}/recommendation",
             "/rebalance", "/zones/{zone_id}/live", "/models", "/health"]
GOOD, WARN, CRIT = "#0aac23", "#fbb315", "#dc3c3d"
DS = {"type": "prometheus", "uid": "prometheus"}
panels, pid = [], [0]

def nid():
    pid[0] += 1; return pid[0]

def row(title, y):
    panels.append({"type": "row", "title": title, "id": nid(), "collapsed": False,
                   "gridPos": {"h": 1, "w": 24, "x": 0, "y": y}, "panels": []})

def stat(title, expr, x, y, unit="short", decimals=None, thresholds=None, desc="", w=4):
    steps = thresholds or [{"color": "text", "value": None}]
    p = {"type": "stat", "title": title, "id": nid(), "datasource": DS, "description": desc,
         "gridPos": {"h": 4, "w": w, "x": x, "y": y},
         "targets": [{"refId": "A", "expr": expr, "datasource": DS, "instant": True}],
         "options": {"reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False},
                     "colorMode": "value" if thresholds else "none", "graphMode": "none", "textMode": "value",
                     "justifyMode": "auto", "orientation": "auto"},
         "fieldConfig": {"defaults": {"unit": unit, "thresholds": {"mode": "absolute", "steps": steps}},
                         "overrides": []}}
    if decimals is not None:
        p["fieldConfig"]["defaults"]["decimals"] = decimals
    panels.append(p)

def ts(title, targets, x, y, w=12, h=8, unit="short", desc="", threshold=None, stack=False, min0=True, names=None):
    """targets: list of (expr, legend, color). names: fixed series name -> colour for label-split series."""
    fixed = [(leg, col) for _, leg, col in targets if col] + list((names or {}).items())
    overrides = [{"matcher": {"id": "byName", "options": leg},
                  "properties": [{"id": "color", "value": {"mode": "fixed", "fixedColor": col}}]}
                 for leg, col in fixed]
    custom = {"lineWidth": 2, "fillOpacity": 0 if not stack else 20, "showPoints": "never",
              "spanNulls": True, "axisPlacement": "auto", "gradientMode": "none",
              "stacking": {"mode": "normal" if stack else "none", "group": "A"},
              "thresholdsStyle": {"mode": "dashed" if threshold is not None else "off"}}
    steps = [{"color": "transparent", "value": None}]
    if threshold is not None:
        steps.append({"color": CRIT, "value": threshold})
    d = {"unit": unit, "custom": custom, "color": {"mode": "fixed", "fixedColor": S1},
         "thresholds": {"mode": "absolute", "steps": steps}}
    if min0:
        d["min"] = 0
    panels.append({"type": "timeseries", "title": title, "id": nid(), "datasource": DS, "description": desc,
                   "gridPos": {"h": h, "w": w, "x": x, "y": y},
                   "targets": [{"refId": chr(65 + i), "expr": e, "legendFormat": leg, "datasource": DS}
                               for i, (e, leg, _) in enumerate(targets)],
                   "options": {"legend": {"displayMode": "list", "placement": "bottom", "showLegend": len(targets) > 1},
                               "tooltip": {"mode": "multi", "sort": "none"}},
                   "fieldConfig": {"defaults": d, "overrides": overrides}})

y = 0
row("Health at a glance", y); y += 1
stat("API requests / s", 'sum(rate(api_requests_total[2m]))', 0, y, "reqps", 2)
stat("API p95 latency", 'histogram_quantile(0.95, sum by (le) (rate(api_request_seconds_bucket[5m])))', 4, y, "s", 3,
     [{"color": GOOD, "value": None}, {"color": WARN, "value": 0.25}, {"color": CRIT, "value": 0.5}])
stat("Stream events / s", 'sum(rate(stream_events_total[2m]))', 8, y, "short", 0)
stat("Dead-letter share", 'sum(rate(stream_events_total{kind="dead_letter"}[5m])) / clamp_min(sum(rate(stream_events_total{kind=~"ride|driver"}[5m])), 1e-9)',
     12, y, "percentunit", 2, [{"color": GOOD, "value": None}, {"color": WARN, "value": 0.01}, {"color": CRIT, "value": 0.02}])
stat("15-min model: live / test error", 'model_live_error_ratio{model="demand_h1"}', 16, y, "short", 2,
     [{"color": GOOD, "value": None}, {"color": WARN, "value": 1.1}, {"color": CRIT, "value": 1.2}],
     "Live absolute error over the last 8 scored slots / the error the held-out test predicts for the same hours of day (test WAPE by hour x volume). 1.0 = as tested; alert above 1.2.")
stat("Alerts firing", 'count(ALERTS{alertstate="firing"}) or vector(0)', 20, y, "short", 0,
     [{"color": GOOD, "value": None}, {"color": CRIT, "value": 1}])
y += 4

row("API (FastAPI serving layer)", y); y += 1
ts("Request rate by endpoint", [('sum by (endpoint) (rate(api_requests_total[2m]))', "{{endpoint}}", None)], 0, y, unit="reqps",
   names=dict(zip(ENDPOINTS, SLOTS)) | {"/admin/reload": OTHER},
   desc="Endpoint label is the route template, so per-zone calls aggregate into one series.")
ts("Latency p50 / p95 (all endpoints)", [
    ('histogram_quantile(0.50, sum by (le) (rate(api_request_seconds_bucket[5m])))', "p50", S1),
    ('histogram_quantile(0.95, sum by (le) (rate(api_request_seconds_bucket[5m])))', "p95", S2)], 12, y, unit="s", threshold=0.5,
   desc="Dashed red line: ApiSlowP95 alert threshold (500 ms).")
y += 8
ts("Forecast cache: hits vs computes", [
    ('sum(rate(forecast_cache_total{result="hit"}[5m]))', "hit", S1),
    ('sum(rate(forecast_cache_total{result="miss"}[5m]))', "compute (new slot)", S2)], 0, y, unit="ops",
   desc="All 263 zones are forecast once per new slot; every other lookup is a cache hit.")
ts("Time to forecast all 263 zones", [('histogram_quantile(0.95, sum by (le, model) (rate(forecast_compute_seconds_bucket[30m])))', "{{model}} p95", None)],
   12, y, unit="s", names={"demand_h1 p95": S1, "demand_h4 p95": S2})
y += 8

row("Real-time stream (Kafka -> Spark -> Redis)", y); y += 1
ts("Events processed / s by type", [
    ('rate(stream_events_total{kind="ride"}[2m])', "ride requests", S1),
    ('rate(stream_events_total{kind="driver"}[2m])', "driver status", S2),
    ('rate(stream_events_total{kind="dead_letter"}[2m])', "dead letter", S3)], 0, y, unit="short")
ts("Kafka written vs stream processed (ride requests / s)", [
    ('rate(kafka_topic_messages_total{topic="ride-requests"}[2m])', "written to Kafka", S1),
    ('rate(stream_events_total{kind="ride"}[2m]) + rate(stream_events_total{kind="dead_letter"}[2m]) * 0', "processed by stream", S2)], 12, y, unit="short",
   desc="The two lines track each other while the stream keeps up; a gap that grows means lag.")
y += 8
ts("Seconds since the stream last wrote to Redis", [('stream_last_update_age_seconds', "age", S1)], 0, y, unit="s", threshold=120,
   desc="Only a problem while Kafka is still receiving events (StreamStalled alert).")
ts("Stream clock (replayed event time)", [('stream_event_time_seconds * 1000', "event time", S1)], 12, y, unit="dateTimeAsIso", min0=False)
y += 8

row("Marketplace (from Redis + 15-min forecast)", y); y += 1
ts("Drivers: free vs on a trip", [
    ('market_drivers{state="free"}', "free", S1), ('market_drivers{state="busy"}', "on a trip / en route", S2)], 0, y, stack=True)
ts("Forecast demand vs driver gaps (next 15 min)", [
    ('market_forecast_requests', "forecast requests", S1),
    ('market_forecast_shortfall', "shortfall (zones short of drivers)", S2),
    ('market_idle_surplus', "idle surplus (zones with extra drivers)", S3)], 12, y,
   desc="Shortfall and surplus both large = drivers in the wrong places; repositioning fixes this.")
y += 8

row("Model monitoring (live accuracy vs held-out test)", y); y += 1
for i, (m, label) in enumerate((("demand_h1", "15-min demand model"), ("demand_h4", "60-min demand model"))):
    ts(f"{label}: live MAE vs test MAE", [
        (f'model_live_mae{{model="{m}"}}', "live MAE (latest slot)", S1),
        (f'model_live_mae_avg{{model="{m}"}}', "live MAE (last 8 slots)", S2),
        (f'model_test_mae{{model="{m}"}}', "test MAE (training report)", S3)], 12 * i, y, unit="short",
       desc="Requests per zone per 15-min slot. Each logged forecast is scored once its slot closes.")
y += 8
panels.append({"type": "table", "title": "Champion models loaded by the API", "id": nid(), "datasource": DS,
               "gridPos": {"h": 6, "w": 12, "x": 0, "y": y},
               "targets": [{"refId": "A", "expr": "model_info", "format": "table", "instant": True, "datasource": DS}],
               "transformations": [{"id": "organize", "options": {"excludeByName": {"Time": True, "Value": True, "__name__": True, "instance": True, "job": True}}}]})
panels.append({"type": "alertlist", "title": "Alert rules", "id": nid(), "gridPos": {"h": 6, "w": 12, "x": 12, "y": y},
               "options": {"alertInstanceLabelFilter": "", "dashboardAlerts": False, "groupMode": "default",
                           "maxItems": 20, "sortOrder": 1, "stateFilter": {"firing": True, "pending": True, "normal": True},
                           "viewMode": "list", "datasource": "Prometheus"}})

dash = {"uid": "ride-platform", "title": "Ride Intelligence - Platform Health", "tags": ["ride-intelligence"],
        "timezone": "browser", "schemaVersion": 39, "version": 1, "editable": False, "refresh": "15s",
        "time": {"from": "now-1h", "to": "now"}, "panels": panels, "templating": {"list": []}, "annotations": {"list": []}}
json.dump(dash, open(sys.argv[1], "w", encoding="utf-8"), indent=2)
print(len(panels), "panels")
