# Monitoring and dashboard architecture

This document covers Week 5 of the Ride Intelligence Platform. Two things were added:

- **Monitoring.** Prometheus collects metrics and evaluates alert rules, and Grafana shows them.
- **An operations console.** A Streamlit dashboard with five pages and NYC maps.

The monitoring covers the API, the real-time stream, the marketplace, and the **live accuracy** of the models.

Everything is free and self-hosted in Docker. Prometheus and Grafana OSS are open source. Grafana Cloud is not used.

For the whole platform, see [architecture.md](architecture.md). The API this builds on is described in [serving_architecture.md](serving_architecture.md).

| What | URL | Started by |
|---|---|---|
| Operations console (Streamlit) | http://localhost:8501 | `make dashboard` |
| Grafana: platform health | http://localhost:3000 | `make monitoring` |
| Prometheus: queries, alert rules | http://localhost:9090 | `make monitoring` |
| Exporter: raw metrics | http://localhost:9100/metrics | `make monitoring` |
| API metrics | http://localhost:8000/metrics | `make api` |

## 1. Flow

```mermaid
flowchart TB
    subgraph RT["Real-time path (Week 3)"]
        direction LR
        SIM["Simulator"] --> K[("Kafka")] --> SP["Spark stream"] --> R[("Redis<br/>demand, drivers, live")]
    end
    subgraph SV["Serving (Week 4)"]
        API["FastAPI<br/>/metrics"]
    end
    R --> API
    API -- "forecast:{model}:{slot}<br/>logged at each new slot" --> R
    subgraph MON["Monitoring (Week 5)"]
        direction LR
        EXP["Exporter :9100<br/>scores forecasts<br/>stream, Kafka, market"]
        PROM[("Prometheus :9090<br/>3 days / 500 MB<br/>7 alert rules")]
        GRAF["Grafana :3000<br/>platform health"]
    end
    R --> EXP
    K --> EXP
    API --> EXP
    EXP -- "accuracy:{model}" --> R
    API -- scrape --> PROM
    EXP -- scrape --> PROM
    PROM --> GRAF
    subgraph UI["Operations console :8501"]
        DSH["Streamlit + PyDeck + Plotly<br/>5 pages, TLC zone polygons"]
    end
    API --> DSH
    R --> DSH
    PROM --> DSH
    LAKE[("R2 lake<br/>silver/taxi_zones")] -- "zone boundaries" --> DSH
```

## 2. Live model accuracy: how a forecast is checked

A test MAE says how good a model *was* on March 16–31. Live accuracy shows how good it is *now*, on data it has never seen.

1. **Log.** When the API computes forecasts for a new slot, it writes every zone's forecast to Redis. This happens once per slot per model, for all 263 zones. The key is `forecast:{model}:{target_slot}`, with a 2-day expiry (`serving/metrics.py`).
2. **Wait.** The slot must be final before it can be scored. That means the slot has ended *and* the stream's 10-minute watermark has passed, because late events can still change the count until then.
3. **Score.** The exporter compares each forecast with `demand:{zone}` for that slot. It stores the MAE, the city totals and the zone count in `accuracy:{model}`. Each slot is scored once (`monitoring/exporter.py`).
4. **Compare fairly.** Raw MAE grows with volume. A quiet 3 a.m. always looks better than the overall test MAE, and the rush hour always looks worse. So drift is measured as

   `model_live_error_ratio` = live absolute error over the last 8 slots ÷ Σ (test WAPE for that slot's hour × actual requests)

   The test WAPE by hour comes from the training report (`reports/ml/<model>.json`). A ratio of 1.0 means the model is performing exactly as it did on the held-out test, for this time of day and this volume.
5. **Alert.** **ModelDrift** fires when the ratio is above 1.2 for 10 minutes (at least 4 scored slots).

The exporter also calls the API every 5 s. That way a forecast is logged for every slot, even with no user traffic.

## 3. Metrics

| Metric | Type | From | Meaning |
|---|---|---|---|
| `api_requests_total{endpoint,method,status}` | counter | API | Requests. `endpoint` is the route template, so the label stays low-cardinality. |
| `api_request_seconds{endpoint}` | histogram | API | Latency (p50 / p95 in Grafana). |
| `forecast_cache_total{model,result}` | counter | API | `hit` = served from the slot cache; `miss` = a new slot was computed. |
| `forecast_compute_seconds{model}` | histogram | API | Time to forecast all 263 zones. |
| `model_info{model,version,algorithm}`, `model_test_mae{model}` | gauge | API | The loaded champions. |
| `stream_events_total{kind}` | counter | exporter | Ride, driver and dead-letter events processed by Spark. |
| `stream_event_time_seconds`, `stream_last_update_age_seconds` | gauge | exporter | The stream clock, and seconds since its last write to Redis. |
| `kafka_topic_messages_total{topic}` | counter | exporter | Messages written to each topic (partition end offsets). |
| `market_drivers{state}`, `market_requests_last_slot` | gauge | exporter | Free and busy drivers; requests in the last slot. |
| `market_forecast_shortfall`, `market_idle_surplus`, `market_zones_undersupplied` | gauge | exporter | 15-min forecast vs free drivers, per zone, summed. |
| `model_live_mae{model}`, `model_live_mae_avg{model}`, `model_live_error_ratio{model}`, `model_scored_slots{model}` | gauge | exporter | Live accuracy (section 2). |

## 4. Alert rules (`infrastructure/prometheus/alerts.yml`)

| Alert | Fires when | Severity |
|---|---|---|
| ApiDown | Prometheus cannot reach the API for 1 min | critical |
| ApiSlowP95 | p95 latency is above 500 ms for 5 min | warning |
| ApiErrors | More than 1% of requests return 5xx for 5 min | warning |
| StreamStalled | Kafka is still receiving ride events, but the stream hasn't written to Redis for 2 min | critical |
| DeadLetterRateHigh | More than 2% of events are rejected for 2 min (normal is about 0.5%) | warning |
| ModelDrift | Live error / test error for the same hours is above 1.2 for 10 min (needs at least 4 scored slots) | warning |
| ExporterSourceDown | The exporter can't reach Redis, Kafka or the API for 2 min | warning |

Alerts show up in Prometheus (Alerts tab), in Grafana, and on the console's ML Monitoring page. Sending notifications by e-mail or Slack would need Alertmanager plus an outside service, so it was left out to keep the stack local and free.

## 5. Operations console (`dashboard/`)

| Page | Shows | Sources |
|---|---|---|
| **Overview** | 6 KPIs; NYC zone map with 3 layers (supply vs demand balance, forecast demand, free drivers; optional 3D); most-short and most-idle zones; city demand for the last 24 h vs last week, plus the 15- and 60-min forecasts | API `/forecast`, Redis |
| **Demand Intelligence** | Zone heatmap (forecast, or change vs the same slot last week); forecast by borough; zone drill-down (actual, last week, both forecasts); top-20 ranking | API `/forecast`, `/forecast/{zone}`, Redis |
| **ETA Analytics** | ETA calculator with a pickup → drop-off arc on the map; actual vs predicted density on 5,000 held-out test trips; MAE vs baselines; error by hour and by trip length; feature importance | API `/eta`, `reports/ml/eta.json`, `reports/ml/eta_test_sample.parquet` |
| **Driver Operations** | Driver states and utilisation; shortfall map with **repositioning arcs** from the four idlest zones; where the free drivers are; single-driver lookup | API `/drivers/{id}/recommendation`, Redis |
| **ML Monitoring** | Live MAE per slot, and the hour-matched live/test error ratio with a status label; city forecast vs actual per slot; input drift (vs last week); API rate and latency; stream events per second; alert states; loaded champions | Redis `accuracy:*`, Prometheus, API `/models` |

**Maps.** The maps draw the official TLC taxi-zone **polygons** (`silver/taxi_zones.geometry_wkt`, already in lon/lat), not centroids. They are simplified to about 30 m (`SIMPLIFY_DEG`), which makes them about 10 times lighter. Each polygon part, such as an island, is drawn separately. The basemap is Carto dark, which is free and needs no token.

**Colour.** The rules come from the dataviz reference palette, using its dark-mode steps:

| Job | Scale | Used for |
|---|---|---|
| Polarity | **Diverging** blue → gray → red, equal steps per arm | Supply vs demand: blue = spare drivers, gray = balanced, red = short |
| Magnitude | **Sequential**, one hue, dark → light | Demand = blue; free drivers = orange (a second magnitude takes the next hue) |
| Identity | Categorical in **fixed order**: blue, orange, aqua | Actual / last week / forecast, the same on every page |
| State | Status green / amber / red, always with an icon and a label | Health and alerts only |

Other chart rules:
- Every chart has one y-axis.
- Text uses text colours, never series colours.
- KPI deltas are neutral, because more requests is neither good nor bad.
- Every map has a hover tooltip and an HTML legend.
- An all-zones table is the accessible fallback.

**ETA evaluation sample.** `make eta-eval` takes 5,000 random trips from the test window (16–31 March, never used in training). It predicts each one through `serving.eta.predict`, the same code that `POST /eta` uses, and saves `reports/ml/eta_test_sample.parquet`, about 200 KB. Its MAE of **219.2 s** matches the training report's **218.8 s**. That confirms the serving features are the same as the training features.

## 6. Results: replay of Monday 17 March 2025, 00:00–14:00 at 60x

<!-- RESULTS:START -->
Stream clock at the end: **Mon 17 Mar 2025, 14:00** (New York). Stream totals: 301,341 ride events,
786,020 driver events, 5,469 dead letters (0.50%; the simulator injects 0.5% bad events).

### Live accuracy: every forecast scored against what happened

| Model | Slots scored (NYC time) | Live MAE (mean) | Test MAE | Live / test error, same hours | City total error per slot (median) |
|---|---|---|---|---|---|
| demand_h1 (15 min ahead) | 55 (00:00–13:30) | 3.69 | 4.17 | **1.08** | 3.5% |
| demand_h4 (60 min ahead) | 52 (00:45–13:30) | 3.85 | 4.42 | **1.07** | 4.2% |

### Why the comparison is hour-matched

| Model | Time of day | Live MAE | Live WAPE | Test WAPE, same hours | Ratio |
|---|---|---|---|---|---|
| demand_h1 | night 00–05 | 2.66 | 26.8% | 21.9% | 1.23 |
| demand_h1 | morning rush 06–09 | 4.68 | 14.7% | 15.3% | 0.96 |
| demand_h1 | midday 10–13 | 4.28 | 17.2% | 15.6% | 1.10 |
| demand_h4 | night 00–05 | 2.69 | 29.4% | 23.8% | 1.24 |
| demand_h4 | morning rush 06–09 | 4.84 | 15.2% | 15.9% | 0.96 |
| demand_h4 | midday 10–13 | 4.43 | 17.8% | 16.2% | 1.10 |

Raw MAE moves with volume: low at night and high in the rush. Compared with the overall test MAE, the night looks
better than it is and the rush looks worse. The ratio compares WAPE with the test set's WAPE for the same hours.
**No drift**: over the whole run the hour-matched ratios are demand_h1 1.08, demand_h4 1.07 (alert threshold 1.2) on this replayed Monday, which is outside the training window.

The alert watches the rolling 8-slot ratio. Its peak during the run was demand_h1 1.14, demand_h4 1.13, and ModelDrift
never fired. The night band runs a little above 1.0 because counts are tiny there (2–3 requests
per zone per slot), so a few requests more or less move WAPE a lot.

### Platform

| Measure | Value (last 30 wall minutes) |
|---|---|
| Peak stream throughput | 1,964 events/s |
| Peak API p95 latency | 476 ms (60x replay: a new slot every 15 s; see Known limits) |
| API requests served (since API start) | 569 |
| Forecast cache (since API start) | 351 hits, 116 computes (one per new slot per model) |
| Alerts firing at the end | 0 |
<!-- RESULTS:END -->

## 7. Code map

| File | Role |
|---|---|
| [`serving/metrics.py`](../serving/metrics.py) | API instruments; `log_forecast` (the forecast log) |
| [`serving/api.py`](../serving/api.py) | Timing middleware → metrics; `GET /metrics` |
| [`serving/forecaster.py`](../serving/forecaster.py) | Cache hit/miss counts; logs each new slot's forecasts |
| [`monitoring/exporter.py`](../monitoring/exporter.py) | Scrape-time collector, plus the scoring/warm-up loop |
| [`monitoring/eta_eval.py`](../monitoring/eta_eval.py) | ETA actual-vs-predicted sample for the console |
| [`monitoring/report.py`](../monitoring/report.py) | Writes section 6 (Results) from Redis + Prometheus: `make monitoring-report` |
| [`infrastructure/grafana/build_dashboard.py`](../infrastructure/grafana/build_dashboard.py) | Generates the Grafana dashboard JSON (one palette, fixed series colours) |
| [`infrastructure/prometheus/prometheus.yml`](../infrastructure/prometheus/prometheus.yml) | Scrape targets; retention is set in compose |
| [`infrastructure/prometheus/alerts.yml`](../infrastructure/prometheus/alerts.yml) | 7 alert rules |
| [`infrastructure/grafana/provisioning/`](../infrastructure/grafana/provisioning/) | Datasource and dashboard provider (no clicking needed) |
| [`infrastructure/grafana/dashboards/ride_platform.json`](../infrastructure/grafana/dashboards/ride_platform.json) | 25-panel "Platform Health" dashboard |
| [`dashboard/app.py`](../dashboard/app.py) | Console entry: page menu, stream clock, health badges, auto-refresh |
| [`dashboard/data.py`](../dashboard/data.py) | The only module that reads the API, Redis, Prometheus and the lake (cached 10–30 s) |
| [`dashboard/viz.py`](../dashboard/viz.py) | Palette, `zone_map` (PyDeck polygons + arcs), legend, Plotly style |
| [`dashboard/views/*.py`](../dashboard/views/) | The five pages |
| [`.streamlit/config.toml`](../.streamlit/config.toml) | Dark theme |
| [`tests/unit/test_monitoring.py`](../tests/unit/test_monitoring.py) | Scoring, hour-matched drift ratio, labels, colours, dashboard and alert config (9 tests) |

## 8. Running it

```bash
make week5          # API + exporter + Prometheus + Grafana + ETA sample + console
make stream         # terminal 1: Spark stream (after `make week3` the first time)
make simulate       # terminal 2: replay the day at 60x
# open http://localhost:8501 (console) and http://localhost:3000 (Grafana)
```

Memory limits (Docker Desktop has 8 GB): exporter 256 MB, Prometheus 384 MB, Grafana 256 MB, console 768 MB. MLflow can be stopped during a replay.

## Known limits

- **The fleet is synthetic.** Real driver positions aren't published. Drivers stay where they drop off, so idle supply piles up at the airports (7,197 free drivers at LGA/JFK/EWR at 08:45). That makes 258 of 263 zones look short of drivers. The repositioning plan exists to fix exactly this.
- **Live accuracy needs the replay running.** A slot is scored about 25 stream-minutes after its forecast is made.
- **Prometheus uses wall-clock time and the replay uses stream time.** At 60x, one Grafana minute is one replayed hour. The console's accuracy charts use stream time.
- **API p95 latency rises to about 470 ms during a 60x replay.** A new 15-minute slot arrives every 15 wall seconds, so each model recomputes all 263 zones (0.5–0.8 s) 60 times more often than in real time. Each recompute is one slow request among many cache hits. In real time it happens once per 15 minutes, and p95 is a few milliseconds (Week 4 results). ApiSlowP95 is therefore close to firing during fast replays. That is expected, and it shows the alert works.
- **No notification channel.** Alerts are evaluated and displayed, but not sent anywhere.
