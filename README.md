# Ride Intelligence Platform

An end-to-end marketplace intelligence platform for ride-hailing, built on **60.3M real NYC
For-Hire Vehicle trips** (Uber/Lyft, Q1 2025). It forecasts demand in every zone of the city,
predicts trip duration, tracks live supply against demand, follows every driver on a live map,
and tells idle drivers where to go.

![Fleet console: 20,000 drivers at rush hour](docs/images/fleet_console_gap.png)

## Contents

1. [The problem](#the-problem)
2. [Results](#results)
3. [Architecture](#architecture)
4. [Design approach](#design-approach)
5. [The applications](#the-applications)
6. [Tech stack](#tech-stack)
7. [Quickstart](#quickstart)
8. [Repository layout](#repository-layout)
9. [Known limits](#known-limits)

## The problem

A ride-hailing marketplace loses money when supply and demand don't match. In some zones riders
wait or cancel; in others drivers sit idle. A dispatcher needs five answers, for 263 zones,
updated every few seconds:

1. **Where will demand be?** Ride requests per zone, 15 and 60 minutes ahead.
2. **How long will this trip take?** An ETA as soon as a ride is requested.
3. **Where is supply short right now?** Live demand against free drivers, per zone.
4. **Where should an idle driver go?** A ranked recommendation for each driver.
5. **Which trips are in trouble?** Every driver's trip, with an alert when it runs late.

The engineering problems behind those answers:

| Problem | Why it is hard | How it was solved |
|---|---|---|
| Scale | 60.3M trips must be cleaned, validated and aggregated before any model can use them | PySpark Bronze → Silver → Gold lake with checksummed, schema-checked, idempotent ingestion and per-row data-quality flags |
| Strong baselines | "Same slot last week" is hard to beat, and a model has to win every week, not once | Gradient-boosted models with lag, calendar and zone features; a 6-fold rolling-origin backtest |
| Training/serving skew | Features built offline in Spark and online from live events drift apart silently | One shared feature module; the API rebuilds the same features from Redis |
| Streaming correctness | Late events, duplicates, restarts and malformed messages corrupt live counts | Event-time watermarks, checkpoints, idempotent writes, a dead-letter topic, and reconciliation against batch |
| Unsafe model updates | Retraining can quietly ship a worse model | Champion/challenger registry with promotion gates |
| Misleading alerts | Raw error rises with traffic; a fixed "late" rule flags too many trips | Drift measured against test error for the same hours; delay alerts calibrated by conformal prediction |
| Latency under load | One Python API serves forecasts, ETAs and a 20,000-driver map | Profiling, dynamic batching, precompute with single-flight caching, Lua batch reads |
| Cost | Everything runs on free tiers | Every lake write reserves space against a 9 GB cap (Cloudflare R2 free tier) |

## Results

| Area | Result |
|---|---|
| Demand forecast, 15 min ahead (263 zones) | Test MAE **4.17** vs 5.10 for the best baseline: **18.4% better** |
| Demand forecast, 60 min ahead | Test MAE **4.42** vs 5.10: **13.4% better** |
| Backtest (6 weekly rolling-origin folds) | Model wins **6 of 6** folds at both horizons; worst fold still +11.2% (15 min) |
| Trip duration (ETA) | MAE **219 s** vs 249 s for the zone-pair × hour baseline: **12.2% better** |
| Streaming correctness | Full-day replay: **23,134 / 23,134** zone-slots match batch Gold exactly; **9,307 / 9,307** malformed events dead-lettered |
| Streaming throughput | 2.15M events for a full day in 46 s; Spark catches up at 50k–106k events/s |
| Live model accuracy | On a replayed day outside the training window, live/test error ratio **1.08** (15 min) and **1.07** (60 min): no drift |
| API under load | Open loop at 50 req/s, new slot every 15 s: p95 **2,615 ms → 49 ms**; capacity **95 → 251 req/s** |
| Forecast intervals | Conformal 80% / 90% intervals cover **79.7% / 89.9%** of the test window; **79.3%** in the worst volume band (fixed width: 47%) |
| Repositioning policy | Full-day replay at 20,000 drivers: unserved requests **14.1% → 2.25%**; coordination needs **28% fewer** repositioning trips |
| Fleet console | 20,000 drivers on one WebGL map; snapshot **0.92 s → 0.12 s**; requests 1–30 ms |
| Delay alerts | Calibrated rule flags **12%** of held-out trips (target 10%), evenly by trip length; the first fixed rule flagged 28% |
| Monitoring | 25 Grafana panels, 7 Prometheus alert rules (latency, errors, dead letters, model drift) |
| Tests | 112 unit tests, a Kafka → Spark → Redis integration test, a 16-check API smoke test, CI |

Two findings worth reading in [docs/ml_architecture.md](docs/ml_architecture.md): weather adds
less than 1% at these horizons, and the model's bias is +0.20 requests per slot against +1.20
for the best baseline.

## Architecture

```mermaid
flowchart LR
    subgraph BATCH["Batch path"]
        direction LR
        SRC[("NYC TLC HVFHV<br/>60.3M trips")] --> ING["Ingestion<br/>sha256, schema check,<br/>idempotent"]
        ING --> BRZ["Bronze<br/>raw Parquet"] --> SLV["Silver<br/>clean fact_rides<br/>+ DQ flags"] --> GLD["Gold<br/>15-min zone demand,<br/>OD aggregates"]
        GLD --> ML["Features + training<br/>XGBoost / LightGBM"] --> REG["MLflow +<br/>model registry"]
    end

    subgraph RT["Real-time path"]
        direction LR
        SIM["Simulator<br/>real requests +<br/>20k drivers"] --> KAF[["Kafka<br/>+ dead-letter topic"]]
        KAF --> SSS["Spark Structured<br/>Streaming"] --> RED[("Redis<br/>online features,<br/>drivers, trips")]
        RED --> API["FastAPI<br/>forecast · ETA ·<br/>repositioning · fleet"]
        API --> DSH["Streamlit<br/>ops console"]
        API --> FC["React fleet console<br/>MapLibre + deck.gl"]
        RED --> EXP["Exporter<br/>live accuracy"] --> PRM[("Prometheus")] --> GRF["Grafana"]
        API --> PRM
    end

    REG -- "champion models" --> API
```

**Batch path.** Raw monthly TLC files are downloaded, checksummed and schema-checked into Bronze.
Spark cleans them into a Silver trip table with data-quality flags, and aggregates Gold tables:
requests per zone per 15-minute slot, and origin–destination trip statistics. Features are
built from Gold, models are trained and backtested, and every run is tracked in MLflow. A model
is promoted to champion only if it passes the gates.

**Real-time path.** A simulator replays a real day of requests through Kafka with a synthetic
fleet of 20,000 drivers. Spark Structured Streaming counts requests per zone and slot, tracks
driver state and trips, and writes them to Redis. FastAPI reads Redis, builds the same features
as training, and serves forecasts, ETAs, recommendations and the fleet view to two consoles.
An exporter scores every live forecast once its slot closes; Prometheus and Grafana watch the
API, the stream and the models.

Design documents, each with its measured results:

| Document | Covers |
|---|---|
| [architecture.md](docs/architecture.md) | Full system, data lake layout, storage budget, design decisions |
| [ml_architecture.md](docs/ml_architecture.md) | Features, models, backtesting, champion/challenger promotion |
| [streaming_architecture.md](docs/streaming_architecture.md) | Simulator, Kafka, watermarks, checkpoints, reconciliation |
| [serving_architecture.md](docs/serving_architecture.md) | API endpoints, online features, driver ranking |
| [monitoring_architecture.md](docs/monitoring_architecture.md) | Metrics, alerts, live model scoring, dashboard |
| [week6_hardening.md](docs/week6_hardening.md) | Load testing and latency fixes, integration test, prediction intervals, explanations, policy evaluation, ops copilot |
| [fleet_console.md](docs/fleet_console.md) | React fleet console: 20k drivers on a WebGL map, trips, calibrated delay alerts, dispatch |

## Design approach

The project was built in layers, each one measured before the next started. These principles
guided the choices:

- **Real data, honest synthesis.** The demand and trips are real TLC records. Where data doesn't
  exist (driver identities, GPS positions), it is generated from the driver id, labelled as
  synthetic in the UI, and kept out of every metric.
- **Beat the baseline, every week.** Each model is compared with simple heuristics on a held-out
  window and in a 6-fold rolling backtest. It ships only if it wins.
- **One feature definition.** `ml/features.py` builds features for training from Gold and for
  serving from Redis. A parity test proves both give the same numbers.
- **Correct before fast.** The stream is idempotent and reconciles count by count with batch
  Gold. Bad events go to a dead-letter topic instead of stopping the pipeline.
- **Event time, not wall time.** Windows, watermarks and the serving clock all follow event
  time, so a historical day can be replayed at 60× and behave like a live one.
- **Uncertainty is part of the answer.** Forecasts come with conformal intervals, and the
  delay alert is a calibrated quantile, not a guess. Both are checked on data never used to fit them.
- **Measure, then optimize.** Every latency fix started from a profile under realistic load
  (open-loop, no coordinated omission) and was kept only if it moved p95.
- **Fail soft.** Caches serve the last good answer while they refresh. A stuck rebuild is
  replaced after 30 s, and a failed poll keeps the last data on screen with a banner.
- **Runs on a laptop, for free.** Docker Compose, free-tier storage, a 9 GB lake cap, and
  open-source tools only. One command starts each layer.

## The applications

Everything below runs locally under Docker Compose. Screenshots were taken during a 60× replay
of Monday 17 March 2025.

### Fleet console (React): http://localhost:4173

![Fleet console with a selected driver](docs/images/fleet_console_driver.png)

Every driver on a WebGL map, coloured by state (available, to pickup, on trip, delayed). The list
on the left has tabs, live counts and search by name, plate, id or zone. The selected driver's
card shows pickup and drop-off, the predicted arrival from the ETA model, and on-time or delayed
status; the map draws the route. Idle drivers get the three best zones to move to, with a "Send"
button. The screenshot at the top of this page shows the "demand gap" layer: red zones will have
more requests in the next 15 minutes than free drivers.
See [fleet_console.md](docs/fleet_console.md).

### Operations console (Streamlit): http://localhost:8501

Five pages for operations and model health.

**Overview:** the city at a glance. Requests in the last slot, the 15- and 60-minute forecasts,
free drivers, zones short of drivers, and the live model error. The map shows supply against
forecast demand by zone; the chart shows actual requests against the forecast and the same time
last week.

![Overview](docs/images/dashboard_overview.png)

**Demand Intelligence:** a forecast heatmap for the next slot, demand by borough, and a drill-down
into any zone with its history and forecast.

![Demand Intelligence](docs/images/dashboard_demand.png)

**ETA Analytics:** a trip-time calculator for any pair of zones, and the model's accuracy on
held-out trips (mean error 3.7 min, 77% of trips within 5 minutes).

![ETA Analytics](docs/images/dashboard_eta.png)

**Driver Operations:** the fleet by state, a map of shortfall against forecast, and the suggested
moves from oversupplied zones (the airports) to undersupplied ones.

![Driver Operations](docs/images/dashboard_drivers.png)

**ML Monitoring:** each forecast is scored once its slot closes. Live error is compared with the
error measured on the test set for the same hours (here 0.96× and 0.97×: no drift), and the city
total is plotted against the forecast.

![ML Monitoring](docs/images/dashboard_ml_monitoring.png)

### API (FastAPI): http://localhost:8000/docs

Forecasts with intervals and explanations, ETA, live zone state, driver recommendations,
rebalancing, the fleet endpoints, model health and the ops copilot.

![API documentation](docs/images/api_docs.png)

### Grafana: http://localhost:3000

Twenty-five panels across the API (request rate, p50/p95 latency, forecast cache), the stream
(events per second, Kafka against processed, time since the last write, the replay clock) and
the models (live against test error).

![Grafana](docs/images/grafana.png)

### Prometheus: http://localhost:9090

Seven alert rules in three groups: API down, slow or failing; model drift and a missing
exporter; a stalled stream and a high dead-letter rate.

![Prometheus alerts](docs/images/prometheus_alerts.png)

### MLflow: http://localhost:5000

Every training and backtest run with its parameters and metrics, and the registered champion
models (`demand_h1`, `demand_h4`, `eta`).

![MLflow runs](docs/images/mlflow.png)

## Engineering highlights

- **Training/serving parity.** The API builds live lag features from Redis exactly as training
  built them from Gold. Scoring 5,000 held-out trips through the serving path gives an ETA MAE of
  219.2 s, against 218.8 s in the training report.
- **Exactly-reconcilable streaming.** An idempotent Kafka producer, 10-minute watermarks,
  checkpointed state and idempotent Redis writes let `make reconcile` check the stream against
  batch Gold count by count.
- **Safe model promotion.** A new model becomes champion only if it beats the best baseline by at
  least 5% and is no worse than the current champion on the same test window.
- **Drift detection that isn't fooled by volume.** Live error is compared with test error for the
  same hours of the day (WAPE ratio), so quiet nights and busy rush hours don't cause false alerts.
- **Calibrated alerts.** "Delayed" means a trip has run longer than 90% of comparable trips take,
  with one threshold per band of trip length, fitted and tested on separate held-out weeks.
- **A 20,000-driver map in one draw call.** The API sends columns, gzipped once per snapshot;
  deck.gl draws them from typed arrays. Driver states come from Redis in one Lua call per 5,000
  drivers.
- **Built for free tiers.** Every lake write reserves space against a 9 GB cap first, so the
  lake stays inside Cloudflare R2's free tier.
- **Data quality.** Ingestion checks checksums and schemas, and is idempotent. Silver carries
  per-row DQ flags, and a DQ report is published for every partition.

## Tech stack

**Data:** PySpark, Parquet, Cloudflare R2 (S3 API), Neon Postgres + PostGIS<br/>
**ML:** XGBoost, LightGBM, scikit-learn, MLflow, conformal prediction, TreeSHAP<br/>
**Streaming:** Kafka, Spark Structured Streaming, Redis<br/>
**Serving:** FastAPI, Docker Compose<br/>
**Frontend:** React 19, TypeScript, Vite, MapLibre GL, deck.gl<br/>
**Monitoring and UI:** Prometheus, Grafana, Streamlit, PyDeck<br/>
**GenAI:** Claude tool use (ops copilot) with a grounding check and an eval harness

## Quickstart

Prerequisites: Docker Desktop (8 GB memory), a Neon project, and an S3-compatible bucket
(Cloudflare R2 free tier works). Copy `.env.example` to `.env.local` and fill in the values.

```bash
make build        # build the pipeline image
make week1        # ingest Q1 2025, build Bronze/Silver/Gold, data-quality report
make week2        # features, train demand + ETA models, backtest, register champions
make week3        # Kafka + Redis; then run `make stream` and `make simulate` in two terminals
make week4        # API on http://localhost:8000/docs, plus smoke tests
make week5        # Grafana :3000, Prometheus :9090, ops console :8501
make week6        # integration test, latency gate, prediction intervals, policy evaluation
make console      # React fleet console on http://localhost:4173
make test         # unit tests (local Spark, no lake needed)
```

Once everything is built, `docker compose up -d` starts all services. To see drivers move, run
`make stream` and `make simulate` in two terminals; the day replays at 60× (one hour per minute).

The ops copilot (`POST /copilot/ask`, `make copilot-eval`) needs Anthropic credentials:
`ANTHROPIC_API_KEY` in `.env.local`, or `ant auth login`.

Every target is listed, with a one-line description, in the [Makefile](Makefile).

| Service | Address |
|---|---|
| Fleet console (React) | http://localhost:4173 |
| Operations console (Streamlit) | http://localhost:8501 |
| API docs | http://localhost:8000/docs |
| Grafana | http://localhost:3000 |
| Prometheus | http://localhost:9090 |
| MLflow | http://localhost:5000 |

## Repository layout

```
data_ingestion/     download, checksum, schema validation, Bronze load
data_processing/    Spark Bronze → Silver → Gold, data-quality checks
ml/                 features, trainers, backtesting, model registry, conformal calibration
streaming/          simulator, Spark Structured Streaming job, reconciliation
serving/            FastAPI app, forecaster, ETA, driver ranking, fleet view, copilot
monitoring/         Prometheus exporter, live accuracy scoring, reports
dashboard/          Streamlit operations console (5 pages)
frontend/           React fleet console (Vite, MapLibre, deck.gl)
infrastructure/     Docker, Grafana, Prometheus, Neon configs
docs/               architecture and design documents, screenshots
tests/              unit and integration tests
```

## Known limits

- The driver fleet is simulated. Real driver positions aren't published, so drivers stay where
  they drop off and idle supply builds up at the airports.
- The fleet console infers positions from zones (a fixed point inside the zone, a straight line
  for a trip), not GPS, and the replay's drivers don't act on dispatch instructions.
- During a 60× replay, API p99 latency is 0.5–1.2 s: the background recompute of all 263 zones
  holds Python's GIL for about half a second every 15 s. p95 stays under 65 ms at 100 req/s.
  The next step is to run the recompute in a separate process.
- The policy evaluation assumes every driver follows the advice, and its "stay" baseline is
  pessimistic (simulated drivers pile up at the airports): read its gains as an upper bound.

## License

See [LICENSE](LICENSE).
