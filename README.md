# Ride Intelligence Platform

An end-to-end marketplace intelligence platform for ride-hailing, built on **60.3M real NYC
For-Hire Vehicle trips** (Uber/Lyft, Q1 2025). It forecasts demand in every zone of the city,
predicts trip duration, tracks live supply against demand, and tells idle drivers where to go.

It has two paths, both built and tested:

- **Batch:** a Bronze → Silver → Gold data lake on PySpark, feature pipelines, and XGBoost /
  LightGBM models tracked in MLflow with a champion/challenger registry.
- **Real time:** a marketplace simulator → Kafka → Spark Structured Streaming → Redis →
  FastAPI, with Prometheus/Grafana monitoring that scores every live forecast against what
  actually happened.

## Results

| Area | Result |
|---|---|
| Demand forecast, 15 min ahead (263 zones) | Test MAE **4.17** vs 5.10 for the best baseline: **18.4% better** |
| Demand forecast, 60 min ahead | Test MAE **4.42** vs 5.10: **13.4% better** |
| Backtest (6 weekly rolling-origin folds) | Model wins **6 of 6** folds at both horizons; worst fold still +11.2% (15 min) |
| Trip duration (ETA) | MAE **219 s** vs 249 s for the zone-pair × hour baseline: **12.2% better** |
| Streaming correctness | Full-day replay: **23,134 / 23,134** zone-slots match batch Gold exactly; **9,307 / 9,307** malformed events dead-lettered |
| Streaming throughput | 2.15M events for a full day in 46 s; Spark catches up at 50k–106k events/s |
| API latency | Cached forecast 2–5 ms, ETA ~40 ms, driver recommendation 10 ms |
| Live model accuracy | On a replayed day outside the training window, live/test error ratio **1.08** (15 min) and **1.07** (60 min): no drift |
| Monitoring | 25 Grafana panels, 7 Prometheus alert rules (latency, errors, dead letters, model drift) |
| API under load (Week 6) | Open loop at 50 req/s, new slot every 15 s: p95 **2,615 ms → 49 ms**; capacity **95 → 251 req/s** |
| Forecast intervals | Conformal 80% / 90% intervals cover **79.7% / 89.9%** of the test window; **79.3%** in the worst volume band (fixed width: 47%) |
| Repositioning policy | Full-day replay at 20,000 drivers: unserved requests **14.1% → 2.25%**; coordination needs **28% fewer** repositioning trips |
| Streaming integration test | Real Kafka → Spark → Redis: exact counts, dead letters, checkpoint restart and watermark asserted |

Two findings worth reading in [docs/ml_architecture.md](docs/ml_architecture.md): weather adds
less than 1% at these horizons, and during a demand drop in the test period the baseline's bias
grew 5× while the model stayed stable.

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
        KAF --> SSS["Spark Structured<br/>Streaming"] --> RED[("Redis<br/>online features")]
        RED --> API["FastAPI<br/>forecast · ETA ·<br/>repositioning"] --> DSH["Streamlit<br/>ops console"]
        API --> FC["React fleet console<br/>MapLibre + deck.gl"]
        RED --> EXP["Exporter<br/>live accuracy"] --> PRM[("Prometheus")] --> GRF["Grafana"]
        API --> PRM
    end

    REG -- "champion models" --> API
```

Design documents, each with its measured results:

| Document | Covers |
|---|---|
| [architecture.md](docs/architecture.md) | Full system, data lake layout, storage budget, design decisions |
| [ml_architecture.md](docs/ml_architecture.md) | Features, models, backtesting, champion/challenger promotion |
| [streaming_architecture.md](docs/streaming_architecture.md) | Simulator, Kafka, watermarks, checkpoints, reconciliation |
| [serving_architecture.md](docs/serving_architecture.md) | API endpoints, online features, driver ranking |
| [monitoring_architecture.md](docs/monitoring_architecture.md) | Metrics, alerts, live model scoring, dashboard |
| [fleet_console.md](docs/fleet_console.md) | React fleet console: 20k drivers on a WebGL map, trips, calibrated "delayed" alerts, dispatch |
| [week6_hardening.md](docs/week6_hardening.md) | Load testing and latency fixes, integration test, prediction intervals, explanations, policy evaluation, ops copilot |

## Fleet console

![Fleet console](docs/images/fleet_console_driver.png)

`make console` serves it at http://localhost:4173: every driver on the map with their current
trip, a predicted arrival, an on-time or delayed status, and a list with search and filters.
Idle drivers can be sent to the zones the demand model expects to run short. Driver names,
plates and exact map points are synthetic; statuses, trips and predictions come from the
replay and the models. Details in [fleet_console.md](docs/fleet_console.md).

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
- **Built for free tiers.** Every lake write reserves space against a 9 GB cap first, so the
  lake stays inside Cloudflare R2's free tier.
- **Data quality.** Ingestion checks checksums and schemas, and is idempotent. Silver carries
  per-row DQ flags, and a DQ report is published for every partition.

## Tech stack

**Data:** PySpark, Parquet, Cloudflare R2 (S3 API), Neon Postgres + PostGIS<br/>
**ML:** XGBoost, LightGBM, scikit-learn, MLflow<br/>
**Streaming:** Kafka, Spark Structured Streaming, Redis<br/>
**Serving:** FastAPI, Docker Compose<br/>
**Frontend:** React 19, TypeScript, Vite, MapLibre GL, deck.gl<br/>
**Monitoring and UI:** Prometheus, Grafana, Streamlit, PyDeck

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
make console      # React fleet console on http://localhost:4173 (replay for live data)
make test         # unit tests (local Spark, no lake needed)
```

The ops copilot (`POST /copilot/ask`, `make copilot-eval`) needs Anthropic credentials:
`ANTHROPIC_API_KEY` in `.env.local`, or `ant auth login`.

Every target is listed, with a one-line description, in the [Makefile](Makefile).

## Repository layout

```
data_ingestion/     download, checksum, schema validation, Bronze load
data_processing/    Spark Bronze → Silver → Gold, data-quality checks
ml/                 features, trainers, backtesting, model registry
streaming/          simulator, Spark Structured Streaming job, reconciliation
serving/            FastAPI app, forecaster, ETA, driver ranking
monitoring/         Prometheus exporter, live accuracy scoring, reports
dashboard/          Streamlit operations console (5 pages)
frontend/           React fleet console (Vite, MapLibre, deck.gl)
infrastructure/     Docker, Grafana, Prometheus, Neon configs
docs/               architecture and design documents
tests/unit/         unit tests
```

## Known limits

- The driver fleet is simulated. Real driver positions aren't published, so drivers stay where
  they drop off and idle supply builds up at the airports.
- During a 60× replay, API p99 latency is 0.5–1.2 s: the background recompute of all 263 zones
  holds Python's GIL for about half a second every 15 s. p95 stays under 65 ms at 100 req/s.
  The next step is to run the recompute in a separate process.
- The policy evaluation assumes every driver follows the advice, and its "stay" baseline is
  pessimistic (simulated drivers pile up at the airports): read its gains as an upper bound.

- The fleet console shows positions inferred from zones (a fixed point inside the zone, a
  straight line for a trip), not GPS, and the replay's drivers don't act on dispatch
  instructions.

## License

See [LICENSE](LICENSE).
