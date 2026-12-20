# Ride Intelligence Platform: architecture overview

A ride-hailing marketplace intelligence platform built on NYC TLC High Volume For-Hire
Vehicle (HVFHV) trip records and a simulated real-time dispatch environment. It forecasts
zone-level demand, predicts trip duration, tracks supply against demand, and recommends
where idle drivers should go.

The TLC data is historical, not a live driver feed. The platform therefore has two paths:

1. **Offline (batch) path:** process historical rides into a Bronze/Silver/Gold data lake,
   build training datasets, and train models.
2. **Online (real-time) path:** stream simulated ride and driver events through Kafka,
   keep zone-level demand and supply current, serve predictions, and show the marketplace
   on a dashboard.

Interactive version of the diagram (whiteboard, drawn before the lake moved to R2):
https://claude.ai/artifact/XydepF6jAApVAXrwtDBH2J

ML design (features, parameters, training, serving): [ml_architecture.md](ml_architecture.md)
Real-time design (simulator, Kafka, Spark Structured Streaming, Redis): [streaming_architecture.md](streaming_architecture.md)
Serving design (FastAPI, live forecasts, ETA, driver repositioning): [serving_architecture.md](serving_architecture.md)
Monitoring and dashboard design (Prometheus, Grafana, live model accuracy, 5-page console): [monitoring_architecture.md](monitoring_architecture.md)

## Flow diagram

Status as of 16 December 2026. Green: working and tested. Orange: blocked. Dashed outline:
planned (Week 6).

```mermaid
flowchart LR
    subgraph BATCH["Batch path (offline): historical rides → data lake → models"]
        direction LR
        SRC[("NYC TLC HVFHV<br/>Q1 2025<br/>60.3M trips")]
        ING["Ingestion<br/>checksum, schema check,<br/>manifest"]
        BRZ["Bronze<br/>raw Parquet<br/>(kept on this PC)"]
        SLV["Silver (R2)<br/>fact_rides: clean, UTC,<br/>DQ flags (PySpark)"]
        GLD["Gold (R2)<br/>15-min zone demand,<br/>OD aggregates"]
        DM["Features + training<br/>XGBoost / LightGBM<br/>backtests"]
        MLF["MLflow + Neon registry<br/>demand h1/h4 + ETA"]
        SRC --> ING --> BRZ --> SLV --> GLD --> DM -.-> MLF
    end

    subgraph NEON["Neon cloud: metadata, model artifacts, status (a few MB)"]
        direction LR
        API["Status API<br/>Neon Function, API key"]
        PG[("Neon Postgres + PostGIS<br/>ingest manifest · DQ metrics<br/>265 taxi zones · artifact index")]
        AIG["AI Gateway<br/>needs credits"]
        OBJ["Object Storage<br/>model artifacts, 43 MB"]
        RT["Realtime<br/>live queries on Postgres"]
        PG --> API
        PG --> RT
    end

    subgraph STREAM["Real-time path: simulated marketplace + monitoring (Weeks 3–5 done)"]
        direction LR
        SIM["Simulator<br/>real requests (Mar 17)<br/>+ 20,000 simulated drivers"]
        KAF[["Kafka<br/>ride, driver,<br/>dead-letter topics"]]
        SSS["Spark Structured Streaming<br/>15-min windows per zone,<br/>free drivers, demand/supply"]
        RED[("Redis<br/>online features,<br/>8 days of lags")]
        FAP["FastAPI :8000<br/>forecast, ETA, live zones,<br/>driver repositioning"]
        DSH["Operations console :8501<br/>Streamlit + PyDeck zone maps,<br/>5 pages"]
        EXP["Exporter :9100<br/>live model accuracy,<br/>stream + market metrics"]
        PRM[("Prometheus :9090<br/>7 alert rules")]
        GRF["Grafana :3000<br/>platform health"]
        SIM --> KAF --> SSS --> RED --> FAP --> DSH
        RED --> EXP
        FAP --> PRM
        EXP --> PRM --> GRF
        PRM --> DSH
    end

    ING -- "manifest" --> PG
    SLV -- "DQ metrics" --> PG
    DM -- "artifacts" --> OBJ
    OBJ -- "loads champions" --> FAP
    SLV -- "zone polygons" --> DSH

    classDef done fill:#d9f2d9,stroke:#2e7d32,color:#1b1b1b
    classDef blocked fill:#ffe0b2,stroke:#e65100,color:#1b1b1b
    classDef planned fill:#ffffff,stroke:#555555,stroke-dasharray:5 4,color:#1b1b1b
    class SRC,ING,BRZ,SLV,GLD,DM,MLF,API,PG,OBJ,RT,SIM,KAF,SSS,RED,FAP,DSH,EXP,PRM,GRF done
    class AIG blocked
```

## Layers

| Layer | Components | Responsibility |
|---|---|---|
| Data sources | NYC TLC HVFHV Parquet, taxi zone lookup and shapes, Open-Meteo weather | Historical rides, zone geography, weather features |
| Ingestion | Python (`data_ingestion/`) | Download, sha256 checksum, schema validation, idempotent load into Bronze, manifest row in Neon |
| Data lake | Cloudflare R2 (S3 API), Bronze / Silver / Gold Parquet | Bronze keeps the source files unchanged. Silver is the canonical `fact_rides` table: UTC timestamps, deterministic `ride_id`, data-quality flags. Gold holds aggregates and ML-ready tables. |
| Processing | PySpark batch, later Spark Structured Streaming | Bronze → Silver → Gold transforms, data-quality metrics, streaming zone aggregates |
| ML | XGBoost / LightGBM, MLflow | Demand forecasting (15/30/60 min), trip-duration (ETA) prediction, experiment tracking |
| Metadata and artifacts | Neon Postgres + PostGIS, Neon Object Storage | Ingest manifest, DQ metrics, taxi zones with polygons, model files |
| Streaming | Simulator → Kafka → Spark Structured Streaming → Redis | Live zone demand, driver supply, demand/supply ratio |
| Serving | FastAPI, Neon Function (`status`) | Forecast, ETA and dispatch endpoints; pipeline status |
| Visualization | Streamlit + PyDeck, Neon Realtime | Zone map, forecasts, ETA accuracy, driver operations, live pipeline status |

## Where data lives

The Neon Free plan has roughly 0.5–1 GB of storage. Q1 2025 alone is 1.4 GB of raw Parquet,
so ride-level data never goes to Neon.

| Store | Holds | Size today |
|---|---|---|
| Cloudflare R2 bucket `rideplatform` | Silver, Gold, DQ reports (Parquet / JSON) | 3.91 GB of a 9 GB cap |
| This PC (`data/raw/`) | Bronze: raw TLC files, re-downloadable | 1.45 GB |
| Neon Postgres | `meta.ingest_manifest`, `meta.dq_metrics`, `meta.artifacts`, `geo.dim_taxi_zone` | 17 MB |
| Neon Object Storage (`artifacts` bucket) | Model files and reports, indexed in `meta.artifacts` | 43 MB |

**Staying on the R2 free tier (10 GB).** `common/storage_budget.py` caps the lake at
`LAKE_MAX_GB` (9 GB). Every job that writes calls `reserve()` first and refuses to start if
the write could take the bucket past the cap; an overwrite counts the old and new copy at
the same time. `make storage` shows usage, `make storage-cleanup` removes unfinished
uploads and Spark staging leftovers. Bronze is not uploaded (`LAKE_BRONZE_REMOTE=0`).

The lake client and the Neon storage client use separate credentials. `.env.local` holds
the Neon `AWS_*` variables, and the lake reads its own `LAKE_S3_*` variables, so lake
traffic never reaches Neon by accident.

## Neon services

| Service | Use | How to check it |
|---|---|---|
| Postgres | Pipeline metadata and taxi zones, via `psycopg` (`common/neon.py`). Pooled `DATABASE_URL` for queries; direct `DATABASE_URL_UNPOOLED` for schema changes. | `python -m common.neon check` |
| Object Storage | Model artifacts, uploaded with `boto3` using path-style addressing | `python -m common.neon publish-models` |
| Functions | `status` (`functions/status/index.ts`): `GET /health` with no auth; `GET /` returns pipeline status and needs the `x-api-key` header | `npm run dev`, then call `localhost:8787` |
| Realtime | Live queries on `meta.*` for the dashboard | `npm run smoke:realtime` |
| AI Gateway | Provisioned. Model calls return 403 until AI Gateway credits are added. | none |

## Key design decisions

- **Demand uses `request_datetime`**, the moment a passenger asked for a ride, not pickup
  time. Gold demand counts every request with a known pickup zone; the ETA datasets use
  only rows that pass all data-quality checks.
- **Timestamps are stored in UTC.** TLC timestamps are naive New York local time. Silver
  converts them to UTC, and Gold adds local-time columns for hour-of-day and day-of-week
  features. This keeps 15-minute slots regular across daylight-saving changes.
- **Rows are flagged, not dropped.** Silver keeps every source row, with `dq_issues` and
  `is_valid` columns. Each downstream table chooses its own filter.
- **Drop-off zone 265 ("Outside of NYC") is valid.** About 4% of trips end outside NYC. Only
  pickup zones 264 and 265 are treated as invalid, because demand can't be assigned to them.
- **Ingestion is idempotent.** Re-running a month whose sha256 matches the manifest does
  nothing. A file the TLC republishes gets a new version.
- **No leakage in ETA features.** Actual trip time, drop-off time, completed mileage and
  final fare are never request-time inputs.

## Repository layout

```
common/              config, lake client, storage budget, Spark session, Neon clients
configs/             data_sources.yaml, spark.yaml, ml.yaml
data_ingestion/      downloads, schema check, manifest, HVFHV ingestion, taxi zones
data_processing/     Spark Bronze → Silver → Gold, data-quality checks and report
ml/                  feature tables, demand + ETA training, backtests, registry
streaming/           simulator, Kafka topics, Spark Structured Streaming job, Redis store
serving/             FastAPI app, model store, online features, forecaster, ETA, repositioning
reports/             data_quality_report.md, model reports
tests/               unit tests (Spark local mode)
infrastructure/      Dockerfiles, Neon schema.sql
docker-compose.yml   pipeline container, MLflow, Kafka, Redis, API, local lake fallback
functions/status/    Neon Function: pipeline status API
infrastructure/neon/ schema.sql for the meta and geo schemas
scripts/neon/        realtime smoke test
research/            exploration, feature and demand-model notebooks
models/              trained demand models (also in Neon Object Storage)
docs/                this file
neon.ts              Neon services: functions, buckets, Realtime, AI Gateway
```

## Roadmap

| Week | Deliverable | Status |
|---|---|---|
| 1 | Data lake: ingestion, Bronze → Silver → Gold, data-quality report | ✅ Done. Q1 2025 in R2, 9/9 DQ partitions pass ([report](../reports/data_quality_report.md)) |
| 2 | Lag and rolling features, demand and ETA models, MLflow, backtesting | ✅ Done. demand_h1 +18.4%, demand_h4 +13.4%, ETA +12.2% vs baselines; 6/6 backtest folds win ([ML design](ml_architecture.md)) |
| 3 | Kafka, event simulator, Spark Structured Streaming, Redis | ✅ Done. Full-day replay: 23,134/23,134 zone-slots equal batch Gold; 9,307/9,307 bad events dead-lettered ([streaming design](streaming_architecture.md)) |
| 4 | FastAPI gateway, forecast and ETA endpoints, driver ranking | ✅ Done. 11/11 smoke checks; cached forecast 2-5 ms, ETA ~40 ms; live 08:45 city total within 3% ([serving design](serving_architecture.md)) |
| 5 | Dashboard, Grafana, model and data monitoring | ✅ Done. 5-page console on TLC zone polygons; Prometheus + Grafana (25 panels, 7 alerts); live MAE scored per slot vs test MAE ([monitoring design](monitoring_architecture.md)) |
| 6 | Hardening: integration tests, latency checks; prediction intervals, explanations, policy evaluation, ops copilot | ✅ Done. Integration test passes; p95 at 50 req/s 2,615 → 49 ms; conformal intervals 79.7% / 89.9% coverage; unserved 14.1% → 2.25% in replay ([Week 6](week6_hardening.md)) |
