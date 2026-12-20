# Week 1 batch pipeline. Every job runs in the pipeline container (Spark + Java inside).
DC  := docker compose
RUN := $(DC) run --rm pipeline

.PHONY: up build init ingest zones silver gold dq-report storage storage-cleanup week1 mlflow eta-data train-demand train-eta backtest models ml-report week2 stream-up topics replay-data redis-bootstrap stream simulate simulate-fast monitor reconcile week3 api api-logs api-smoke week4 monitoring exporter-logs eta-eval dashboard monitoring-report week5 integration loadtest loadtest-capacity uncertainty policy-eval copilot-eval week6 eta-delay console console-dev console-build test down

up:          ## start the S3-compatible lake (SeaweedFS)
	$(DC) up -d lake

build:       ## build the pipeline image
	$(DC) --profile jobs build pipeline

init: up     ## create the lake bucket and the Neon schema
	$(RUN) python -m common.lake init
	$(RUN) python -m common.neon init

ingest:      ## land HVFHV months in Bronze (idempotent)
	$(RUN) python -m data_ingestion.ingest

zones:       ## taxi zones -> Neon geo.dim_taxi_zone + lake
	$(RUN) python -m data_ingestion.taxi_zone_loader --lake

silver:      ## Bronze -> Silver fact_rides + DQ checks
	$(RUN) python -m data_processing.spark.bronze_to_silver

gold:        ## Silver -> Gold zone demand + OD aggregates
	$(RUN) python -m data_processing.spark.silver_to_gold

dq-report:   ## reports/data_quality_report.md, also published to Neon
	$(RUN) python -m data_processing.spark.data_quality report

storage:     ## lake usage per folder against the LAKE_MAX_GB cap (default 9 GB)
	$(RUN) python -m common.storage_budget

storage-cleanup: ## abort unfinished uploads, delete Spark staging leftovers
	$(RUN) python -m common.storage_budget cleanup

week1: init ingest zones silver gold dq-report storage

# ---- Week 2: ML (settings in configs/ml.yaml, design in docs/ml_architecture.md)
mlflow:      ## MLflow tracking UI on http://localhost:5000
	$(DC) up -d mlflow

eta-data:    ## Silver -> 4% sample of request-time trip rows for the ETA model
	$(RUN) python -m ml.eta_dataset

train-demand: mlflow ## demand forecast, 15 and 60 min ahead (XGBoost vs LightGBM)
	$(RUN) python -m ml.train_demand

train-eta: mlflow    ## trip-duration model (XGBoost)
	$(RUN) python -m ml.train_eta

backtest: mlflow     ## rolling-origin backtest of the demand model, 6 weekly folds
	$(RUN) python -m ml.backtest

models:      ## serving registry in Neon: versions, stage, test MAE
	$(RUN) python -m ml.registry

ml-report:   ## results section of docs/ml_architecture.md + PDF (runs on the host: needs Edge/Chrome)
	.ride/Scripts/python.exe -m ml.report

week2: eta-data train-demand train-eta backtest models storage

# ---- Week 3: real-time path (settings in configs/streaming.yaml, design in docs/streaming_architecture.md)
stream-up:   ## start Kafka + Redis
	$(DC) up -d kafka redis

topics: stream-up ## create the Kafka topics (RESET=1 empties them)
	$(RUN) python -m streaming.topics $(if $(RESET),--reset,)

replay-data: ## Silver -> gold/replay/date=<day>/ for the simulator
	$(RUN) python -m streaming.prepare_replay

redis-bootstrap: ## 8 days of 15-min demand history -> Redis (clears live state)
	$(RUN) python -m streaming.bootstrap_redis --reset

stream:      ## Spark Structured Streaming: Kafka -> Redis (Ctrl+C to stop)
	$(RUN) python -m streaming.spark.zone_stream

simulate:    ## replay the day at 60x (one hour per minute)
	$(RUN) python -m streaming.simulator

simulate-fast: ## replay the day as fast as possible
	$(RUN) python -m streaming.simulator --speed 0

monitor:     ## live table of zones from Redis
	$(RUN) python -m streaming.monitor

reconcile:   ## check Redis against what the simulator sent and against Gold
	$(RUN) python -m streaming.reconcile

week3: stream-up topics replay-data redis-bootstrap ## then run `make stream` and `make simulate` in two terminals

# ---- Week 4: serving (settings in configs/serving.yaml, design in docs/serving_architecture.md)
api:         ## start the API on http://localhost:8000 (docs at /docs)
	$(DC) up -d api

api-logs:    ## follow the API logs
	$(DC) logs -f api

api-smoke:   ## call every endpoint once and check the answers
	$(RUN) python -m serving.smoke

week4: stream-up api api-smoke

# ---- Week 5: monitoring + dashboard (design in docs/monitoring_architecture.md). All free, self-hosted.
monitoring:  ## Prometheus :9090, Grafana :3000, platform exporter :9100
	$(DC) up -d exporter prometheus grafana

exporter-logs: ## follow the exporter (forecast scoring)
	$(DC) logs -f exporter

eta-eval:    ## score 5,000 held-out test trips through the ETA serving path (dashboard ETA page)
	$(DC) exec api python -m monitoring.eta_eval

monitoring-report: ## write the live-run results into docs/monitoring_architecture.md
	$(DC) exec dashboard python -m monitoring.report

dashboard:   ## operations console on http://localhost:8501
	$(DC) up -d dashboard

week5: api monitoring eta-eval dashboard ## then replay (`make stream` + `make simulate`) to see live accuracy

# ---- Week 6: hardening + ML depth (docs/week6_hardening.md)
integration: stream-up ## Kafka -> Spark -> Redis end to end, isolated (it-* topics, Redis db 15)
	$(RUN) python -m pytest -m integration tests/integration -q

loadtest:    ## open-loop latency at 50 req/s while the clock moves a slot every 15 s; fails if p95 > 100 ms
	$(RUN) python -m serving.loadtest --rate 50 --duration 60 --label ci_open_50rps --max-p95-ms 100

loadtest-capacity: ## closed loop, 16 clients: requests/s at saturation
	$(RUN) python -m serving.loadtest --concurrency 16 --duration 60 --label capacity_c16

uncertainty: ## conformal 80%/90% prediction intervals for the demand models (reports/ml/uncertainty_*.json)
	$(RUN) python -m ml.uncertainty

policy-eval: ## replay a day under each repositioning policy: unserved rides (reports/ml/policy_eval.json)
	$(RUN) python -m ml.policy_eval --drivers 16000 20000 24000

copilot-eval: ## LLM ops copilot eval against the live API (needs Anthropic credentials; costs a few cents)
	$(DC) exec api python -m serving.copilot_eval --api http://localhost:8000

week6: test integration api loadtest uncertainty policy-eval

# ---- Fleet console: React + MapLibre + deck.gl (frontend/, design in docs/fleet_console.md)
eta-delay:   ## calibrate the console's "delayed" rule on held-out ETA trips (reports/ml/eta_delay_rule.json)
	$(RUN) python -m ml.eta_delay

console:     ## fleet console in Docker on http://localhost:4173 (needs the API; replay for live data)
	$(DC) up -d fleet-console

console-dev: ## fleet console with hot reload on http://localhost:5173 (needs Node 20+ on the host)
	cd frontend && npm install && npm run dev

console-build: ## type-check, lint and build the console (frontend/dist)
	cd frontend && npm ci && npm run lint && npm run build

test:        ## unit tests (local Spark, no lake needed)
	$(RUN) python -m pytest

down:
	$(DC) down
