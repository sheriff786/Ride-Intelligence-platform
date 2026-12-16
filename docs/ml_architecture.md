# ML architecture: demand forecast and ETA

How the two models are built, every parameter they use, how they are tested, and how they
plug into the rest of the platform. Platform overview: [architecture.md](architecture.md).
All settings live in [`configs/ml.yaml`](../configs/ml.yaml); this page explains them.

| Model | Question it answers | Target | Used by |
|---|---|---|---|
| `demand_h1`, `demand_h4` | How many ride requests will each of the 263 NYC zones get in the 15-minute slot starting 15 min (h1) / 60 min (h4) from now? | `requests` per zone per slot | Forecast API, driver repositioning, dashboard heat map |
| `eta` | Once a rider asks for a ride from zone A to zone B, how long will the trip take? | `trip_duration_sec` (pickup → drop-off) | ETA API, dispatch, dashboard ETA accuracy |

## 1. End-to-end flow

```mermaid
flowchart TB
    subgraph LAKE["Data lake: Cloudflare R2 (Week 1)"]
        direction LR
        SLV[("Silver<br/>fact_rides<br/>60.3M trips")]
        GZD[("Gold<br/>zone_demand<br/>263 zones x 15 min")]
        GOD[("Gold<br/>od_aggregates<br/>zone pair x 15 min")]
        ZN[("Silver<br/>taxi_zones")]
    end
    WX[("Weather<br/>Open-Meteo hourly")]

    subgraph FEAT["Features: ml/features.py (one definition, batch + online)"]
        direction LR
        DF["Demand features<br/>lags, rolling, calendar,<br/>weather, zone, target enc."]
        EF["ETA features<br/>zones, distance, calendar,<br/>weather, zone-pair history"]
    end

    subgraph TRAIN["Training (Docker, this PC)"]
        direction LR
        DS["ml.eta_dataset<br/>Spark: 4% trip sample"]
        TD["ml.train_demand<br/>XGBoost vs LightGBM<br/>+ 3 baselines"]
        TE["ml.train_eta<br/>XGBoost<br/>+ 3 baselines"]
        BT["ml.backtest<br/>6 weekly folds"]
    end

    subgraph TRACK["Tracking + registry"]
        direction LR
        MLF["MLflow<br/>localhost:5000<br/>every run, params,<br/>metrics, model"]
        REG[("Neon meta.model_registry<br/>champion / challenger")]
        OBJ[("Neon Object Storage<br/>models/name/vN/")]
    end

    subgraph SERVE["Serving (Weeks 3-4)"]
        direction LR
        RED[("Redis<br/>live lags per zone")]
        API["FastAPI<br/>/forecast /eta"]
    end

    GZD --> DF
    ZN --> DF & EF
    WX --> DF & EF
    SLV --> DS --> EF
    GOD --> EF
    DF --> TD & BT
    EF --> TE
    TD & TE & BT --> MLF
    TD & TE -- "promotion rule" --> REG
    TD & TE -- "model files" --> OBJ
    REG -- "which version" --> API
    OBJ -- "load champion" --> API
    RED -- "same feature code" --> API
```

## 2. Data and splits

Q1 2025 (60.3M trips). Splits are by time, never shuffled, in New York local dates, so the
model is always tested on days after the ones it learned from.

| Window | Demand | ETA | Purpose |
|---|---|---|---|
| History | Jan 1-7 | Jan 1-31 | Demand: feeds the 1-week lag only. ETA: zone-pair travel-time history |
| Train | Jan 8 - Feb 28 | Feb 1-28 | Fit the model |
| Validation | Mar 1-15 | Mar 1-15 | Early stopping, choose XGBoost vs LightGBM |
| Test | Mar 16-31 (to 23:00) | Mar 16-31 (to 23:00) | Reported once; decides promotion |

The last hour of March is cut: requests made then were picked up in April, which is not loaded.

## 3. Demand model

**Grain:** one row per zone x 15-minute slot (`gold/zone_demand`, dense: zones with no
requests get 0). Target: ride requests in that slot, counted at `request_datetime`.

### Features (27 for each horizon)

| Group | Features | Why |
|---|---|---|
| Recent demand (lags) | `lag_H`, `lag_H+1`, `lag_H+3` | Strongest signal: demand now predicts demand soon |
| Seasonal lags | `lag_96` (same slot yesterday), `lag_672` (same slot last week) | Daily and weekly rhythm |
| Rolling | `roll_mean_4` (1 h), `roll_mean_16` (4 h), `roll_std_16`, `wk_trend` = `lag_H - lag_672` | Smooths noise; is this week above or below last week |
| Calendar | `hour`, `slot_of_day` (0-95), `dow` (Mon = 0), `is_weekend`, `is_holiday` (US + NY), `slot_sin`, `slot_cos` | Rush hours, weekends; sin/cos puts 23:45 next to 00:00 |
| Weather | `temperature_2m`, `precipitation`, `rain`, `snowfall`, `wind_speed_10m`, `weather_code` | Rain and snow change demand |
| Zone | `zone_id` (categorical, 263 values), `borough_code`, `is_airport` | Each zone has its own level |
| Target encoding | `zone_dow_slot_mean_train`, `zone_mean_train` | Typical demand for this zone, weekday and slot |

**Leakage rules** (tested in `tests/unit/test_ml_features.py`):
- every lag and rolling window ends at least H slots back (`assert min(lags) >= H`);
- target encodings come from training rows only; training rows get leave-one-out values;
- lags are shifted within a zone, never across zones.

### Parameters

| Parameter | XGBoost | LightGBM | Meaning |
|---|---|---|---|
| objective | `count:poisson` | `poisson` | Counts are non-negative and noisier when larger |
| trees (max) | 3000 | 3000 | Upper bound; early stopping picks the real number |
| early stopping | 100 rounds on val MAE | 100 rounds on val L1 | Stops when validation stops improving |
| learning rate | 0.05 | 0.05 | Step size per tree |
| tree size | `max_depth` 8 | `num_leaves` 127 | Interaction depth |
| min data per leaf | `min_child_weight` 20 | `min_child_samples` 50 | Guards against tiny, noisy leaves |
| row / column sampling | 0.8 / 0.8 | 0.8 / 0.8 | Randomness that reduces overfitting |
| L2 regularisation | 1.0 | 1.0 | Shrinks leaf values |
| categoricals | native (`max_cat_to_onehot` 1) | native | `zone_id` is a category, not a number |

Both are trained every run; the one with the lower validation MAE is kept.

### Baselines it must beat

| Baseline | Prediction |
|---|---|
| Last value | `lag_H`: demand H slots ago |
| Same slot last week | `lag_672` |
| Zone x weekday x slot mean | Average for this zone, weekday and slot over the training weeks |

## 4. ETA model

**Grain:** one row per trip, a 4% random sample of valid trips (1.52M rows; 60 s to 3 h).
Only what is known when the ride is requested is a feature: no actual duration, miles
driven, drop-off time or final fare.

### Features (28)

| Group | Features |
|---|---|
| Where | `pickup_zone_id`, `dropoff_zone_id` (categorical), boroughs, airport flags, `same_zone` |
| How far | `centroid_km`: straight-line km between zone centroids (PostGIS centroids from Week 1) |
| When | `hour`, `slot_of_day`, `dow`, `is_weekend`, `is_holiday`, `slot_sin`, `slot_cos` |
| Conditions | the six weather columns, `shared_request` |
| Zone-pair history | `od_trips`, `od_mean_duration`, `od_speed_kmh`, `od_hour_mean_duration` |

Zone-pair history is computed from **January** `gold/od_aggregates`, and the model trains
on **February** trips: a training trip never sees its own duration in a feature. Rare pairs
are shrunk toward the pickup zone's mean (`od_smoothing` 20 pseudo-trips). The history table
ships with the model (`od_history.parquet`) because the API needs it to build features.

### Parameters

| Parameter | Value | Meaning |
|---|---|---|
| objective | `reg:absoluteerror` | Optimises MAE in seconds directly; robust to very long trips |
| trees (max) / early stopping | 3000 / 100 on val MAE | |
| learning rate | 0.08 | |
| `max_depth` | 10 | Zone pair x hour interactions need depth |
| `min_child_weight` | 50 | |
| sampling, L2 | 0.8 / 0.8, 1.0 | |

Baselines: zone-pair mean, zone-pair x hour mean, and centroid distance at the city's
median speed.

## 5. Evaluation

| Metric | Meaning |
|---|---|
| **MAE** (main) | Average absolute error: requests per slot, or seconds per trip |
| WAPE | Total absolute error / total actual: MAE relative to volume |
| RMSE, p90 abs error | Sensitivity to large misses |
| Bias | Average over (+) or under (-) forecast |
| Slices | WAPE by hour of day, airport vs not, trip length (ETA) |
| Backtest | Re-train at 6 weekly cutoffs (Feb 15 → Mar 22), predict the next 7 days, compare with baselines |

<!-- RESULTS:START -->
## 6. Results (Q1 2025)

### Demand, 15 minutes ahead (`demand_h1`)

Test window Mar 16-31, 402,916 zone-slots. MAE in ride requests per zone per 15-min slot.

| Predictor | Test MAE | WAPE | RMSE | Bias |
|---|---:|---:|---:|---:|
| **Model: lightgbm** | **4.166** | 16.3% | 6.920 | +0.200 |
| Zone x weekday x slot mean | 5.102 | 20.0% | 8.929 | +1.197 |
| Last value (15 min ago) | 5.457 | 21.4% | 8.707 | +0.012 |
| Same slot last week | 5.909 | 23.1% | 10.319 | +0.646 |

- **+18.4% MAE vs the best baseline** (Zone x weekday x slot mean).
- Validation MAE by algorithm: xgboost 4.2193, lightgbm 4.2062; the lower one was kept.
- WAPE airport zones 19.0%, other zones 16.2%.
  Hardest hours (highest WAPE): 3:00 (26%), 4:00 (25%), 2:00 (23%), the quiet night hours.
- Top features (share of total gain): `zone_dow_slot_mean_train` 78%, `roll_mean_4` 14%, `lag_1` 7%, `lag_672` 0%, `zone_id` 0%, `lag_96` 0%.
- Registry: **v1, champion: first version, 18.4% better than baseline**.

### Demand, 60 minutes ahead (`demand_h4`)

Test window Mar 16-31, 402,916 zone-slots. MAE in ride requests per zone per 15-min slot.

| Predictor | Test MAE | WAPE | RMSE | Bias |
|---|---:|---:|---:|---:|
| **Model: lightgbm** | **4.416** | 17.3% | 7.669 | +0.246 |
| Zone x weekday x slot mean | 5.102 | 20.0% | 8.929 | +1.197 |
| Same slot last week | 5.909 | 23.1% | 10.319 | +0.646 |
| Last value (60 min ago) | 6.992 | 27.4% | 11.818 | +0.041 |

- **+13.4% MAE vs the best baseline** (Zone x weekday x slot mean).
- Validation MAE by algorithm: xgboost 4.4227, lightgbm 4.4074; the lower one was kept.
- WAPE airport zones 21.9%, other zones 17.1%.
  Hardest hours (highest WAPE): 3:00 (27%), 4:00 (26%), 2:00 (24%), the quiet night hours.
- Top features (share of total gain): `zone_dow_slot_mean_train` 80%, `lag_672` 13%, `lag_4` 3%, `lag_96` 2%, `roll_mean_4` 1%, `zone_id` 0%.
- Registry: **v1, champion: first version, 13.4% better than baseline**.

### ETA: trip duration (`eta`)

Test window Mar 16-31, 394,192 sampled trips (train 740,315, val 389,835).

| Predictor | Test MAE | WAPE | p90 abs error | Bias |
|---|---:|---:|---:|---:|
| **Model: xgboost** | **219 s (3.6 min)** | 19.7% | 456 s | -35 s |
| Zone-pair x hour mean | 249 s (4.2 min) | 22.5% | 515 s | -60 s |
| Zone-pair mean | 273 s (4.5 min) | 24.6% | 567 s | -64 s |
| Distance at city median speed | 510 s (8.5 min) | 45.9% | 1277 s | +207 s |

- **+12.2% MAE vs the best baseline** (Zone-pair x hour mean); MAPE 24.9%.
- WAPE by trip length: <10 min 34%, 10-20 min 19%, 20-40 min 16%, 40+ min 20%.
- Top features: `od_hour_mean_duration` 60%, `od_mean_duration` 20%, `centroid_km` 5%, `dropoff_zone_id` 4%, `pickup_zone_id` 4%, `slot_of_day` 2%.
- Registry: **v1, champion: first version, 12.2% better than baseline**.

### Backtest: demand, 6 weekly folds

Re-trained at each cutoff on all earlier data, then predicted the next 7 days. The backtest uses the XGBoost settings (fixed tree count, no early stopping on future data); the champions are LightGBM, which scored within 0.3% of XGBoost on validation.

**demand_h1** (500 trees): MAE 4.172 ± 0.083; beats the best baseline in **6 of 6** folds, mean gain +13.4%, worst fold +11.2%.

| Test week | Model MAE | Same slot last week | Zone x weekday x slot mean | Gain |
|---|---:|---:|---:|---:|
| 2025-02-15 .. 2025-02-22 | 4.306 | 6.674 | 5.109 | +15.7% |
| 2025-02-22 .. 2025-03-01 | 4.139 | 6.601 | 4.709 | +12.1% |
| 2025-03-01 .. 2025-03-08 | 4.247 | 5.837 | 4.785 | +11.2% |
| 2025-03-08 .. 2025-03-15 | 4.120 | 7.247 | 4.725 | +12.8% |
| 2025-03-15 .. 2025-03-22 | 4.163 | 6.016 | 4.832 | +13.8% |
| 2025-03-22 .. 2025-03-29 | 4.057 | 5.826 | 4.766 | +14.9% |

**demand_h4** (500 trees): MAE 4.367 ± 0.116; beats the best baseline in **6 of 6** folds, mean gain +9.4%, worst fold +6.8%.

| Test week | Model MAE | Same slot last week | Zone x weekday x slot mean | Gain |
|---|---:|---:|---:|---:|
| 2025-02-15 .. 2025-02-22 | 4.562 | 6.674 | 5.109 | +10.7% |
| 2025-02-22 .. 2025-03-01 | 4.317 | 6.601 | 4.709 | +8.3% |
| 2025-03-01 .. 2025-03-08 | 4.460 | 5.837 | 4.785 | +6.8% |
| 2025-03-08 .. 2025-03-15 | 4.276 | 7.247 | 4.725 | +9.5% |
| 2025-03-15 .. 2025-03-22 | 4.372 | 6.016 | 4.832 | +9.5% |
| 2025-03-22 .. 2025-03-29 | 4.215 | 5.826 | 4.766 | +11.6% |

<!-- RESULTS:END -->

## 7. Tracking, registry and promotion

```mermaid
flowchart LR
    RUN["Training run"] --> MLF["MLflow run<br/>params, metrics,<br/>result.json, model"]
    RUN --> DEC{"Promotion rule"}
    DEC -- "beats best baseline by >= 5%<br/>AND not worse than champion<br/>on the same test window" --> CH["stage = champion<br/>MLflow alias 'champion'"]
    DEC -- "otherwise" --> CL["stage = challenger<br/>reason stored in 'decision'"]
    CH --> OLD["previous champion<br/>stage = archived"]
    CH & CL --> FILES["Neon Object Storage<br/>models/name/vN/<br/>model + meta.json"]
```

- **MLflow** (`http://localhost:5000`, `make mlflow`): every run, its parameters, metrics,
  `result.json` (baselines, slices, feature importance) and the model. Experiments
  `demand-forecast` and `trip-eta`. Stored in `./mlruns` (SQLite + files, small).
- **Neon `meta.model_registry`**: the cloud source of truth for serving. One champion per
  model name (enforced by a unique index), version, algorithm, metrics, parameters,
  ordered feature list with categories, train window, artifact key, MLflow run id, and
  the promotion decision. `make models` lists it.
- **Neon Object Storage**: `models/<name>/v<N>/model.json|model.txt`, `meta.json`, and
  for ETA `od_history.parquet`, indexed in `meta.artifacts`.

## 8. Integration with the platform (Weeks 3-5)

**Serving path.** On start, the FastAPI service reads the champion row for each model from
`meta.model_registry`, downloads its files from Neon Object Storage and loads them. A new
champion is picked up on reload; nothing is hard-coded to a version.

**Training/serving parity.** `ml/features.py` is the only place features are defined. The
API calls the same functions:

| Feature input | Training (batch) | Serving (online) |
|---|---|---|
| Demand lags, rolling | `gold/zone_demand` history | Last 7 days of per-zone 15-min counts in Redis, written by Spark Structured Streaming from the Kafka ride-request topic |
| Calendar, holidays | `add_calendar` | `add_calendar` on the request time |
| Weather | Open-Meteo history | Open-Meteo current hour (cached) |
| Target encoding | `add_target_encoding` on the training rows | Same means, recomputed once at load time from the training rows of the model's feature table (`meta.json` → `feature_table` in R2) |
| Zone-pair history (ETA) | January OD aggregates | `od_history.parquet` shipped with the model |

**Endpoints (Week 4).** `GET /forecast?zone_id=&horizon=15|60` returns predicted requests;
`POST /eta {pickup_zone_id, dropoff_zone_id, request_time}` returns seconds. Both report
the model name and version used.

**Monitoring (Week 5).** Predictions and actuals are joined per slot or trip; rolling MAE
and bias per model go to Grafana, with an alert when MAE rises more than 20% above the
test MAE in the registry. Feature drift: weekly comparison of feature distributions with
the training table (`gold/features/...`).

**Retraining.** `make week2` rebuilds everything; when new months land, move the windows
in `configs/ml.yaml`. The promotion rule only replaces a champion if the new model is
better on the same test window, or clearly beats the baselines on a new one.

## 9. Free-tier footprint

| Where | What | Size |
|---|---|---|
| R2 (cap 9 GB) | `gold/features/demand_h1`, `demand_h4`, `eta_trips` | ~0.3 GB |
| Neon Postgres | `meta.model_registry` rows | < 1 MB |
| Neon Object Storage | model files per version | ~10-25 MB per model version |
| This PC | `./mlruns` (MLflow) | tens of MB |

## 10. Running it

```
make mlflow         # MLflow UI on http://localhost:5000
make eta-data       # Spark: ETA trip sample from Silver
make train-demand   # demand_h1 + demand_h4
make train-eta      # eta
make backtest       # 6-fold rolling backtest of the demand models
make models         # registry: champion / challenger per model
make ml-report      # results section + docs/ml_architecture.pdf
make week2          # all of the above
```

## 11. Code map: where each part of the ML pipeline lives

Project root: `E:\Sheriff_faang\full_end_to_end_project_implementation\Ride_Intelligence_Platform\Ride-Intelligence-platform`.
Paths below are relative to it.

### Pipeline steps, in run order

| Step | Command | File | Entry point | Reads | Writes |
|---|---|---|---|---|---|
| 1. ETA trip sample (Spark) | `make eta-data` | `ml/eta_dataset.py` | `main()` line 26 | R2 `silver/rides` | R2 `gold/features/eta_trips/` |
| 2. Demand features + training | `make train-demand` | `ml/train_demand.py` | `train_horizon()` line 38 | R2 `gold/zone_demand`, `silver/taxi_zones`, weather CSV | R2 `gold/features/demand_h{1,4}/`, MLflow, Neon registry + storage, `reports/ml/demand_h*.json` |
| 3. ETA features + training | `make train-eta` | `ml/train_eta.py` | `main()` line 28 | R2 `gold/od_aggregates` (Jan), `eta_trips`, zones, weather | MLflow, Neon registry + storage, `reports/ml/eta.json` |
| 4. Backtest | `make backtest` | `ml/backtest.py` | `run()` line 25 | R2 `gold/zone_demand` | MLflow, `reports/ml/backtest_demand_h*.json` |
| 5. Registry listing | `make models` | `ml/registry.py` | `main()` line 76 | Neon `meta.model_registry` | console |
| 6. Results + PDF | `make ml-report` | `ml/report.py` | `main()` | `reports/ml/*.json` | `docs/ml_architecture.md` section 6, `docs/ml_architecture.pdf` |

### Building blocks

| File | What is in it | Key functions (line) |
|---|---|---|
| `ml/features.py` | **All feature definitions**, shared by training and (Week 4) serving; leakage rules | `build_demand_features` 90, `demand_lags` 83, `add_target_encoding` 125, `assign_split` 115, `add_calendar` 40, `add_weather` 67, `od_history` 159, `build_eta_features` 183, `demand_feature_columns` 143, `eta_feature_columns` 202 |
| `ml/trainers.py` | Fit XGBoost / LightGBM, feature importance, save model + `meta.json`, MLflow helpers | `fit_xgboost` 24, `fit_lightgbm` 34, `importance` 49, `save` 59, `mlflow_run` 82, `log_model` 92 |
| `ml/metrics.py` | MAE, RMSE, WAPE, bias, p90; WAPE by slice; gain vs baseline | `regression` 8, `wape_by` 23, `gain` 28 |
| `ml/registry.py` | Promotion rule and Neon serving registry | `decide` 34, `register` 50, `champion` 24 |
| `ml/io.py` | Read / write lake Parquet from pandas, with the 9 GB storage cap | `read_parquet` 18, `write_parquet` 40 |
| `ml/report.py` | Writes section 6 (results) of this document from `reports/ml/*.json` and rebuilds the PDF | `build` , `main` |

### Configuration, infrastructure, tests, outputs

| File | Purpose |
|---|---|
| `configs/ml.yaml` | Every parameter on this page: splits, lags, hyper-parameters, backtest cutoffs, promotion rule |
| `infrastructure/neon/schema.sql` | `meta.model_registry` table (end of file) |
| `infrastructure/docker/pipeline.Dockerfile`, `requirements-ml.txt` | ML libraries in the pipeline image (xgboost, lightgbm, scikit-learn, mlflow, holidays) |
| `docker-compose.yml` | `mlflow` service (UI on port 5000) and `MLFLOW_TRACKING_URI` for jobs |
| `Makefile` | `mlflow`, `eta-data`, `train-demand`, `train-eta`, `backtest`, `models`, `week2` |
| `tests/unit/test_ml_features.py` | Leakage tests: lags >= horizon, target encoding train-only + leave-one-out, zone-pair smoothing, metrics |
| `reports/ml/*.json` | Results of the latest runs (metrics, baselines, slices, importance, registry decision) |
| `mlruns/` | MLflow database and run artifacts (local, git-ignored) |
| `research/02_features.ipynb`, `research/03_demand_model.ipynb` | The original prototypes this pipeline was built from |
| `docs/ml_architecture.md` / `docs/ml_architecture.pdf` | This document |

## Known limits

- One quarter of data: no summer, no year-over-year seasonality. More months improve the
  weekly and holiday effects most.
- ETA uses zone centroids, not a road route; a routing distance would replace `centroid_km`.
- Weather at serving time is the current observation, not a forecast; for the 60-minute
  horizon a forecast feed would be more correct.
