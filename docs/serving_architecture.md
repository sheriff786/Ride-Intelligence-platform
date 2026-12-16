# Serving architecture: the Ride Intelligence API

Week 4 of the Ride Intelligence Platform: a FastAPI gateway that serves the champion
models (Week 2) on live features from Redis (Week 3), and turns forecasts plus live driver
supply into repositioning advice. Platform overview: [architecture.md](architecture.md).
Settings: [`configs/serving.yaml`](../configs/serving.yaml). Interactive API docs while it
runs: http://localhost:8000/docs.

## 1. Flow

```mermaid
flowchart TB
    subgraph NEON["Neon (cloud)"]
        direction LR
        REG[("meta.model_registry<br/>champion per model")]
        OBJ[("Object Storage<br/>models/name/vN/")]
    end
    subgraph R2["Cloudflare R2"]
        FT[("gold/features/demand_h*<br/>training rows")]
    end
    subgraph LIVE["Redis (Week 3 stream)"]
        direction LR
        DEM[("demand:zone<br/>8 days of 15-min counts")]
        SUP[("drivers:available:zone<br/>driver:id, live:zone")]
        CLK[("stream:stats<br/>serving clock")]
    end

    subgraph API["FastAPI (serving/api.py), port 8000"]
        direction TB
        MS["model_store<br/>download + load champions,<br/>target encoding, OD history"]
        OF["online_features<br/>Redis -> same table as Gold -><br/>ml.features (training code)"]
        FC["forecaster<br/>all 263 zones per slot, cached"]
        ETA["eta<br/>trip duration"]
        RK["ranking<br/>shortfall = forecast - free drivers"]
        EP["/forecast  /eta  /zones/id/live<br/>/drivers/id/recommendation  /rebalance<br/>/health  /models  /admin/reload"]
    end

    REG --> MS
    OBJ --> MS
    FT --> MS
    DEM --> OF
    CLK --> OF
    MS --> FC & ETA
    OF --> FC
    FC --> RK
    SUP --> RK
    FC & ETA & RK --> EP
```

## 2. Endpoints

| Method | Path | Answer | Typical latency |
|---|---|---|---|
| GET | `/forecast/{zone_id}?horizon=15\|60` | Requests expected in the zone in the slot 15 / 60 min ahead, with last slot's actual, same slot last week, typical value | 2-5 ms (first call per slot ~0.5 s) |
| GET | `/forecast?horizon=15&top=20` | Busiest zones and the city total | 5 ms |
| POST | `/eta` `{pickup_zone_id, dropoff_zone_id, request_time?, shared_request?}` | Trip duration in seconds and minutes, with the zone-pair historical mean | ~40 ms |
| GET | `/zones/{zone_id}/live` | Requests this and last slot, free drivers, demand/supply ratio, both forecasts | 5 ms |
| GET | `/drivers/{driver_id}/recommendation` | For an idle driver: the best 3 zones to move to, with travel minutes and shortfall | 10 ms |
| GET | `/rebalance?n=10` | Most under- and over-supplied zones, total shortfall and idle surplus | 8 ms |
| GET | `/health`, `/models` | Redis + models ready, serving clock; champion versions and test MAE | 1-3 ms |
| POST | `/admin/reload` | Reload champions after a new promotion (`x-api-key` = `STATUS_API_KEY`) | seconds |

Every forecast response names `model`, `version`, `based_on_slot_local` (newest data used)
and `target_slot_local`; every response has an `X-Process-Time-ms` header.

## 3. How a forecast is made

1. **Clock.** "Now" is the newest event the stream has seen (`stream:stats.last_event_ms`),
   so a historical replay behaves like live traffic (`clock.source: wall` for a real
   deployment). The last complete 15-min slot `L` is the newest data used.
2. **History.** For target slot `T = L + H`, Redis `demand:{zone}` is read back to `T - 672`
   (one week) for all 263 zones and turned into the same dense zone x slot table as
   `gold/zone_demand` (missing slot = 0). Slots after `L` get placeholders.
3. **Features.** `ml.features.build_demand_features` (the training function) computes the
   lags, rolling means, calendar, weather and zone columns. Placeholders are never used for
   row `T`: every lag ends at `L` or earlier. Target encodings come from the champion's own
   training rows (`gold/features/demand_h*`), exactly the values the model saw for test rows.
4. **Predict** all zones in one call with the champion (LightGBM), clip at 0, cache by
   `(model, version, L)`. Later requests in the same slot are lookups.

**Parity test** (`tests/unit/test_serving.py`): the same history put in a fake Redis and in
the batch feature builder gives identical features for both horizons.

## 4. Driver repositioning (`serving/ranking.py`)

| Step | Rule |
|---|---|
| Balance per zone | `shortfall = max(forecast_15min - free_drivers, 0)`, `surplus = max(free_drivers - forecast_15min, 0)` |
| Candidates for a driver | The 15 nearest zones by centroid distance, own zone included |
| Score | `shortfall / (1 + travel_minutes / 10)`, travel at 18 km/h city speed |
| Answer | Top 3 zones with score > 0; if none, "stay" |

| Parameter (`ranking`) | Value |
|---|---|
| `candidate_zones` | 15 |
| `horizon_minutes` | 15 |
| `travel_speed_kmh` | 18 |
| `travel_penalty_minutes` | 10 |
| `top_k` | 3 |

## 5. Results: Monday 17 March 2025, 08:45 New York time (replay)

### Smoke test (`make api-smoke`): 11 / 11 checks passed

| Call | Status | Server time |
|---|---|---|
| `GET /health`, `GET /models` | 200 | 1-2 ms |
| `GET /forecast/161?horizon=15` (first in slot: all 263 zones) | 200 | 495 ms |
| `GET /forecast/236?horizon=15` (cached) | 200 | 2 ms |
| `GET /forecast?horizon=15&top=10` | 200 | 4 ms |
| `POST /eta` Midtown Center → JFK | 200 | 39 ms |
| `GET /zones/161/live` | 200 | 5 ms |
| `GET /drivers/D13975/recommendation` | 200 | 10 ms |
| `GET /rebalance?n=5` | 200 | 8 ms |
| `GET /forecast/161?horizon=30` | 400 (rejected, as intended) | |

### Live forecasts vs what happened

| Forecast | Made with data up to | City total forecast | City total actual | MAE per zone |
|---|---|---:|---:|---:|
| 15 min ahead, slot 08:45 | 08:30-08:45 slot | 9,257 | 9,540 | 4.95 |
| 60 min ahead, slot 09:30 | 08:30-08:45 slot | 8,073 | 8,388 | 4.88 |

| Zone | 15-min forecast | Actual |
|---|---:|---:|
| 138 LaGuardia Airport | 152.6 | 206 |
| 76 East New York | 128.7 | 127 |
| 61 Crown Heights North | 103.1 | 103 |
| 42 Central Harlem North | 91.9 | 106 |
| 7 Astoria | 94.3 | 100 |

Rush-hour slots are busier than the average test slot, so the MAE is a little above the
test MAE (4.17); the city total is within 3%.

### Examples

- **ETA** Midtown Center → JFK at 08:45 on a Monday: 59.8 min (zone-pair history: 49.6 min).
- **Repositioning**: driver D13975, idle at LaGuardia Airport (3,321 free drivers there):
  go to Jackson Heights (7 min, short 69), Steinway (9 min, short 48) or Astoria
  (14 min, short 90).

## 6. Code map

Project root: `E:\Sheriff_faang\full_end_to_end_project_implementation\Ride_Intelligence_Platform\Ride-Intelligence-platform`.

| File | What it does | Key functions |
|---|---|---|
| `configs/serving.yaml` | Model names per horizon, cache folder, clock source, ranking weights | |
| `serving/model_store.py` | Champion lookup in Neon, download from Object Storage (cached), load LightGBM / XGBoost, rebuild target encoding, load OD history | `load`, `load_all`, `LoadedModel.predict` |
| `serving/online_features.py` | Serving clock, Redis history → Gold-shaped table → `ml.features` | `now_ms`, `last_complete_slot`, `history_grid`, `demand_rows`, `eta_rows` |
| `serving/forecaster.py` | All-zone prediction per slot, cached by model version and slot | `Forecaster.for_slot`, `Forecaster.zone` |
| `serving/eta.py` | Trip-duration answers with historical comparison | `predict` |
| `serving/ranking.py` | Shortfall / surplus and repositioning scores (pure functions) | `zone_balance`, `recommend`, `hotspots` |
| `serving/api.py` | FastAPI app, endpoints, timing header, admin reload | `lifespan`, endpoint functions |
| `serving/smoke.py` | Calls every endpoint of the running API with sanity checks | `main` |
| `tests/unit/test_serving.py` | Feature parity, slot clock, cache, repositioning rule | |
| `requirements-serving.txt` | FastAPI, Uvicorn, httpx | |
| `docker-compose.yml` | `api` service, port 8000, 1.5 GB cap, health check | |

## 7. Running it

```
make stream-up      # Kafka + Redis (Week 3)
make api            # API on http://localhost:8000  (Swagger UI: /docs)
make api-smoke      # every endpoint once, with checks
make api-logs       # follow the logs
```

With a replay running (`make stream` + `make simulate`) the clock moves forward and
forecasts refresh every 15 simulated minutes.

## Known limits

- Weather comes from the historical Open-Meteo file; a live deployment needs a forecast feed.
- Travel time for repositioning is straight-line distance at a fixed speed.
- Recommendations are per driver; a fleet-wide plan (so that many drivers are not all sent
  to the same zone) is a next step: subtract already-sent drivers from the shortfall.
- `/admin/reload` reloads in-process; several API replicas would each need the call.
