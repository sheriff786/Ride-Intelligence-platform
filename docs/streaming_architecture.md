# Real-time architecture: simulator → Kafka → Spark Structured Streaming → Redis

Week 3 of the Ride Intelligence Platform. The batch path (Weeks 1-2) learns from history;
this path keeps the marketplace's **current** state: ride requests per zone per 15 minutes,
free drivers per zone, and the demand/supply ratio, in Redis, where the Week 4 API reads
them to make live forecasts. Platform overview: [architecture.md](architecture.md).
ML models it feeds: [ml_architecture.md](ml_architecture.md). All settings:
[`configs/streaming.yaml`](../configs/streaming.yaml).

## 1. Flow

```mermaid
flowchart TB
    subgraph SRC["Source (R2)"]
        direction LR
        RP[("gold/replay/date=2025-03-17<br/>592,769 real requests")]
        GZ[("gold/zone_demand<br/>8 days before the replay")]
    end

    subgraph SIM["streaming.simulator"]
        direction LR
        DEM["Demand: real requests<br/>at their original times"]
        FLT["Supply: 20,000 simulated drivers<br/>nearest-zone matching"]
        BAD["0.5% broken events<br/>(dead-letter test)"]
    end

    subgraph KAF["Kafka (KRaft, 1 broker)"]
        direction LR
        T1[["ride-requests<br/>3 partitions, key = zone"]]
        T2[["driver-status<br/>3 partitions, key = driver"]]
        T3[["dead-letter<br/>reason + payload"]]
    end

    subgraph SPK["streaming.spark.zone_stream (Structured Streaming)"]
        direction LR
        VAL["Parse + validate<br/>same rules as streaming/events.py"]
        Q1["demand query<br/>watermark 10 min<br/>15-min windows per zone"]
        Q2["events query<br/>latest state per driver,<br/>counters, dead letters"]
    end

    subgraph RED["Redis (online feature store)"]
        direction LR
        RD[("demand:zone<br/>slot → requests, 8 days")]
        RS[("drivers:available:zone<br/>driver:id")]
        RL[("live:zone<br/>requests, free drivers, ratio")]
    end

    API["Week 4: FastAPI<br/>/forecast builds lag features<br/>from demand:zone"]
    MON["streaming.monitor<br/>streaming.reconcile"]

    RP --> DEM & FLT
    GZ -- "streaming.bootstrap_redis" --> RD
    DEM --> T1
    FLT --> T2
    BAD --> T1 & T2
    T1 & T2 --> VAL
    VAL -- "invalid" --> T3
    VAL --> Q1 & Q2
    Q1 --> RD
    Q2 --> RS & RL
    RD & RL --> API
    RD & RL --> MON
```

## 2. Why a simulator, and what it simulates

TLC data is historical and has no driver positions. The simulator turns one real day into
a live stream:

| | How | Real or simulated |
|---|---|---|
| **Demand** | Every request of the replay day, sent at its original `request_datetime` | Real (592,769 requests on Monday 17 March 2025) |
| **Driver supply** | `fleet.drivers` (20,000) drivers start where the first hour's pickups are. A request takes a free driver in the pickup zone, else in the nearest zone that has one (up to 8 zones by centroid distance); otherwise it is unserved. The driver is `en_route` at request time, `on_trip` at the real pickup time, `available` in the real drop-off zone at the real drop-off time. | Simulated fleet, real trip times and routes |
| **Bad events** | 0.5% extra copies broken four ways: malformed JSON, zone 999, missing `event_time`, unknown status. They never replace a real event, so counts can be reconciled exactly. | Injected |
| **Speed** | `replay.speed` = 60: one simulated hour per real minute (a day in 24 minutes); `--speed 0` = as fast as possible | |

The replay day sits in the ML **test** window (Mar 16-31), so the live stream never shows
the models data they trained on.

## 3. Event contract (`streaming/events.py`)

JSON, one event per Kafka message, `event_time` in UTC ISO-8601. Windows and watermarks use
`event_time` (when it happened), not Kafka's arrival time.

| Field | `ride_requested` (topic `ride-requests`) | `driver_status` (topic `driver-status`) |
|---|---|---|
| common | `schema_version` (1), `event_type`, `event_id` (uuid), `event_time` | same |
| specific | `ride_id`, `pickup_zone_id` (1-263), `dropoff_zone_id` (1-265), `shared_request`, `wav_request` | `driver_id`, `status` (available, en_route, on_trip, offline), `zone_id` (1-263), `ride_id` |
| Kafka key | pickup zone: one zone's requests stay in order in one partition | driver id: one driver's events stay in order |

Rejected (→ `dead-letter` with the reason): malformed JSON, unknown event type, unsupported
schema version, a missing required field, wrong type, unparsable time, zone out of range,
unknown driver status. The Spark job and the Python validator apply the same rules; a
unit test feeds both 85 events and requires identical decisions.

## 4. Kafka

| Setting | Value | Why |
|---|---|---|
| Broker | `apache/kafka:3.9.1`, KRaft (no ZooKeeper), 1 node | Enough for one PC |
| Topics | `ride-requests` 3, `driver-status` 3, `dead-letter` 1 partitions | Created by `streaming.topics`; broker auto-creation is off |
| Retention | 1 hour / 256 MB per partition | A stream, not storage: keeps disk tiny |
| Producer | `acks=all`, idempotent, zstd, `linger.ms` 50 | No duplicates from retries, compact batches |
| Access | `kafka:9092` inside Docker, `localhost:29092` from the PC | |
| Memory | heap 512 MB, container 1 GB | |

## 5. Spark Structured Streaming (`streaming/spark/zone_stream.py`)

One Kafka source (both topics), parsed and validated once, feeding two queries:

| Query | Input | Logic | Output | Mode |
|---|---|---|---|---|
| `demand` | valid `ride_requested` | `withWatermark(event_ts, 10 min)`, `groupBy(window(event_ts, 15 min), pickup_zone_id).count()` | `HSET demand:{zone} {slot} {count}` | update: the window's running total overwrites the stored value |
| `events` | every event | invalid → Kafka `dead-letter`; driver events → latest per driver in the batch → move between `drivers:available:{zone}` sets; counters; refresh `live:{zone}` | Redis + Kafka | append, `foreachBatch` |

| Parameter | Value | Meaning |
|---|---|---|
| trigger | 10 s | Micro-batch interval: Redis is at most ~10 s behind |
| window | 15 min | Same slot as `gold/zone_demand` and the demand model |
| watermark | 10 min | Events up to 10 min late are still counted; older ones are dropped, and the window's state is freed |
| `maxOffsetsPerTrigger` | 200,000 | Caps a batch, so catching up after downtime cannot run out of memory |
| checkpoints | `.tmp/checkpoints/zone_stream/{demand,events}` | Offsets + window state: a restart continues exactly where it stopped |
| `spark.sql.shuffle.partitions` | 6 | Small state; fewer tasks = lower latency |

**Delivery guarantees.** Kafka offsets and window state are checkpointed. A batch that is
retried after a crash rewrites the same window totals (idempotent `HSET`), and a driver
event older than the one stored in Redis is ignored, so retries and replays do not
double-count.

## 6. Redis layout (`streaming/redis_store.py`)

| Key | Type | Content | Used for |
|---|---|---|---|
| `demand:{zone}` | hash | UTC slot start (epoch s) → ride requests; 8 days kept | Demand lag features: `lag_1` … `lag_672`, rolling means |
| `drivers:available:{zone}` | set | ids of free drivers in the zone | Supply |
| `driver:{id}` | hash | status, zone, event time, ride | Latest state per driver |
| `live:{zone}` | hash | current slot, requests this slot and last slot, free drivers, demand/supply ratio | Dashboard, dispatch |
| `stream:stats` | hash | batches, ride / driver events, dead letters, last event time | Monitoring, reconciliation |

`streaming.bootstrap_redis` pre-loads `demand:{zone}` with the 8 days before the replay
from `gold/zone_demand`, so the 1-week lag exists from the first live minute. Memory: about
13 MB for 263 zones x 8 days; the container is capped at 384 MB (`maxmemory` 256 MB).

## 7. Results: replay of Monday 17 March 2025

### Correctness: full day at maximum speed (`make simulate-fast`, then `make reconcile`)

| Check | Sent by the simulator | Counted by the stream | Result |
|---|---:|---:|---|
| Ride request events | 592,769 | 592,769 | PASS |
| Driver status events | 1,548,476 | 1,548,476 | PASS |
| Broken events → dead-letter | 10,738 injected | 10,738 dead-lettered | PASS |
| Zone x 15-min request counts (Redis vs sent) | 23,134 zone-slots | 23,134 equal | PASS |
| **Stream vs batch** (Redis vs `gold/zone_demand`) | 23,134 non-empty zone-slots | **0 differ** | PASS |

The live path and the batch path produce identical 15-minute demand counts for every zone,
so the API's live lag features are exactly what the models were trained on.

### Throughput (one PC, Docker, Spark local mode)

| | |
|---|---|
| Simulator, no pacing | full day (2.15M events) in 46 s |
| Spark micro-batches | up to 400,000 events per batch, 50,000-106,000 events/s while catching up |
| At the configured 60x replay | ~1,500 events/s: each 10-s batch finishes well inside its trigger |

### Fleet sizing (`--dry-run`, same day)

| Drivers | Unserved requests |
|---:|---:|
| 12,000 | 177,464 (29.9%) |
| 16,000 | 121,524 (20.5%) |
| **20,000 (configured)** | **83,277 (14.0%)** |
| 24,000 | 55,019 (9.3%) |

Unserved requests come mostly from geography, not fleet size: drivers finish trips where
riders go and stay there.

### Rush-hour snapshot (`make monitor`, 08:30-08:45 local)

| Zone | Requests last 15 min | Free drivers | Demand / supply |
|---|---:|---:|---:|
| 76 East New York | 153 | 14 | 10.9 |
| 138 LaGuardia Airport | 147 | 3,321 | 0.04 |
| 61 Crown Heights North | 132 | 14 | 9.4 |
| 7 Astoria | 113 | 4 | 28.3 |
| 42 Central Harlem North | 108 | 3 | 36.0 |
| 132 JFK Airport | 94 | 2,235 | 0.04 |
| 216 South Ozone Park | 92 | 1 | 92.0 |

Residential zones run out of drivers in the morning rush while thousands wait idle at the
airports. Moving idle drivers toward zones with high forecast demand and few free drivers
is the driver-ranking / repositioning step of Week 4.


## 8. How it feeds the platform (Week 4-5)

| Consumer | Reads | Does |
|---|---|---|
| Forecast API (Week 4) | `demand:{zone}`, last 7 days of slots | Builds `lag_*`, `roll_*`, `wk_trend` with `ml/features.py`, adds calendar + weather + target encoding, calls the `demand_h1` / `demand_h4` champion from the Neon registry |
| ETA API (Week 4) | request only | `eta` champion + `od_history.parquet` |
| Dispatch / driver ranking (Week 4) | `live:{zone}`, `drivers:available:{zone}` | Send idle drivers toward zones with high forecast demand and few free drivers |
| Dashboard (Week 5) | `live:{zone}`, `stream:stats` | Live map of demand, supply, ratio |
| Monitoring (Week 5) | `stream:stats`, dead-letter topic, Spark progress | Lag, throughput, dead-letter rate alerts |

## 9. Code map

Project root: `E:\Sheriff_faang\full_end_to_end_project_implementation\Ride_Intelligence_Platform\Ride-Intelligence-platform`.

| File | What it does |
|---|---|
| `configs/streaming.yaml` | Every setting on this page: topics, replay day, speed, fleet size, window, watermark, trigger, Redis |
| `streaming/events.py` | Event contract: builders `ride_requested`, `driver_status`; `validate()` with reject reasons |
| `streaming/settings.py` | Config + `KAFKA_BOOTSTRAP` / `REDIS_URL` overrides |
| `streaming/topics.py` | Creates (or `--reset`s) the Kafka topics |
| `streaming/prepare_replay.py` | Spark: Silver → `gold/replay/date=<day>/replay.parquet` (R2, storage cap applies) |
| `streaming/bootstrap_redis.py` | Gold history → `demand:{zone}`; `--reset` clears live state |
| `streaming/simulator.py` | Replay + driver fleet + bad events → Kafka (`--dry-run` to size the fleet); writes `.tmp/sim_expected_<day>.json`. `Fleet` (matching), `ride_times` (repairs missing times), `corrupt`, `run` |
| `streaming/spark/zone_stream.py` | Structured Streaming: `parse` (validation), `write_demand` (query 1), `handle_events` (query 2), `main` |
| `streaming/redis_store.py` | All Redis reads and writes: `write_demand`, `demand_history`, `apply_driver_events`, `refresh_live`, `bump_stats` |
| `streaming/reconcile.py` | End-to-end check: Redis vs what was sent vs batch Gold |
| `streaming/monitor.py` | Live zone table in the terminal |
| `tests/unit/test_streaming.py` | Contract, rejection reasons, fleet matching, time repair, Spark/Python validation parity |
| `docs/streaming_architecture.md` / `.pdf` | This document (`python scripts/docs/md_to_pdf.py docs/streaming_architecture.md`) |
| `docker-compose.yml` | `kafka`, `redis` services; `KAFKA_BOOTSTRAP`, `REDIS_URL` for jobs |
| `requirements-streaming.txt`, `infrastructure/docker/pipeline.Dockerfile` | Kafka + Redis clients and the Spark Kafka connector in the image |

## 10. Running it

```
make week3          # Kafka + Redis up, topics, replay day from Silver, Redis history
make stream         # terminal 1: the streaming job (Ctrl+C to stop)
make simulate       # terminal 2: replay at 60x (a day in 24 minutes)
make monitor        # terminal 3: live zone table
make reconcile      # after the replay: exact checks
make topics RESET=1 && make redis-bootstrap   # start over
```

## 11. Footprint (all local, no cloud cost)

| Component | Memory | Disk |
|---|---|---|
| Kafka | 1 GB cap | < 300 MB (1-hour retention) |
| Redis | 384 MB cap, ~13 MB used | ~1 MB snapshot |
| Streaming job | Spark driver, within the 5 GB pipeline cap | checkpoints, a few MB |
| R2 | one replay file per day, ~17 MB | inside the 9 GB cap |

## Known limits

- One broker, replication 1: fine for a single PC, not fault-tolerant.
- The fleet is synthetic (constant size, no shifts, no rebalancing yet: driver repositioning
  is Week 4). Unserved share depends on `fleet.drivers`.
- Weather is not streamed; the API will fetch the current hour.
