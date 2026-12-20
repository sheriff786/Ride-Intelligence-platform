# Week 6: hardening, uncertainty, explanations, policy evaluation and an ops copilot

Week 6 had two goals. First, harden what Weeks 1–5 built: test the real-time path end to end,
measure and fix API latency under load, and gate both. Second, answer questions a model
owner gets asked and Weeks 1–5 could not: how sure is a forecast, why did the model say
that, does a better forecast actually serve more riders, and can a dispatcher ask the
platform in plain English.

| Area | Result |
|---|---|
| API latency, open loop at 50 req/s | p95 **2,615 ms → 49 ms** (same machine, same traffic, back to back) |
| API capacity (16 clients, closed loop) | **95 → 251 req/s** (2.6×) |
| ETA request cost | **55 ms → 11.6 ms** per call; feature building 23× faster with identical features and predictions |
| Streaming integration test | Kafka → Spark → Redis: exact counts, dead letters, driver state, checkpoint restart and watermark, all asserted |
| Forecast intervals | 80% / 90% intervals cover **79.7% / 89.9%** of the test window; worst volume band **79.3%** (fixed-width intervals: 47%) |
| Forecast explanations | Exact TreeSHAP attributions; they reproduce the prediction (additivity error 0.0) |
| Repositioning policy | Unserved requests down **84%** (14.1% → 2.25%) at 20,000 drivers in a full-day replay; coordination needs **28% fewer** repositioning trips |
| Ops copilot | Claude tool-use agent over the API with a grounding check on every number; 10-case eval harness |

Unit tests: 89, all passing. New Make targets: `integration`, `loadtest`, `loadtest-capacity`,
`uncertainty`, `policy-eval`, `copilot-eval`, `week6`. CI: `.github/workflows/ci.yml` runs the unit
tests on every push.

## 1. Streaming integration test

`tests/integration/test_stream_e2e.py`, `make integration`.

The unit tests check the event rules and the Redis writes separately. This test runs the real
Spark job (`streaming/spark/zone_stream.py`) against the real broker and Redis, isolated from any
live replay. Topics are prefixed `it-` (`KAFKA_TOPIC_PREFIX`), Redis is database 15, and
checkpoints have their own folder (`STREAM_CHECKPOINT_DIR`). These overrides are new in
`streaming/settings.py`, and the test refuses to run on the live Redis database.

| Phase | Sent | Asserted |
|---|---|---|
| 1 | 15 rides over 3 zones and 3 slots, 5 driver events, one broken event of each kind (bad JSON, zone 999, missing `event_time`, unknown status, unknown event type) | Every zone × slot count exact; each broken event in the dead-letter topic with its reason; free-driver sets correct (newest event per driver wins); `stream:stats` counters and clock |
| 2 | Restart from the checkpoint; 3 new rides, one late ride still inside the watermark, one too late, a driver event older than the stored state | No phase-1 event counted twice; the late-but-open ride counted, the too-late one dropped; the stale driver event ignored |

Passed on its first run (2 min 17 s).

## 2. API latency

### Measuring it properly

`serving/loadtest.py` drives the API while moving the serving clock one 15-minute slot every
15 s, the way a 60× replay does, so every slot change makes new forecasts due. It has two modes:

- **Open loop** (`--rate`): requests arrive on a Poisson schedule whatever the server does, and
  latency is measured from the *scheduled* time. This is the latency users see at that traffic.
  A closed-loop test hides overload, because a slow server makes its clients send less
  ("coordinated omission").
- **Closed loop** (`--concurrency`): N clients, each sending as soon as its last request returns.
  This measures capacity; the latency there is just N divided by throughput.

The traffic mix is 35% zone forecasts, 20% ETA, 15% each top-zones, live-zone and rebalance.

### What was slow

Under load the first finding was not the slot recompute (the Week 5 suspect) but `/eta`: p50
878 ms at 16 clients, against 40 ms alone. Profiling one ETA call (55 ms of CPU):

| Cost | Cause | Fix |
|---|---|---|
| 28 ms | pandas hash joins against the 847k-row zone-pair × hour history, rebuilt every call | `ml.features.eta_lookups`: the history as dense arrays indexed `[pickup, dropoff, hour]` (7 MB), built once per model; a lookup is array indexing. Training uses the same code path. |
| 41 → 23 ms | building an XGBoost `DMatrix` for one row | `Booster.inplace_predict`: identical output, no DMatrix |
| 12 ms | zone attributes recomputed per request | part of the prebuilt lookups |

On the 5,000-trip test sample the old and new features are identical (`assert_frame_equal`) and
predictions differ by exactly 0. Feature building went from 0.91 s to 0.04 s.

A single call then took 11.6 ms, but 16 parallel calls were still slow: the work is Python
holding the GIL, and threads competing for it lower total throughput. Two changes followed:

- **Dynamic batching** (`serving/batcher.py`), the technique used by Triton and TF Serving.
  Concurrent `/eta` requests wait up to 3 ms for each other and are scored in one model call (up
  to 64). A batch costs about the same as one request.
- **Forecast precompute** (`serving/forecaster.py`). A background thread computes each new slot
  for every demand model as soon as the slot closes. Each key is computed once while other
  requests wait for it, and keys are locked separately (the old code held one global lock while
  computing). During the few hundred milliseconds of a recompute, requests get the previous
  slot's forecast, labelled with the slot it is based on.

### Results

Same machine and mix, run back to back (`reports/loadtest/old_*` and `new_*`):

| Load | Before p50 / p95 / p99 (ms) | After p50 / p95 / p99 (ms) |
|---|---|---|
| 25 req/s | 8.5 / 100 / 507 | 7.4 / **47** / 681 |
| 50 req/s | 12.6 / 2,615 / 3,964 | 7.6 / **49** / 498 |
| 100 req/s | 1,774 / 4,074 / 4,674 (served only 95 req/s) | 9.5 / **62** / 601 |
| Capacity, 16 clients | 95 req/s | **251 req/s** |

`make loadtest` gates p95 at 100 ms at 50 req/s. A rerun on 20 December, with the host down to
1.9 GB of free memory, measured 125 ms and failed the gate. The gate stays at 100 ms; latency on
this shared laptop varies with what else is running.

### What did not work, and limits

- **Thread caps.** Under load the API reached 236–336 threads: each thread calling LightGBM or
  XGBoost starts an OpenMP team sized to the host's 32 cores. Capping it (`OMP_NUM_THREADS=2`,
  `MALLOC_ARENA_MAX=2`) cut the thread count to 23 but made p99 worse in an A/B test, so it was
  not kept.
- **Memory.** Loading the three champions takes about 1.1 GB, which is not new: the extra Week 6
  structures add about 10 MB. Under load the API peaked at 1.41 GB against a 1.5 GB limit, so the
  limit is now 2 GB.
- **p99 stays at 0.5–1.2 s during a 60× replay.** The background recompute of 263 zones still
  holds the GIL for about half a second every 15 s. Next step: run the recompute in a separate
  process. In real time this happens once per 15 minutes.

## 3. Prediction intervals (conformal prediction)

`ml/uncertainty.py`, `make uncertainty`, report `reports/ml/uncertainty_<model>.json`.

A forecast of "47 requests" does not say whether 30 or 70 is plausible. Split conformal
prediction gives intervals with a coverage guarantee for any model: calibrate on data the model
never trained on (validation, Mar 1–15, 377,668 zone-slots), then measure on data never used
before (test, Mar 16–31, 402,916 zone-slots). The job first recomputes the champion's test MAE
and checks it equals the training report (4.1659 = 4.1659).

Three methods were compared, all of the form ŷ ± q · scale(ŷ):

| demand_h1, 80% target | Coverage | Worst hour | Worst volume band | Mean width |
|---|---|---|---|---|
| Absolute: one width everywhere | 80.1% | 71.7% | **46.9%** | 12.1 |
| Normalized: scale √(ŷ+1), Poisson-style | 79.8% | 76.1% | 70.5% | 11.8 |
| **Mondrian**: normalized, one q per band of predicted volume | 79.7% | 76.7% | **79.3%** | 12.7 |

A single width covers 99.8% of quiet slots (wasting width) and 47% of slots with 50+ requests.
Scaling by √ŷ fixes most of that. Calibrating each volume band separately (Mondrian conformal;
the band is known from ŷ at prediction time) holds coverage *within* every band, for about 0.6
requests of extra width. At 90% the Mondrian intervals cover 89.9% overall and 89.5% in the
worst band. The 60-minute model gives the same picture. Airports remain the hardest slice.

Mondrian is the chosen method. Its calibration is saved as `conformal.json` with the champion
(model cache and Neon Object Storage), and every forecast now carries `interval_80` and
`interval_90`. Each forecast's 80% interval is also logged, and the exporter scores live
coverage next to live MAE (`/models/health` → `live_coverage_80`).

## 4. Forecast explanations

`serving/explain.py`, `GET /forecast/{zone_id}/explain`.

LightGBM and XGBoost compute exact SHAP values for trees natively (`pred_contrib`), so no extra
library is needed. The demand models use a Poisson objective with a log link, so attributions
*multiply*: forecast = base × Π factors. The endpoint returns the top features and the totals per
group (recent demand, last week, zone history, calendar, weather, zone), and checks that they
reproduce the model's prediction.

Example, JFK Airport at 14:00 on 17 March: forecast 150.9 = base 11.9 × **3.95** (JFK's
typical level for this slot) × **1.61** (last hour) × **1.49** (last slot) × … Additivity error:
0.0.

## 5. Does a better forecast serve more riders? Policy evaluation

`ml/policy_eval.py`, `make policy-eval`, report `reports/ml/policy_eval.json`.

The ML results so far were forecast errors. This replays every real request of 17 March (592,769
requests, in the test window) through the simulator's matching rule and asks what a driver should
do after a drop-off. Every policy sees the same requests, fleet size and starting positions (one
seed), so differences come from the policy alone.

| Policy | Meaning |
|---|---|
| stay | wait where the trip ended (today's simulator) |
| greedy / model | go to the best zone by the API's ranking rule, demand_h1 forecast; drivers decide alone |
| coordinated / model | drivers already heading to a zone count as supply there |
| coordinated / baseline | coordinated, with the best non-ML forecast (zone × weekday × slot mean) |
| coordinated / oracle | coordinated, with the actual demand: the ceiling for a perfect forecast |

The ranking rule is shared with the API (`serving.ranking.score`, tested to rank exactly like
`recommend`). A repositioning driver is unavailable while driving.

| Fleet | stay | greedy / model | coordinated / model | coordinated / baseline | coordinated / oracle |
|---|---|---|---|---|---|
| 16,000 | 20.49% | 6.96% | 7.01% | 7.32% | 7.03% |
| 20,000 | 14.11% | 2.28% | **2.25%** | 2.27% | 2.20% |
| 24,000 | 9.33% | 0.86% | 0.88% | 0.93% | 0.87% |

Share of requests left unserved.

What this shows:

- **Repositioning is where the value is.** Unserved requests drop 66–91% depending on fleet size;
  at 20,000 drivers that is 70,328 more rides served in the day.
- **Coordination saves empty driving, not service.** It serves the same share with 28–33% fewer
  repositioning trips (at 20,000 drivers 222k instead of 309k; about 29,000 instead of 38,800
  hours of empty driving).
- **The ML forecast matters only when supply is tight.** At 16,000 drivers the model serves about
  1,800 more rides a day than the baseline forecast. With more drivers the difference is noise,
  and the model is already as good as a perfect forecast for this rule. Further gains would come
  from the policy, not the forecast.

Read the reductions as an upper bound. In the simulator, drivers who stay pile up at the
airports (a known limit of the synthetic fleet), every driver follows the advice, and travel time
is straight-line distance at a fixed speed.

## 6. Ops copilot (generative AI)

`serving/copilot.py`, `POST /copilot/ask`, eval `serving/copilot_eval.py` (`make copilot-eval`).

Dispatchers ask questions like "Where are drivers most needed right now?", "How busy will JFK be
in an hour?" and "Why is that forecast so high?". The copilot answers them with Claude
(`claude-opus-5-5`) using tool use. Nine read-only tools wrap the API's own endpoints: find
zone, zone forecast, top zones, explain, ETA, live zone, rebalance, driver recommendation and
model health. Claude chooses the calls, reads the JSON and writes the answer; it never computes a
number itself.

| Guardrail | How |
|---|---|
| No invented numbers | A grounding check matches every number in the answer against the tool results, allowing for rounding and for s → min and percent conversions. Answers with unsupported numbers are flagged in the response. |
| Valid tool inputs | `strict: true` tool schemas |
| Bounded cost | At most 6 tool rounds per question; effort set to `medium` |
| Read-only | No tool changes state |
| Refusals | `fallbacks: "default"` retries a safety decline on Anthropic's recommended fallback model; a final refusal is returned as a refusal, never as an answer |
| Cost | The system prompt and tools are a stable prefix, cached with `cache_control` |

The loop, error handling, round limit, refusal path and grounding check have unit tests with a
scripted fake client (no network, no cost). The eval runs 10 questions against the live API,
with expected answers computed from the API at eval time. Two of them test behaviour rather than
lookup: a question the platform cannot answer (it must not invent numbers) and a zone that does
not exist. It reports answer accuracy, tool-selection accuracy, grounded rate, latency and cost
per question. The eval has not been run yet: it needs Anthropic credentials (`ANTHROPIC_API_KEY`
in `.env.local`, or `ant auth login`). Without them the endpoint answers 503.

## 7. New and changed API endpoints

| Endpoint | What it returns |
|---|---|
| `GET /forecast/{zone_id}` | now with `interval_80` and `interval_90` |
| `GET /forecast/{zone_id}/explain` | TreeSHAP attributions by feature and group |
| `GET /models/health` | champions plus live MAE, live/test error ratio, status and live 80% interval coverage |
| `GET /zones` | all 263 zones: id, name, borough |
| `POST /copilot/ask` | answer, every tool call made, grounding check, tokens |
