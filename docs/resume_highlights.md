# Ride Intelligence Platform: resume highlights

What problem this project solves, what was built to solve it, and the measured impact. Each
number links to where it comes from, so it can be backed up in an interview.

## 1. The problem

A ride-hailing marketplace loses money when supply and demand don't match. Riders wait or
cancel in some zones while drivers sit idle in others. Fixing this needs answers to four
questions, at city scale and in real time:

1. **Where will demand be?** How many ride requests each of NYC's 263 zones will get in the
   next 15 and 60 minutes.
2. **How long will this trip take?** An ETA as soon as a rider requests a ride from zone A to
   zone B.
3. **Where is supply short right now?** Live demand against free drivers, per zone.
4. **Where should an idle driver go?** A ranked recommendation for each driver.

The engineering problems behind those questions:

| Problem | Why it is hard |
|---|---|
| Scale | 60.3M trips (Uber/Lyft, Q1 2025) have to be cleaned, validated and aggregated before any model can use them. |
| Simple heuristics are hard to beat | "Same slot last week" and zone averages are strong baselines for demand. A model has to beat them on every week, not just once. |
| Training/serving skew | Features computed offline in Spark and online from live events drift apart silently, so the served model gets worse than the one that was tested. |
| Streaming correctness | Late events, duplicates, restarts and malformed messages make live counts disagree with the truth. |
| Unsafe model updates | Retraining can quietly ship a worse model. |
| Misleading drift alerts | Raw error rises with traffic, so quiet nights look healthy and rush hour looks broken even when the model is fine. |
| Cost | Everything runs on free tiers; the data lake must stay under a 9 GB cap. |

## 2. What was resolved, and the impact

| Problem | What was built | Impact (measured) |
|---|---|---|
| Raw data at scale | PySpark Bronze → Silver → Gold lake; checksummed, schema-checked ingestion that can be re-run without duplicating data; per-row data-quality flags | **60.3M trips** processed into 15-min zone demand and origin–destination aggregates |
| Demand forecasting | LightGBM/XGBoost on lags, rolling means, calendar and target-encoded zone features, at 15 and 60 min ahead | Test MAE **4.17 vs 5.10** (**18.4% better**) at 15 min; **4.42 vs 5.10** (**13.4% better**) at 60 min, over 402,916 zone-slots |
| Proving it isn't luck | Rolling-origin backtest: retrain at 6 weekly cutoffs, predict the following week | Beats the best baseline in **6 of 6** folds at both horizons; worst fold still **+11.2%** (15 min) / **+6.8%** (60 min) |
| Forecast bias | Same models | Bias **+0.20** requests/slot vs **+1.20** for the best baseline: the baseline over-forecasts about 6× more |
| ETA | XGBoost on zone pair, distance, time of day and zone-pair history | MAE **219 s vs 249 s** (**12.2% better**) on 394,192 test trips |
| Training/serving skew | One shared feature module (`ml/features.py`); the API rebuilds the same lag features from Redis that training built from Gold | Serving-path ETA MAE **219.2 s** vs **218.8 s** offline on 5,000 held-out trips: no skew |
| Real-time state | Simulator → Kafka (idempotent producer, dead-letter topic) → Spark Structured Streaming (10-min watermarks, checkpoints) → idempotent Redis writes | Full-day replay matched batch Gold on **23,134 / 23,134** zone-slots; **9,307 / 9,307** malformed events dead-lettered |
| Throughput | Same pipeline | **2.15M events in 46 s**; Spark caught up at **50k–106k events/s** |
| Serving | FastAPI: forecast, ETA, live zone state, driver recommendation, rebalancing | Cached forecast **2–5 ms**, ETA **~40 ms**, driver recommendation **~10 ms** |
| Unsafe model updates | Champion/challenger gate in MLflow + Neon registry | A model is promoted only if it beats the best baseline by **≥ 5%** and is no worse than the current champion on the same test window |
| Misleading drift alerts | Drift measured as live error ÷ test error for the **same hours of the day** (WAPE ratio); alert above 1.2 for 10 min | On a replayed day outside training: ratio **1.08** (15 min) and **1.07** (60 min), meaning no drift and no false alarms |
| Observability | Prometheus + Grafana, Streamlit ops console (5 pages, NYC maps) | **25 Grafana panels**, **7 alert rules** (latency, errors, dead letters, model drift) |
| Cost | Every lake write reserves space against the cap first | Lake kept under **9 GB** (Cloudflare R2 free tier) |

## 3. Resume bullets

**Ride Intelligence Platform**: real-time demand forecasting and marketplace optimization
*PySpark · Kafka · Spark Structured Streaming · LightGBM/XGBoost · MLflow · Redis · FastAPI · Prometheus/Grafana · Docker*

- Built an end-to-end ride-hailing marketplace platform on **60.3M NYC Uber/Lyft trips**: a
  PySpark Bronze/Silver/Gold lakehouse feeding demand-forecast, ETA and driver-repositioning
  services.
- Cut zone-level demand forecast error by **18.4%** (15 min ahead) and **13.4%** (60 min ahead)
  vs the strongest seasonal baseline across **263 zones**, winning **6 of 6** weekly
  rolling-origin backtest folds.
- Designed an exactly-reconcilable Kafka → Spark Structured Streaming → Redis pipeline
  (watermarks, checkpoints, idempotent writes, dead-letter topic) that processed **2.15M events
  in 46 s** and matched batch results on **100%** of 23,134 zone-slots.
- Removed training/serving skew by sharing one feature module across Spark and the FastAPI
  online path. Served ETA error was **219.2 s vs 218.8 s** offline, with **2–5 ms** forecast latency.
- Improved trip-duration (ETA) MAE by **12.2%** (219 s vs 249 s) over a zone-pair × hour
  baseline on 394K test trips.
- Built a champion/challenger promotion gate in MLflow (≥ 5% over baseline, no regression vs
  champion) and hour-matched drift detection. Live/test error ratio was **1.07–1.08** on unseen data.
- Instrumented the platform with **25 Grafana panels** and **7 Prometheus alerts** covering
  latency, errors, dead letters and model drift.
- Kept the data lake under **9 GB** on a free tier using checksummed, schema-validated
  ingestion that can be re-run safely, with space reserved before every write.

### Which four to use

| Target role | Bullets (in order) |
|---|---|
| ML Engineer / Applied Scientist | forecast error · training/serving skew · promotion + drift · ETA |
| Data Engineer | 60.3M-trip lakehouse · streaming pipeline · storage budget · training/serving skew |
| Backend / SWE | streaming pipeline · training/serving skew · monitoring · 60.3M-trip lakehouse |
| One general resume | forecast error · streaming pipeline · training/serving skew · promotion + drift |

## 4. Keep the claims accurate

Interviewers at this level probe every number. State the setup plainly:

- **Replayed, not live production traffic.** Real historical requests are replayed through a
  simulator at up to 60× speed.
- **The 20,000-driver fleet is simulated.** Real driver positions aren't published; simulated
  drivers stay where they drop off, so idle supply builds up at the airports.
- **Data window:** NYC TLC High Volume For-Hire Vehicle records, January–March 2025. Test window
  March 16–31.

## 5. Interview talking points

| Question you will get | Answer from this project |
|---|---|
| "Why not just use last week's numbers?" | That baseline scored MAE 5.91. The model scored 4.17 and won every weekly fold. It also carries 6× less bias than the best baseline (+0.20 vs +1.20). |
| "What didn't work?" | Weather. All six weather features together make up under 1% of model importance (0.03% at 15 min, 0.13% at 60 min, 0.57% for ETA). Recent demand already captures the effect at these short horizons. |
| "Where is the model weakest?" | Quiet night hours (2–4 a.m.: 23–27% WAPE) and airports (19–22% WAPE vs 16–17% elsewhere): low volume and flight-driven surges. |
| "How do you know streaming is correct?" | `make reconcile` compares Redis count by count with what the simulator sent and with batch Gold: 23,134 of 23,134 match. |
| "Tell me about a performance issue." | At 60× replay, API p95 reached ~470 ms because every model recomputes all 263 zones 60× more often than in real time. At real-time speed, p95 is a few ms. Fixes would be caching per slot or precomputing at slot close. |
| "How do you stop a bad model shipping?" | The promotion gate: ≥ 5% better than the best baseline and no worse than the current champion on the same test window. Otherwise the model stays a challenger. |
| "How do you detect drift without false alarms?" | Raw MAE rises with volume, so compare live error with test WAPE for the same hours of the day. A ratio of 1.0 means the model is performing as it did in test, and the alert fires above 1.2 for 10 minutes. |

## 6. Week 6: production hardening and ML depth

Details and every number: [week6_hardening.md](week6_hardening.md).

| Problem | What was built | Impact (measured) |
|---|---|---|
| API fell over under load (p95 2.6 s at 50 req/s) | Profiled it. ETA history joins became dense-array lookups, `inplace_predict` replaced the DMatrix, concurrent ETA requests are dynamically batched, forecasts are precomputed with per-key single-flight and stale-while-revalidate | p95 **2,615 ms → 49 ms** at 50 req/s; capacity **95 → 251 req/s**; one ETA call 55 → 11.6 ms with identical predictions |
| Load test hid overload | Open-loop load generator (Poisson arrivals, latency from the scheduled time: no coordinated omission) and a p95 gate | Showed the old API collapsing between 25 and 50 req/s, which a closed-loop test reports as merely "slow" |
| Real-time path only unit-tested | Integration test running the real Spark job against real Kafka and Redis, isolated topics and DB | Exact counts, dead letters, checkpoint restart with no double counting, and watermark drop/keep all asserted |
| Forecasts had no uncertainty | Split conformal prediction; compared absolute, √ŷ-normalized and Mondrian (per volume band) | 80% / 90% intervals cover **79.7% / 89.9%** on unseen data; worst volume band **79.3%** vs 47% for fixed width |
| "Why did the model say that?" | Exact TreeSHAP attributions; multiplicative under the Poisson log link | Attributions reproduce every prediction (error 0.0), served by `/forecast/{zone}/explain` |
| Forecast error is not business impact | Counterfactual replay of a real day (593k requests) under 5 dispatch policies with common random numbers | Unserved **14.1% → 2.25%** (-84%) at 20k drivers; coordination **28% fewer** empty trips; ML forecast worth ~1,800 rides/day only when supply is tight |
| Dispatchers can't query the platform | Claude tool-use copilot over the API, strict schemas, grounding check on every number, refusal fallback, prompt caching, 10-case eval | Built and unit-tested offline; live eval pending API credentials |

### Week 6 resume bullets

- Cut API p95 latency **98%** (2,615 → 49 ms at 50 req/s) and raised capacity **2.6×** (95 → 251
  req/s) by profiling the hot path. Fixes: replaced per-request pandas joins with dense-array
  lookups, dynamically batched concurrent model calls, and precomputed forecasts with single-flight
  caching. Verified with an open-loop load test that avoids coordinated omission.
- Added **conformal prediction intervals** to zone demand forecasts. Mondrian calibration by volume
  band held **79–80% coverage in every band** of 403K unseen zone-slots, against 47% for fixed-width
  intervals. Live interval coverage is monitored next to live MAE.
- Quantified business impact with a **counterfactual replay** of 593K real requests under 5 dispatch
  policies. Forecast-driven repositioning cut unserved rides **84%**, and fleet coordination needed
  **28% fewer** empty trips at the same service level.
- Built a **GenAI ops copilot** (Claude tool use over 9 read-only API tools). Every number in an
  answer is checked against the tool results, and an eval harness scores answer accuracy, tool
  selection, grounding, latency and cost.
- Wrote an **end-to-end streaming integration test** (real Kafka, Spark and Redis, isolated). It
  asserts exact counts, dead-letter routing, checkpoint recovery without double counting, and
  watermark semantics.

### Updated picks by role

| Target role | Bullets |
|---|---|
| ML Engineer | latency 98% · conformal intervals · training/serving skew · counterfactual replay |
| Data Scientist | counterfactual replay · conformal intervals · forecast error (18.4%) · backtest 6/6 |
| GenAI / Applied AI Engineer | GenAI copilot · grounding + eval · latency 98% · TreeSHAP explanations |
| Data Engineer | streaming pipeline · integration test · 60.3M-trip lakehouse · storage budget |

### More interview talking points

| Question | Answer from this project |
|---|---|
| "How did you find the bottleneck?" | Profiled under load, not in isolation. Alone, ETA took 40 ms; under 16 clients its p50 was 878 ms. cProfile showed pandas hash joins and DMatrix construction, and a thread benchmark showed GIL contention: 16 threads were slower in total than 1. Each fix was measured separately. |
| "Why open-loop load testing?" | A closed-loop client slows down when the server does, so overload looks like mild slowness. Poisson arrivals with latency from the scheduled time showed the old API collapsing between 25 and 50 req/s. |
| "What did you try that failed?" | Capping OpenMP threads and malloc arenas cut threads from 336 to 23 but made p99 worse in an A/B, so it was dropped. Weather features add under 1%. |
| "How do you know the intervals are honest?" | Calibrated on validation, measured on a test window never used before, per hour and per volume band. Fixed-width intervals hit 80% overall but only 47% in busy zones; Mondrian holds it in every band. |
| "Did the better model matter for the business?" | Partly. Repositioning is the big win (−84% unserved). The ML forecast beats the heuristic by ~1,800 rides/day only when the fleet is tight, and already matches a perfect forecast for this rule, so the next gains are in the policy. |
| "How do you stop an LLM from making up numbers?" | The copilot computes nothing: every figure comes from a tool, and a grounding check matches each number in the answer to a tool result. Ungrounded numbers are flagged and counted in the eval. |

## 7. Fleet console (React)

Details and every number: [fleet_console.md](fleet_console.md).

| Problem | What was built | Impact (measured) |
|---|---|---|
| Dispatchers had no per-driver view | React + TypeScript console: 20,000 drivers in one deck.gl WebGL layer over MapLibre, a searchable list, a driver card with the route, and "Send to zone" from the repositioning model | All drivers on one screen; 159 KB per refresh (gzip) |
| The stream only knew zones, not trips | The stream now writes a trip record per ride (pickup, drop-off, timestamps); the trip's progress comes from the ETA model | Trip and ETA for 100% of the driving drivers sampled |
| Building the view of all drivers took 0.9 s in a single-process API | Profiled: 80% was redis-py packing 20k commands. Replaced with one Lua call per 5,000 drivers, stale-while-revalidate, per-snapshot gzip cache, and a rebuild watchdog | Build **0.92 → 0.12 s**; fleet requests **1–30 ms** |
| A guessed "delayed" rule (1.15×) flagged 28% of trips | Split-conformal 90% quantile of actual/predicted per band of trip length, calibrated and tested on separate held-out weeks | Alerts on **12%** of held-out trips (target 10%), even across trip lengths; one global threshold spread 7–17% |

### Fleet console resume bullets

- Built a **React/TypeScript fleet console** that renders 20,000 live drivers as one deck.gl WebGL
  layer, backed by new FastAPI endpoints and trip records added to the Kafka → Spark → Redis
  stream. Cut the all-driver snapshot from 0.92 s to 0.12 s (Lua batching, stale-while-revalidate),
  so each request takes 1–30 ms.
- Replaced a hand-tuned "delayed trip" alert that fired on 28% of trips with a **conformal,
  per-trip-length threshold** on the ETA model's held-out errors. It fires on 12% (target 10%),
  evenly across short and long trips.

### More interview talking points

| Question | Answer from this project |
|---|---|
| "How did you decide when a trip is late?" | Not by guessing. The first rule (15% + 2 min) flagged 28% of trips. I took the ETA model's held-out errors as ratios and set a 90% conformal threshold per trip-length band, because short trips overrun proportionally more. It was calibrated on one week and tested on the next. |
| "How do you draw 20,000 moving points in a browser?" | One deck.gl layer with binary attributes: a Float32Array of positions and a Uint8Array of colours, so there is one draw call and no per-point objects. The server sends columns, gzipped once per snapshot. |
| "Tell me about a production issue." | During a fast replay, one background rebuild ran for about five minutes, and every request got stale data because no other rebuild could start. The fix: a socket timeout, a 30 s watchdog, and generation numbers so a late result never overwrites a newer one, with a test for each. |
| "What in the console is real?" | Status, trips and predictions come from the replay and the models. Names, plates and the exact points inside a zone are generated, and the UI says so. |

## Sources

- Model results and backtests: [ml_architecture.md](ml_architecture.md), `reports/ml/*.json`
- Streaming correctness and throughput: [streaming_architecture.md](streaming_architecture.md)
- API latency and training/serving parity: [serving_architecture.md](serving_architecture.md)
- Live accuracy, drift and alerts: [monitoring_architecture.md](monitoring_architecture.md)
