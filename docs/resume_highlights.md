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

## Sources

- Model results and backtests: [ml_architecture.md](ml_architecture.md), `reports/ml/*.json`
- Streaming correctness and throughput: [streaming_architecture.md](streaming_architecture.md)
- API latency and training/serving parity: [serving_architecture.md](serving_architecture.md)
- Live accuracy, drift and alerts: [monitoring_architecture.md](monitoring_architecture.md)
