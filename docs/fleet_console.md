# Fleet console

A React screen for dispatchers. It shows every driver on a map, with their state, their
current trip and whether that trip is running late. Idle drivers can be sent to zones that
the demand model expects to be short of drivers.

![Fleet console with a driver on a trip](images/fleet_console_driver.png)

## What it shows

| Area | Content |
|---|---|
| Top bar | The replay clock. Counts of drivers going to a pickup, on a trip, available, and delayed. A toggle that tints each zone by its demand gap. |
| Driver list | Tabs (All, Driving, Available, Delayed) with live counts; search by name, plate, driver id or zone; 50 drivers per page. Each row shows the status, the trip (pickup → drop-off), time left and a progress bar. |
| Map | All 20,000 drivers in one WebGL layer, coloured by state. Zone outlines; with the toggle on, zones are red where the 15-minute forecast exceeds the free drivers. Hover for details, click to select. |
| Driver card | Identity and vehicle, pickup and drop-off, predicted arrival, on-time or delayed. The map draws the route: the part driven in gray, the rest in blue, and for a driver heading to a pickup, the trip after it. For an idle driver: the three best zones to move to, each with a "Send" button. |

![Demand gap by zone at 18:30](images/fleet_console_gap.png)

*18:30 on the replay day: 9,400 drivers on a trip, 290 of them delayed. Red zones are where the
next 15 minutes' forecast exceeds the free drivers.*

`?driver=D01234` opens a driver and `?layer=gap` turns the tint on. The URL follows the
selection, so a view can be shared.

## Where the data comes from

| Data | Source | Real or synthetic |
|---|---|---|
| Status, zone, time of the last status change, ride id | Redis `driver:{id}`, written by the stream from the simulator's events | Real replay |
| Pickup and drop-off zone of each ride | Redis `trip:{ride_id}`, new: the stream now writes one per ride request | Real replay (TLC trips of 2025-03-17) |
| Trip and pickup duration | ETA model (XGBoost), once per ride and leg | Model prediction |
| "Delayed" | Calibrated rule over the ETA model's held-out errors (below) | Model + calibration |
| Next zone for an idle driver | The existing ranking (`serving/ranking.py`) over the demand forecast | Model |
| Names, plates, vehicles, ratings, phone numbers | Generated from the driver id (seeded) | **Synthetic**, and the card says so |
| Exact point on the map | A fixed random point inside the zone polygon. A busy driver sits on the straight line between the two zone points, at the share of the predicted time that has passed. | **Synthetic**: the stream only knows zones |

The TLC data has no driver identities and no GPS, so a map like this needs some invented
detail. Everything invented is generated from the id (stable across reloads) and labelled as
such in the UI and in the API docs. The route is a straight line, and the card says so.

## Architecture

```
simulator ─► Kafka ─► Spark stream ─► Redis ─► FastAPI /fleet/* ─► React (Vite)
                         │             driver:{id}     │               MapLibre basemap
                         └─ new: ─────► trip:{ride}    │               deck.gl layers
                                                       └─ snapshot of all drivers, rebuilt
                                                          in the background every 2 s
```

| Endpoint | Returns | Server time |
|---|---|---|
| `GET /fleet/summary` | Counts by state, delayed count, the delay rule in use | 10–30 ms |
| `GET /fleet/drivers?status=&q=&offset=&limit=` | One page of drivers with trips | 12–25 ms |
| `GET /fleet/drivers/{id}` | One driver, route, recommendations, last instruction | 4–15 ms |
| `GET /fleet/positions` | All drivers, columnar (`id`, `lon`, `lat`, status code, late flag) | 1–30 ms; 159 KB gzip |
| `GET /fleet/zones.geojson` | Simplified zone polygons (cached by the browser for 1 h) | 54 KB gzip |
| `GET /fleet/zones/live` | Per zone: forecast, free drivers, gap | 11–18 ms |
| `POST /fleet/drivers/{id}/dispatch` | Records an instruction (`dispatch:{id}`, 1 h) | — |

There is no driver app, so a dispatch is recorded and shown in the card, but the replay's
drivers don't act on it. The response says so.

### Frontend

React 19, TypeScript, Vite. The map is a MapLibre GL basemap (OpenFreeMap's free Positron
style, no API key) with deck.gl layers on top. The drivers are one `ScatterplotLayer` fed
binary attributes (a `Float32Array` of positions and a `Uint8Array` of colours), so 20,000
points cost one draw call and no per-point JavaScript objects. The browser polls positions
every 3 s, the list every 5 s, the selected driver every 3 s and the zone tint every 15 s.
Each poll cancels the one before it, and a failed poll keeps the last data with a banner.

The Vite dev server and `vite preview` proxy `/api` to the API, so the browser needs no CORS.
`make console` serves the production build from a `node:22-alpine` container on :4173.

## Making it fast

The first version rebuilt the snapshot inside a request: **0.3–0.9 s**, which stalls every
other endpoint because the API is one Python process. Profiling showed **80%** of that time in
redis-py, packing and parsing 20,000 pipelined `HMGET`s in pure Python.

| Change | Effect |
|---|---|
| One Lua script per 5,000 drivers, returning one delimited string | snapshot build **0.92 s → 0.12 s** |
| Stale-while-revalidate: requests get the last snapshot and a stale one is rebuilt on a background thread | requests never wait for a rebuild (except the first after start-up) |
| ETA predicted once per ride and leg, cached until the ride ends | about 30 new rides per rebuild instead of 9,000 |
| `/fleet/positions` serialized and gzipped once per snapshot | **190 ms → 1–30 ms** per poll, 636 KB → 159 KB on the wire |
| Rebuild watchdog: a rebuild running over 30 s is given up and a new one starts; generation numbers stop a late result overwriting a newer snapshot; the fleet's Redis client has a 10 s socket timeout | the console can no longer freeze on one slow call |

The watchdog came from an incident during testing. While Redis was being reset and a day was
replayed as fast as possible (1.6M events), one rebuild took about five minutes. Every request
kept getting a 309-second-old snapshot, because a new rebuild could not start while that one
was running. A reproduction under normal load ran for 90 s without the problem. Rebuilds
slower than 5 s are now logged.

Redis memory: a trip record takes about 210 bytes. A replay up to 18:30 (440k rides) uses
110 MB in total, and a full day about 150 MB, inside the 384 MB limit. Records expire 6 hours
after their last update.

## When is a trip "delayed"?

The first rule was a guess: delayed once a leg runs 15% plus 2 minutes past the ETA. Measured
on held-out trips, it would flag **28%** of all trips at some point. That is too many alerts
for dispatchers to act on.

The rule is now calibrated in the same way as the Week 6 demand intervals
([week6_hardening.md](week6_hardening.md)), with `make eta-delay` (`ml/eta_delay.py`):

- The score is the ratio of actual to predicted duration, not the difference in seconds,
  because errors grow with trip length.
- The threshold is the split-conformal 90% quantile of that ratio, computed separately for
  each band of predicted duration (Mondrian). Short trips overrun proportionally more: the 90%
  ratio is **1.55** under 10 minutes and **1.26** above 40.
- Calibration uses the first half of 5,000 held-out test trips (2025-03-16 to 03-23). The
  rule is measured on the second half (03-23 to 03-31).

Share of held-out trips flagged as delayed (target: 10%):

| Rule | All | < 10 min | 10–20 min | 20–40 min | > 40 min |
|---|---|---|---|---|---|
| Fixed: 1.15× | 28.4% | 33.1% | 28.0% | 24.6% | 26.0% |
| One quantile for all trips | 11.5% | 16.7% | 11.1% | 7.5% | 7.1% |
| **Per-band quantile (shipped)** | **12.0%** | **10.8%** | **12.4%** | **11.8%** | 16.5% (n = 127) |

The per-band rule gives every band about the same alert rate. The one global quantile looks
fine overall but over-alerts on short trips and under-alerts on long ones. The shipped rule
flags 12.0% where 10% was targeted, which suggests some drift between the two halves of the
test window. The > 40 min band has only 127 test trips.

On the replay day itself the rule flags **15.4%** of the 26,495 completed trips that have both
a pickup and a drop-off time (23% of trips under 10 minutes). Two causes are possible, and this
check doesn't separate them:

1. The stream applies only each driver's latest event per 10-second micro-batch. A trip
   therefore gets both timestamps only when its pickup and drop-off land in different batches,
   which favours trips that ran long, especially short ones.
2. The replay day, 17 March, is St. Patrick's Day, with a parade on Fifth Avenue.

At any moment about **3%** of driving drivers are flagged (about 6% with the fixed rule),
because a trip is flagged only after it passes its threshold.

## Tests

- `tests/unit/test_fleet.py`, 22 tests:
  - identities are stable and labelled synthetic
  - counts and status filters, search by name, plate and zone
  - a driver halfway through a trip sits at the midpoint; a late trip stops short of the drop-off
  - a driver heading to the pickup moves from their zone to the pickup point
  - an expired trip record keeps the driver in their zone
  - ETAs are predicted once per leg
  - the stale snapshot is served while one rebuild runs; a stuck rebuild is replaced, and its late result is discarded
  - the Lua reader returns `None` for missing fields
  - the stream writes and stamps trip records, and ignores out-of-order events
  - the per-band calibration gives every band about the same alert rate on synthetic data
- `make api-smoke` checks the fleet endpoints, including that every position is inside NYC.
- The console's CI job runs lint (oxlint), a type check (tsc) and a production build.

## Limits

- Positions are inferred, not tracked: the point inside a zone and the straight-line route
  are illustrative. With real GPS, `/fleet/positions` would serve the reported points and the
  rest would be unchanged.
- Markers jump when the stream applies a micro-batch (every 10 s, which is 10 replay minutes at
  60×). Animating between snapshots on the client would smooth this.
- Driving to the pickup uses the trip-duration model for the same zone pair. It wasn't trained
  on empty driving.
- Dispatch instructions are recorded but not acted on. Feeding them back into the simulator
  would close the loop and is the natural next step after `ml/policy_eval.py`.
- Search scans all drivers in Python (about 20 ms at 20,000). A larger fleet would need an index.
