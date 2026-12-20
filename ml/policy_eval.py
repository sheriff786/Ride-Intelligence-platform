"""Offline evaluation of driver repositioning: does a better forecast serve more riders?

Replays every real ride request of a day (the same input as streaming.simulator) through
the simulator's matching rule, with a synthetic fleet, under several policies for what a
driver does after a drop-off:

    stay                          wait where the trip ended (what the simulator does today)
    greedy / model                go to the best zone by the API's ranking rule, using the
                                  demand_h1 forecast; every driver decides alone
    coordinated / model           same, but drivers already on their way to a zone count as
                                  supply there, so many drivers are not sent to one hotspot
    coordinated / baseline        coordinated, with the best non-ML forecast instead
                                  (zone x weekday x slot training mean)
    coordinated / oracle          coordinated, with the actual demand: the ceiling for a
                                  perfect forecast

Ranking rule (serving/ranking.py): among the `ranking.candidate_zones` nearest zones,
score = shortfall / (1 + travel_minutes / travel_penalty_minutes), shortfall = max(forecast
for the current slot - free drivers, 0). A repositioning driver is unavailable while it
drives (straight-line distance at `travel_speed_kmh`).

Every policy sees the same requests, fleet size and starting positions (one seed): the
differences come from the policy only. The replay day is in the ML test window.

    python -m ml.policy_eval                         configs/streaming.yaml replay day + fleet size
    python -m ml.policy_eval --drivers 16000 20000   fleet-size sensitivity
"""
from __future__ import annotations

import argparse
import heapq
import json
import random
import time
from collections import Counter
from datetime import timedelta

import numpy as np
import pandas as pd

from common import lake
from common.config import ROOT
from ml import io as lake_io
from serving import model_store, ranking
from streaming.settings import cfg as stream_cfg
from streaming.simulator import Fleet, load_day, nearest_zones, ride_times

SLOT_SEC = 15 * 60
N_ZONES = 266                                          # zone ids index arrays directly

POLICIES = [
    ("stay", None, False),
    ("greedy / model", "model", False),
    ("coordinated / model", "model", True),
    ("coordinated / baseline", "baseline", True),
    ("coordinated / oracle", "oracle", True),
]


# ------------------------------------------------------------------ forecasts for the day
def day_forecasts(day: str, model_name: str = "demand_h1") -> tuple[dict[str, np.ndarray], int, dict]:
    """(slot x zone) arrays of the model forecast, the best baseline and the actual demand
    for the 96 slots of the local day, plus the first slot (UTC epoch s) and accuracy stats."""
    model = model_store.load(model_name)
    folder = model.meta["feature_table"].rsplit("/", 1)[0]
    df = lake_io.read_parquet(folder, columns=sorted({*model.features, "requests", "slot_start_local", "slot_start_utc"}))
    local = pd.to_datetime(df["slot_start_local"])
    df = df[local.dt.strftime("%Y-%m-%d") == day].reset_index(drop=True)
    if df.empty:
        raise ValueError(f"no feature rows for {day}")
    df["model"] = np.clip(model.predict(df), 0, None)
    epoch = (pd.to_datetime(df["slot_start_utc"]) - pd.Timestamp(0)) // pd.Timedelta("1s")
    first = int(epoch.min())
    si = ((epoch - first) // SLOT_SEC).to_numpy()
    n_slots = int(si.max()) + 1
    out = {}
    for name, col in (("model", "model"), ("baseline", "zone_dow_slot_mean_train"), ("oracle", "requests")):
        arr = np.zeros((n_slots, N_ZONES), dtype=np.float32)
        arr[si, df["zone_id"].to_numpy(int)] = df[col].to_numpy(np.float32)
        out[name] = arr
    y = df["requests"].to_numpy(float)
    acc = {k: round(float(np.abs(y - df[c].to_numpy(float)).mean()), 3)
           for k, c in (("model", "model"), ("baseline", "zone_dow_slot_mean_train"))}
    return out, first, {"day_mae": acc, "model": model_name, "version": model.version}


# ------------------------------------------------------------------ one simulated day
class Repositioner:
    """The ranking rule on arrays: candidate zones, travel minutes and scores per drop-off."""

    def __init__(self, zones: pd.DataFrame):
        r = model_store.cfg()["ranking"]
        dist = ranking.distance_matrix(ranking.zones_key(zones))
        self.cand = np.zeros((N_ZONES, r["candidate_zones"]), dtype=np.int64)
        self.minutes = np.zeros((N_ZONES, r["candidate_zones"]), dtype=np.float64)
        self.valid = np.zeros(N_ZONES, dtype=bool)
        for z in dist.index:
            near = dist.loc[z].nsmallest(r["candidate_zones"])
            self.cand[z], self.minutes[z] = near.index.to_numpy(int), near.to_numpy() / r["travel_speed_kmh"] * 60
            self.valid[z] = True
        self.penalty = r["travel_penalty_minutes"]
        self.km = dist

    def choose(self, zone: int, forecast_row: np.ndarray, supply: np.ndarray) -> tuple[int, float]:
        """(target zone, travel minutes); (zone, 0) means stay."""
        if not self.valid[zone]:
            return zone, 0.0
        c = self.cand[zone]
        score = ranking.score(forecast_row[c], supply[c], self.minutes[zone], self.penalty)
        best = int(np.argmax(score))
        if score[best] <= 0 or c[best] == zone:
            return zone, 0.0
        return int(c[best]), float(self.minutes[zone][best])


def simulate(df: pd.DataFrame, zones: pd.DataFrame, nearest: dict, rep: Repositioner, drivers: int,
             forecast: np.ndarray | None, coordinated: bool, first_slot: int, seed: int) -> dict:
    rng = random.Random(seed)
    fleet = Fleet(nearest)
    t0 = df["request_ts"].iloc[0].floor("15min")
    first_hour = df[df["request_ts"] < t0 + timedelta(hours=1)]["pickup_zone_id"].to_numpy()
    for i in range(drivers):
        fleet.place(f"D{i:05d}", int(first_hour[rng.randrange(len(first_hour))]))

    free = np.zeros(N_ZONES, dtype=np.float64)        # free drivers per zone (mirror of fleet.free)
    for z, ids in fleet.free.items():
        free[z] = len(ids)
    inbound = np.zeros(N_ZONES, dtype=np.float64)     # repositioning drivers on their way
    pending: list[tuple] = []                         # (time, seq, kind, driver, zone)
    seq = 0
    st = Counter()
    deadhead_min = 0.0
    pickup_km = 0.0

    def become_free(when, did, zone):
        nonlocal seq, deadhead_min
        if forecast is not None:
            slot = int(min(max((when.timestamp() - first_slot) // SLOT_SEC, 0), len(forecast) - 1))
            supply = free + inbound if coordinated else free
            target, minutes = rep.choose(zone, forecast[slot], supply)
            if target != zone:
                st["repositions"] += 1
                deadhead_min += minutes
                inbound[target] += 1
                seq += 1
                heapq.heappush(pending, (when + timedelta(minutes=minutes), seq, "arrive", did, target))
                return
        fleet.place(did, zone)
        free[zone] += 1

    def flush_until(ts):
        while pending and pending[0][0] <= ts:
            when, _, kind, did, zone = heapq.heappop(pending)
            if kind == "arrive":
                inbound[zone] -= 1
                fleet.place(did, zone)
                free[zone] += 1
            else:                                     # drop-off
                become_free(when, did, zone)

    for row in df.itertuples(index=False):
        ts = row.request_ts
        flush_until(ts)
        zone = int(row.pickup_zone_id)
        st["requests"] += 1
        match = fleet.match(zone)
        if match is None:
            st["unserved"] += 1
            continue
        did, from_zone = match
        free[from_zone] -= 1
        st["served"] += 1
        st["same_zone_match"] += from_zone == zone
        if from_zone != zone and from_zone in rep.km.index and zone in rep.km.columns:
            pickup_km += float(rep.km.at[from_zone, zone])
        _, dropoff = ride_times(row)
        drop_zone = int(row.dropoff_zone_id) if 1 <= row.dropoff_zone_id <= 263 else zone
        seq += 1
        heapq.heappush(pending, (dropoff, seq, "dropoff", did, drop_zone))

    return {"requests": st["requests"], "served": st["served"], "unserved": st["unserved"],
            "unserved_rate": round(st["unserved"] / st["requests"], 4),
            "same_zone_match_rate": round(st["same_zone_match"] / max(st["served"], 1), 4),
            "mean_pickup_km": round(pickup_km / max(st["served"], 1), 3),
            "repositions": st["repositions"],
            "mean_reposition_minutes": round(deadhead_min / max(st["repositions"], 1), 2)}


def main() -> None:
    p = argparse.ArgumentParser(prog="python -m ml.policy_eval")
    p.add_argument("--day", default=stream_cfg()["replay"]["days"][0], help="New York local day (replay data)")
    p.add_argument("--drivers", type=int, nargs="*", help=f"fleet sizes (default {stream_cfg()['fleet']['drivers']})")
    p.add_argument("--seed", type=int, default=stream_cfg()["replay"]["seed"])
    args = p.parse_args()
    sizes = args.drivers or [stream_cfg()["fleet"]["drivers"]]

    zones = lake_io.read_parquet(lake.SILVER_ZONES)
    nearest = nearest_zones(zones, stream_cfg()["fleet"]["match_radius_zones"])
    rep = Repositioner(zones)
    df = load_day(args.day)
    forecasts, first_slot, acc = day_forecasts(args.day)
    print(f"{args.day}: {len(df):,} requests; forecast MAE on the day: model {acc['day_mae']['model']}, "
          f"baseline {acc['day_mae']['baseline']}", flush=True)

    results = []
    for n in sizes:
        for name, source, coord in POLICIES:
            t = time.monotonic()
            res = simulate(df, zones, nearest, rep, n, forecasts.get(source) if source else None, coord,
                           first_slot, args.seed)
            results.append({"drivers": n, "policy": name, **res, "sim_sec": round(time.monotonic() - t, 1)})
            print(f"  {n:>6} drivers  {name:24} unserved {res['unserved_rate']:6.2%}  "
                  f"repositions {res['repositions']:>7,}  same-zone match {res['same_zone_match_rate']:.1%}  "
                  f"pickup {res['mean_pickup_km']:.2f} km  ({results[-1]['sim_sec']}s)", flush=True)

    for n in sizes:
        rows = {r["policy"]: r for r in results if r["drivers"] == n}
        stay = rows["stay"]["unserved"]
        for r in rows.values():
            r["unserved_reduction_vs_stay"] = round(1 - r["unserved"] / stay, 4) if stay else None
            r["extra_rides_served_vs_stay"] = r["served"] - rows["stay"]["served"]
    report = {"day": args.day, "seed": args.seed, "forecast": acc, "ranking": model_store.cfg()["ranking"],
              "results": results}
    out = ROOT / "reports" / "ml" / "policy_eval.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n{'drivers':>7}  {'policy':24} {'unserved':>9} {'vs stay':>8} {'extra rides':>11}")
    for r in results:
        print(f"{r['drivers']:>7}  {r['policy']:24} {r['unserved_rate']:>9.2%} {r['unserved_reduction_vs_stay']:>8.1%} "
              f"{r['extra_rides_served_vs_stay']:>11,}")
    print(f"report: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
