"""Fleet view: every driver's state, map position and trip, for the React fleet console.

What is real and what is made up:

  real       status, zone, status time and ride of each driver (Redis driver:{id}, written by
             the stream from the simulator's events); pickup and drop-off zone of each ride
             (Redis trip:{ride_id}); trip time predicted by the ETA model.
  synthetic  names, plates, vehicles and ratings (the TLC data has no driver identities), and
             the exact point inside a zone: the stream only knows zones, so each driver gets
             a fixed random point inside the zone polygon, and a busy driver is placed on the
             straight line between the two zone points at the share of the predicted trip
             time that has passed.

On time / delayed: a leg (driving to the pickup, or the trip itself) is delayed once its
elapsed time passes what 90% of comparable trips take: predicted * q, with q calibrated per
band of predicted duration on held-out trips (ml/eta_delay.py, reports/ml/eta_delay_rule.json).
Without that file a fixed factor is used and the API says so. Progress is capped at
PROGRESS_CAP, so a late driver stops short of the drop-off instead of past it.

The snapshot of all drivers is rebuilt at most every `refresh_seconds`, on a background
thread: a request never waits for it (except the very first) and gets the last snapshot
(stale-while-revalidate). A rebuild that runs past BUILD_TIMEOUT_SEC is given up on and a
new one starts; generations keep a late result from overwriting a newer snapshot. The API
gives this code its own Redis client with a socket timeout, so a lost reply can't block it. Driver states come from Redis in one Lua call per 5,000 drivers,
returned as one string: pipelining 20k HMGETs spent 80% of the build packing and parsing
commands in Python. ETAs are computed once per ride and leg.
"""
from __future__ import annotations

import functools
import hashlib
import json
import random
import threading
import time
from dataclasses import dataclass, field

import logging

import numpy as np
import pandas as pd

from ml import eta_delay
from serving import online_features as OF
from serving.model_store import LoadedModel

log = logging.getLogger(__name__)

POINTS_PER_ZONE = 48
FALLBACK_RULE = {"level": None, "band_edges_sec": [0], "ratio_q": [1.4], "source": "fallback: fixed 1.4x"}
PROGRESS_CAP = 0.97
MAX_ZONE = 265
STATUS_CODE = {"available": 0, "en_route": 1, "on_trip": 2, "offline": 3}
DRIVING = ("en_route", "on_trip")
BUILD_TIMEOUT_SEC = 30          # a background rebuild older than this is given up on
SLOW_BUILD_SEC = 5
STATE_CHUNK = 5000              # drivers per Lua call: each call blocks Redis for a few ms

# ARGV = driver ids. One line per driver: status|zone_id|event_ms|ride_id (empty when missing).
DRIVER_STATES_LUA = """
local out = {}
for i, id in ipairs(ARGV) do
  local v = redis.call('HMGET', 'driver:' .. id, 'status', 'zone_id', 'event_ms', 'ride_id')
  out[i] = (v[1] or '') .. '|' .. (v[2] or '') .. '|' .. (v[3] or '') .. '|' .. (v[4] or '')
end
return table.concat(out, '\\n')
"""

FIRST = ["Aisha", "Carlos", "Mei", "Dmitri", "Fatima", "Jamal", "Priya", "Luis", "Sofia", "Kwame",
         "Elena", "Omar", "Grace", "Hiro", "Nadia", "Andre", "Leila", "Tomas", "Yara", "Marcus",
         "Ana", "Ibrahim", "Chloe", "Ravi", "Zainab", "Diego", "Hana", "Samuel", "Irina", "Kofi",
         "Lucia", "Arjun", "Maya", "Viktor", "Amara", "Jose", "Noor", "Daniel", "Rosa", "Tariq"]
LAST = ["Rahman", "Gomez", "Chen", "Petrov", "Haddad", "Williams", "Patel", "Martinez", "Rossi",
        "Mensah", "Novak", "Farouk", "Kim", "Tanaka", "Ahmed", "Johnson", "Karimi", "Silva", "Costa",
        "Brown", "Lopez", "Okafor", "Nguyen", "Singh", "Hussain", "Ramirez", "Sato", "Cohen", "Ivanova",
        "Boateng", "Fernandez", "Sharma", "Levi", "Popescu", "Diallo", "Torres", "Khan", "Murphy",
        "Reyes", "Aziz"]
VEHICLES = [("Toyota Camry", "Standard", 4), ("Honda Accord", "Standard", 4), ("Toyota Prius", "Standard", 4),
            ("Hyundai Sonata", "Standard", 4), ("Nissan Rogue", "Standard", 4), ("Kia Niro EV", "Green", 4),
            ("Tesla Model 3", "Green", 4), ("Toyota Highlander", "XL", 6), ("Honda Odyssey", "XL", 6),
            ("Ford Transit", "WAV", 5)]
COLORS = ["Black", "White", "Silver", "Gray", "Blue", "Red"]


def _rng(*parts) -> random.Random:
    return random.Random(int(hashlib.md5(":".join(map(str, parts)).encode()).hexdigest()[:12], 16))


@functools.lru_cache(maxsize=100_000)
def _point_index(driver_id: str) -> int:
    return _rng("pt", driver_id).randrange(POINTS_PER_ZONE)


def profile(driver_id: str) -> dict:
    """The synthetic identity of a driver: stable for an id, nothing real behind it."""
    g = _rng("profile", driver_id)
    first, last = g.choice(FIRST), g.choice(LAST)
    model, kind, seats = VEHICLES[g.randrange(len(VEHICLES))]
    return {"driver_id": driver_id, "name": f"{first} {last}", "initials": first[0] + last[0],
            "plate": f"T{g.randrange(100000, 999999)}C", "vehicle": model, "vehicle_color": g.choice(COLORS),
            "service": kind, "seats": seats, "rating": round(g.uniform(4.6, 5.0), 2),
            "phone_masked": f"+1 (•••) •••-{g.randrange(1000, 9999)}", "synthetic": True}


# ------------------------------------------------------------------ zone geometry
@dataclass
class ZoneGeometry:
    points: np.ndarray          # (MAX_ZONE + 1, POINTS_PER_ZONE, 2) lon, lat inside each zone
    geojson: dict               # simplified polygons for the map


def zone_geometry(simplify_deg: float = 0.0003) -> ZoneGeometry:
    from shapely import wkt
    from shapely.geometry import MultiPolygon, Point, mapping
    from shapely.prepared import prep

    z = OF.zones()
    pts = np.zeros((MAX_ZONE + 1, POINTS_PER_ZONE, 2))
    pts[:, :, 0], pts[:, :, 1] = -73.98, 40.75                    # unknown zones: midtown
    features = []
    for row in z.itertuples():
        zid = int(row.zone_id)
        if not 1 <= zid <= MAX_ZONE:
            continue
        if np.isfinite(row.centroid_lon) and np.isfinite(row.centroid_lat):
            pts[zid, :, 0], pts[zid, :, 1] = row.centroid_lon, row.centroid_lat
        if not isinstance(row.geometry_wkt, str) or not row.geometry_wkt:
            continue
        shape = wkt.loads(row.geometry_wkt)
        inside, g = prep(shape), _rng("zone", zid)
        minx, miny, maxx, maxy = shape.bounds
        got, tries = [], 0
        while len(got) < POINTS_PER_ZONE and tries < POINTS_PER_ZONE * 200:
            p = (g.uniform(minx, maxx), g.uniform(miny, maxy))
            tries += 1
            if inside.contains(Point(p)):
                got.append(p)
        if got:
            pts[zid, :len(got)] = got
            pts[zid, len(got):] = got[0]
        simple = shape.simplify(simplify_deg, preserve_topology=True)
        polys = list(simple.geoms) if isinstance(simple, MultiPolygon) else [simple]
        geom = mapping(MultiPolygon([p for p in polys if not p.is_empty]))
        features.append({"type": "Feature", "properties": {
            "zone_id": zid, "zone_name": row.zone_name, "borough": row.borough},
            "geometry": _round(geom)})
    return ZoneGeometry(pts, {"type": "FeatureCollection", "features": features})


def _round(geom: dict) -> dict:
    def r(c):
        return [round(c[0], 5), round(c[1], 5)] if isinstance(c[0], float) else [r(x) for x in c]
    return {"type": geom["type"], "coordinates": r(geom["coordinates"])}


# ------------------------------------------------------------------ snapshot
@dataclass
class Snapshot:
    now_ms: int
    built_ms: int
    ids: list[str]
    status: list[str]
    zone: np.ndarray            # current zone (en_route: where the driver was matched)
    since_ms: np.ndarray        # time of the latest status
    ride: list[str]
    lon: np.ndarray
    lat: np.ndarray
    progress: np.ndarray        # share of the current leg done (nan when idle)
    eta_ms: np.ndarray          # predicted end of the current leg (0 when idle or unknown)
    delayed: np.ndarray         # bool
    target: np.ndarray          # zone the driver is heading to (0 when idle)
    trips: dict[str, dict] = field(default_factory=dict)
    index: dict[str, int] = field(default_factory=dict)

    def counts(self) -> dict:
        s = pd.Series(self.status).value_counts().to_dict()
        busy = np.isin(np.array(self.status), DRIVING)
        return {"all": len(self.ids), "driving": int(busy.sum()), "available": int(s.get("available", 0)),
                "en_route": int(s.get("en_route", 0)), "on_trip": int(s.get("on_trip", 0)),
                "offline": int(s.get("offline", 0)), "delayed": int((self.delayed & busy).sum())}


class Fleet:
    def __init__(self, geometry: ZoneGeometry, refresh_seconds: float = 2.0, ids_refresh_seconds: float = 60.0,
                 background: bool = True, delay_rule: dict | None = None):
        self.geo = geometry
        self.delay_rule = delay_rule or load_delay_rule()
        self.refresh_seconds, self.ids_refresh_seconds = refresh_seconds, ids_refresh_seconds
        self.background = background
        self._snap: Snapshot | None = None
        self._lock, self._building = threading.Lock(), threading.Lock()
        self._gen = self._stored_gen = 0
        self._build_started = 0.0                    # wall time of the running background rebuild
        self._ids: list[str] = []
        self._ids_ms = 0.0
        self._trips: dict[str, dict] = {}           # ride_id -> trip hash (+ cached leg ETAs)
        self._profiles: dict[str, dict] = {}

    # -------------------------------------------------------------- public
    def snapshot(self, r, eta_model: LoadedModel | None) -> Snapshot:
        snap = self._snap
        fresh = snap is not None and time.time() * 1000 - snap.built_ms < self.refresh_seconds * 1000
        if fresh:
            return snap
        if snap is None or not self.background:
            with self._building:                      # first snapshot (or tests): build in the request
                if self._snap is None or not self.background:
                    self._store(self._next_gen(), self._build(r, eta_model))
            return self._snap
        with self._lock:
            started = self._build_started
            if started and time.time() - started < BUILD_TIMEOUT_SEC:
                return snap                           # a rebuild is running: serve the last snapshot
            if started:
                log.warning("fleet snapshot rebuild running for %.0f s: starting another", time.time() - started)
            self._build_started, gen = time.time(), self._next_gen()
        threading.Thread(target=self._rebuild, args=(r, eta_model, gen), daemon=True, name="fleet-snapshot").start()
        return snap

    def _next_gen(self) -> int:
        self._gen += 1
        return self._gen

    def _store(self, gen: int, snap: Snapshot) -> None:
        """Keep the newest generation: a rebuild that was given up on must not overwrite a later one."""
        with self._lock:
            if gen >= self._stored_gen:
                self._snap, self._stored_gen = snap, gen

    def _rebuild(self, r, eta_model, gen: int) -> None:
        t0 = time.time()
        try:
            self._store(gen, self._build(r, eta_model))
        except Exception:                             # keep serving the last snapshot
            log.exception("fleet snapshot rebuild failed")
        finally:
            seconds = time.time() - t0
            if seconds > SLOW_BUILD_SEC:
                log.warning("fleet snapshot rebuild took %.1f s", seconds)
            with self._lock:
                if self._gen == gen:
                    self._build_started = 0.0

    def profile(self, driver_id: str) -> dict:
        p = self._profiles.get(driver_id)
        if p is None:
            p = self._profiles[driver_id] = profile(driver_id)
        return p

    # -------------------------------------------------------------- build
    def _driver_ids(self, r) -> list[str]:
        if not self._ids or time.time() - self._ids_ms > self.ids_refresh_seconds:
            self._ids = sorted(k.split(":", 1)[1] for k in r.scan_iter("driver:*", count=5000))
            self._ids_ms = time.time()
        return self._ids

    def _build(self, r, eta_model: LoadedModel | None) -> Snapshot:
        now = OF.now_ms(r)
        ids = self._driver_ids(r)
        rows = read_states(r, ids)
        n = len(ids)
        status = [x[0] or "offline" for x in rows]
        zone = np.array([int(x[1] or 0) for x in rows], dtype=np.int32)
        since = np.array([int(x[2] or 0) for x in rows], dtype=np.int64)
        ride = [x[3] or "" for x in rows]

        busy_rides = [rd for rd, s in zip(ride, status) if s in DRIVING and rd]
        self._load_trips(r, busy_rides)
        self._predict_legs(eta_model, [(rd, s, z, t) for rd, s, z, t in zip(ride, status, zone, since)
                                       if s in DRIVING and rd in self._trips])

        start = np.array([self.idle_point(d, z) for d, z in zip(ids, zone)]).reshape(n, 2)
        end = start.copy()
        progress = np.full(n, np.nan)
        eta_ms = np.zeros(n, dtype=np.int64)
        delayed = np.zeros(n, dtype=bool)
        target = np.zeros(n, dtype=np.int32)
        for i in range(n):
            s = status[i]
            if s not in DRIVING:
                continue
            trip = self._trips.get(ride[i])
            if trip is None:
                continue
            if s == "on_trip":
                start[i] = trip["pickup_point"]
            end[i] = trip["pickup_point"] if s == "en_route" else trip["dropoff_point"]
            target[i] = trip["pickup_zone_id"] if s == "en_route" else trip["dropoff_zone_id"]
            leg = trip.get(f"leg_{s}")
            if leg is None:
                continue
            elapsed = max(now - since[i], 0) / 1000
            progress[i] = min(elapsed / max(leg, 60), PROGRESS_CAP)
            eta_ms[i] = since[i] + int(leg * 1000)
            delayed[i] = elapsed > trip[f"late_{s}"]
        p = np.nan_to_num(progress, nan=0.0)[:, None]
        pos = start + (end - start) * p
        self._forget_old_trips(set(busy_rides))
        return Snapshot(now, int(time.time() * 1000), ids, status, zone, since, ride,
                        pos[:, 0], pos[:, 1], progress, eta_ms, delayed, target,
                        trips=self._trips, index={d: i for i, d in enumerate(ids)})

    def idle_point(self, driver_id: str, zone: int) -> np.ndarray:
        return self.geo.points[min(max(int(zone), 0), MAX_ZONE), _point_index(driver_id)]

    def _ride_point(self, ride_id: str, end: str, zone: int) -> np.ndarray:
        return self.geo.points[min(max(zone, 0), MAX_ZONE), _rng(end, ride_id).randrange(POINTS_PER_ZONE)]

    def _load_trips(self, r, rides: list[str]) -> None:
        missing = [rd for rd in dict.fromkeys(rides) if rd not in self._trips]
        if not missing:
            return
        pipe = r.pipeline(transaction=False)
        for rd in missing:
            pipe.hmget(f"trip:{rd}", "pickup_zone_id", "dropoff_zone_id", "request_ms")
        for rd, (pu, do, req) in zip(missing, pipe.execute()):
            if pu is not None and do is not None:
                self._trips[rd] = {"pickup_zone_id": int(pu), "dropoff_zone_id": int(do),
                                   "request_ms": int(req or 0),
                                   "pickup_point": self._ride_point(rd, "pickup", int(pu)),
                                   "dropoff_point": self._ride_point(rd, "dropoff", int(do))}

    def _predict_legs(self, model: LoadedModel | None, legs: list[tuple]) -> None:
        """One ETA model call for every leg not predicted yet: (ride, status, from zone, start ms)."""
        todo = [(rd, s, z, t) for rd, s, z, t in legs if f"leg_{s}" not in self._trips[rd]]
        if not todo or model is None:
            return
        pu, do, when = [], [], []
        for rd, s, z, t in todo:
            trip = self._trips[rd]
            a, b = (int(z), trip["pickup_zone_id"]) if s == "en_route" else (trip["pickup_zone_id"], trip["dropoff_zone_id"])
            pu.append(a)
            do.append(b)
            when.append(t)
        local = pd.to_datetime(pd.Series(when), unit="ms", utc=True).dt.tz_convert(OF.TZ).dt.tz_localize(None)
        df = pd.DataFrame({"pickup_zone_id": pu, "dropoff_zone_id": do, "shared_request": False,
                           "request_local": local})
        seconds = np.clip(model.predict(OF.eta_rows(model, df)), 60, None)
        for (rd, s, _, _), sec in zip(todo, seconds):
            self._trips[rd][f"leg_{s}"] = float(sec)
        for (rd, s, _, _), late in zip(todo, eta_delay.late_after(seconds, self.delay_rule)):
            self._trips[rd][f"late_{s}"] = float(late)

    def _forget_old_trips(self, active: set[str]) -> None:
        if len(self._trips) > 4 * max(len(active), 1000):
            self._trips = {rd: t for rd, t in self._trips.items() if rd in active}


def load_delay_rule() -> dict:
    try:
        rule = json.loads(eta_delay.OUT.read_text())
        return {**rule, "source": f"calibrated on held-out trips ({rule['calibration']['n']:,})"}
    except (OSError, ValueError, KeyError):
        log.warning("no %s: delayed = 1.4x the predicted time", eta_delay.OUT.name)
        return FALLBACK_RULE


def read_states(r, ids: list[str]) -> list[list[str | None]]:
    """[status, zone_id, event_ms, ride_id] per driver id, None where missing."""
    rows = []
    for k in range(0, len(ids), STATE_CHUNK):
        chunk = ids[k:k + STATE_CHUNK]
        text = r.eval(DRIVER_STATES_LUA, 0, *chunk)
        lines = text.split("\n") if text else []
        rows += [[x or None for x in line.split("|")] for line in lines]
    return rows


# ------------------------------------------------------------------ views
def row(snap: Snapshot, i: int, fleet: Fleet, names: dict[int, str]) -> dict:
    """One driver as the list shows it."""
    s = snap.status[i]
    out = {**fleet.profile(snap.ids[i]), "status": s, "zone_id": int(snap.zone[i]),
           "zone_name": names.get(int(snap.zone[i]), ""), "since_ms": int(snap.since_ms[i]),
           "minutes_in_status": round(max(snap.now_ms - int(snap.since_ms[i]), 0) / 60000, 1),
           "lon": round(float(snap.lon[i]), 5), "lat": round(float(snap.lat[i]), 5), "trip": None}
    if s in DRIVING:
        trip = snap.trips.get(snap.ride[i])
        progress = snap.progress[i]
        out["trip"] = {
            "ride_id": snap.ride[i], "leg": "to_pickup" if s == "en_route" else "to_dropoff",
            "known": trip is not None,
            "pickup_zone_id": trip and trip["pickup_zone_id"], "dropoff_zone_id": trip and trip["dropoff_zone_id"],
            "pickup_zone_name": trip and names.get(trip["pickup_zone_id"], ""),
            "dropoff_zone_name": trip and names.get(trip["dropoff_zone_id"], ""),
            "progress": None if np.isnan(progress) else round(float(progress), 3),
            "eta_ms": int(snap.eta_ms[i]) or None,
            "minutes_left": round(max(int(snap.eta_ms[i]) - snap.now_ms, 0) / 60000, 1) if snap.eta_ms[i] else None,
            "on_time": None if np.isnan(progress) else not bool(snap.delayed[i]),
        }
    return out


def search(snap: Snapshot, fleet: Fleet, names: dict[int, str], status: str, q: str) -> np.ndarray:
    st = np.array(snap.status)
    if status == "driving":
        mask = np.isin(st, DRIVING)
    elif status == "delayed":
        mask = np.isin(st, DRIVING) & snap.delayed
    elif status in STATUS_CODE:
        mask = st == status
    else:
        mask = np.ones(len(st), dtype=bool)
    idx = np.flatnonzero(mask)
    q = q.strip().lower()
    if q:
        idx = np.array([i for i in idx if _matches(q, snap, i, fleet, names)], dtype=int)
    return idx


def _matches(q: str, snap: Snapshot, i: int, fleet: Fleet, names: dict[int, str]) -> bool:
    p = fleet.profile(snap.ids[i])
    return (q in snap.ids[i].lower() or q in p["name"].lower() or q in p["plate"].lower()
            or q in names.get(int(snap.zone[i]), "").lower())


def route(snap: Snapshot, i: int, fleet: Fleet) -> dict | None:
    """Straight-line legs for the map: where the driver came from, is, and is going."""
    s = snap.status[i]
    trip = snap.trips.get(snap.ride[i])
    if s not in DRIVING or trip is None:
        return None
    pt = lambda a: [round(float(a[0]), 5), round(float(a[1]), 5)]  # noqa: E731
    here = [round(float(snap.lon[i]), 5), round(float(snap.lat[i]), 5)]
    pickup, dropoff = pt(trip["pickup_point"]), pt(trip["dropoff_point"])
    if s == "en_route":
        start = pt(fleet.idle_point(snap.ids[i], int(snap.zone[i])))
        return {"done": [start, here], "todo": [here, pickup], "after": [pickup, dropoff],
                "start": start, "pickup": pickup, "dropoff": dropoff, "shape": "straight_line"}
    return {"done": [pickup, here], "todo": [here, dropoff], "after": None,
            "start": pickup, "pickup": pickup, "dropoff": dropoff, "shape": "straight_line"}
