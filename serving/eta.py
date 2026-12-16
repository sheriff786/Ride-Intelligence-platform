"""Trip-duration (ETA) predictions for ride requests."""
from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

from serving import online_features as OF
from serving.model_store import LoadedModel

MIN_SEC = 60


def predict(model: LoadedModel, requests: list[dict]) -> list[dict]:
    """requests: [{pickup_zone_id, dropoff_zone_id, request_time (aware datetime), shared_request}]."""
    df = pd.DataFrame({
        "pickup_zone_id": [q["pickup_zone_id"] for q in requests],
        "dropoff_zone_id": [q["dropoff_zone_id"] for q in requests],
        "shared_request": [bool(q.get("shared_request", False)) for q in requests],
        "request_local": [_local(q["request_time"]) for q in requests],
    })
    rows = OF.eta_rows(model, df)
    seconds = np.clip(model.predict(rows), MIN_SEC, None)
    out = []
    for q, sec, (_, x) in zip(requests, seconds, rows.iterrows()):
        hist = x["od_hour_mean_duration"] if pd.notna(x["od_hour_mean_duration"]) else x["od_mean_duration"]
        out.append({
            "pickup_zone_id": q["pickup_zone_id"], "dropoff_zone_id": q["dropoff_zone_id"],
            "eta_seconds": int(round(float(sec))), "eta_minutes": round(float(sec) / 60, 1),
            "historical_mean_seconds": None if pd.isna(hist) else int(round(float(hist))),
            "zone_pair_trips_in_history": int(x["od_trips"]),
            "straight_line_km": round(float(x["centroid_km"]), 2),
        })
    return out


def _local(ts: datetime) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    t = t.tz_localize("UTC") if t.tzinfo is None else t
    return t.tz_convert(OF.TZ).tz_localize(None)
