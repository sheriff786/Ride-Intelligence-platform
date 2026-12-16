"""Event contract for the real-time path: what the simulator produces and the stream accepts.

Two event types, JSON, UTF-8, one per Kafka message:

  ride_requested   topic ride-requests, key = pickup zone id
  driver_status    topic driver-status, key = driver id

`event_time` is when it happened (UTC, ISO-8601 with Z): windows and watermarks use it.
An event that fails `validate()` goes to the dead-letter topic with the reason; it never
stops the pipeline. The Spark job applies the same rules (streaming/spark/zone_stream.py).
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

SCHEMA_VERSION = 1
MIN_ZONE, MAX_ZONE = 1, 263
DRIVER_STATUSES = ("available", "en_route", "on_trip", "offline")

RIDE_FIELDS = {"schema_version": int, "event_type": str, "event_id": str, "event_time": str,
               "ride_id": str, "pickup_zone_id": int, "dropoff_zone_id": int,
               "shared_request": bool, "wav_request": bool}
DRIVER_FIELDS = {"schema_version": int, "event_type": str, "event_id": str, "event_time": str,
                 "driver_id": str, "status": str, "zone_id": int, "ride_id": (str, type(None))}


def iso(ts: datetime) -> str:
    return ts.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def ride_requested(event_id: str, ts: datetime, ride_id: str, pickup: int, dropoff: int,
                   shared: bool = False, wav: bool = False) -> dict:
    return {"schema_version": SCHEMA_VERSION, "event_type": "ride_requested", "event_id": event_id,
            "event_time": iso(ts), "ride_id": ride_id, "pickup_zone_id": int(pickup),
            "dropoff_zone_id": int(dropoff), "shared_request": bool(shared), "wav_request": bool(wav)}


def driver_status(event_id: str, ts: datetime, driver_id: str, status: str, zone: int,
                  ride_id: str | None = None) -> dict:
    return {"schema_version": SCHEMA_VERSION, "event_type": "driver_status", "event_id": event_id,
            "event_time": iso(ts), "driver_id": driver_id, "status": status, "zone_id": int(zone),
            "ride_id": ride_id}


def validate(raw: bytes | str) -> tuple[dict | None, str | None]:
    """(event, None) if valid, else (None, reason)."""
    try:
        event = json.loads(raw)
    except (ValueError, UnicodeDecodeError):
        return None, "malformed_json"
    if not isinstance(event, dict):
        return None, "not_an_object"
    fields = {"ride_requested": RIDE_FIELDS, "driver_status": DRIVER_FIELDS}.get(event.get("event_type"))
    if fields is None:
        return None, "unknown_event_type"
    for name, typ in fields.items():
        if name not in event:
            return None, f"missing_{name}"
        value = event[name]
        if not isinstance(value, typ) or (typ is int and isinstance(value, bool)):
            return None, f"bad_type_{name}"
    if event["schema_version"] != SCHEMA_VERSION:
        return None, "unsupported_schema_version"
    try:
        datetime.fromisoformat(event["event_time"].replace("Z", "+00:00"))
    except ValueError:
        return None, "bad_event_time"
    zones = ([event["pickup_zone_id"]] if event["event_type"] == "ride_requested" else [event["zone_id"]])
    if not all(MIN_ZONE <= z <= MAX_ZONE for z in zones):
        return None, "zone_out_of_range"
    if event["event_type"] == "driver_status" and event["status"] not in DRIVER_STATUSES:
        return None, "unknown_status"
    return event, None
