"""Validate an HVFHV Parquet file's schema before it is landed in Bronze.

The TLC warns that schemas change between years (2025 added cbd_congestion_fee, for
example), so the contract has three tiers:
  * required columns: missing, or of the wrong type family -> the file is rejected
  * known optional columns: may be absent (older years) -> fine
  * unknown columns: accepted, but recorded as a warning so schema drift is visible
Only Parquet metadata is read, not the rows.
"""
from __future__ import annotations

import hashlib
import pathlib
from dataclasses import dataclass, field

import pyarrow as pa
import pyarrow.parquet as pq

_FAMILIES = {
    "timestamp": pa.types.is_timestamp,
    "integer": pa.types.is_integer,
    "floating": lambda t: pa.types.is_floating(t) or pa.types.is_decimal(t),
    "string": lambda t: pa.types.is_string(t) or pa.types.is_large_string(t),
}

REQUIRED: dict[str, str] = {
    "hvfhs_license_num": "string",
    "request_datetime": "timestamp",
    "pickup_datetime": "timestamp",
    "dropoff_datetime": "timestamp",
    "PULocationID": "integer",
    "DOLocationID": "integer",
    "trip_miles": "floating",
    "trip_time": "integer",
    "base_passenger_fare": "floating",
}

OPTIONAL: dict[str, str] = {
    "dispatching_base_num": "string",
    "originating_base_num": "string",
    "on_scene_datetime": "timestamp",
    "tolls": "floating",
    "bcf": "floating",
    "sales_tax": "floating",
    "congestion_surcharge": "floating",
    "airport_fee": "floating",
    "tips": "floating",
    "driver_pay": "floating",
    "shared_request_flag": "string",
    "shared_match_flag": "string",
    "access_a_ride_flag": "string",
    "wav_request_flag": "string",
    "wav_match_flag": "string",
    "cbd_congestion_fee": "floating",
}


@dataclass
class SchemaReport:
    ok: bool
    row_count: int
    fingerprint: str
    columns: dict[str, str]
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def check_schema(schema: pa.Schema, row_count: int = 0) -> SchemaReport:
    columns = {f.name: str(f.type) for f in schema}
    errors, warnings = [], []

    for name, family in {**REQUIRED, **OPTIONAL}.items():
        if name not in columns:
            if name in REQUIRED:
                errors.append(f"missing required column {name}")
            continue
        if not _FAMILIES[family](schema.field(name).type):
            msg = f"{name}: expected {family}, found {columns[name]}"
            (errors if name in REQUIRED else warnings).append(msg)

    for name in columns:
        if name not in REQUIRED and name not in OPTIONAL:
            warnings.append(f"new column not in the contract: {name} ({columns[name]})")

    canonical = "|".join(f"{k}:{v}" for k, v in sorted(columns.items()))
    fingerprint = hashlib.sha256(canonical.encode()).hexdigest()[:16]
    return SchemaReport(not errors, row_count, fingerprint, columns, errors, warnings)


def validate_parquet(path: pathlib.Path) -> SchemaReport:
    meta = pq.ParquetFile(path)
    return check_schema(meta.schema_arrow, meta.metadata.num_rows)
