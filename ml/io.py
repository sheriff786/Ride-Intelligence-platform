"""Read and write lake Parquet from pandas (no Spark needed for model-sized tables).

Gold tables and feature tables are small (tens of MB), so the training jobs read them
straight from R2 with boto3 + pyarrow. Writes go through the storage budget like every
other lake write.
"""
from __future__ import annotations

import io

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from common import lake, storage_budget


def read_parquet(prefix: str, columns: list[str] | None = None, filters=None) -> pd.DataFrame:
    """Read every Parquet file under prefix (Hive partitions year=/month= become columns)."""
    s3, bucket = lake.client(), lake.settings().bucket
    tables = []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix.rstrip("/") + "/"):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if not key.endswith(".parquet") or "/." in key or "/_" in key:
                continue
            body = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
            table = pq.read_table(io.BytesIO(body), columns=columns, filters=filters)
            for part in key.split("/"):
                if "=" in part:
                    name, value = part.split("=", 1)
                    if columns is None or name in columns:
                        table = table.append_column(name, pa.array([int(value)] * table.num_rows, pa.int32()))
            tables.append(table)
    if not tables:
        raise FileNotFoundError(f"no Parquet files under s3://{bucket}/{prefix}")
    return pa.concat_tables(tables, promote_options="default").to_pandas()


def write_parquet(df: pd.DataFrame, key: str, *, what: str) -> int:
    """Write one Parquet object (zstd), checked against the storage cap first."""
    buf = io.BytesIO()
    df.to_parquet(buf, index=False, compression="zstd")
    data = buf.getvalue()
    storage_budget.reserve(len(data), replaces_prefix=key, what=what)
    lake.client().put_object(Bucket=lake.settings().bucket, Key=key, Body=data)
    return len(data)
