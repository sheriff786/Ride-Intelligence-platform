"""The data lake: an S3-compatible bucket (SeaweedFS locally, Cloudflare R2 in the cloud) laid out as

    bronze/hvfhv/year=YYYY/month=MM/fhvhv_tripdata_YYYY-MM.parquet   source files, unchanged
    bronze/taxi_zones/                                              zone lookup + shapes
    silver/rides/year=YYYY/month=M/                                 canonical fact_rides
    silver/taxi_zones/                                              dim_taxi_zone (no geometry)
    gold/zone_demand/year=YYYY/month=M/                             zone x 15-min demand grid
    gold/od_aggregates/year=YYYY/month=M/                           origin x destination x 15 min
    reports/dq/<dataset>/<period>.json                              data-quality metrics

Credentials are LAKE_S3_*, passed explicitly: the AWS_* variables in .env.local belong
to Neon Object Storage and must never be picked up here.

    python -m common.lake init     create the bucket

Every write is capped by common.storage_budget (LAKE_MAX_GB, default 9 GB).
"""
from __future__ import annotations

import io
import json
import os
import pathlib
from dataclasses import dataclass

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

import common.config  # noqa: F401  loads .env / .env.local (LAKE_* for Cloudflare R2)

BRONZE_HVFHV = "bronze/hvfhv"
SILVER_RIDES = "silver/rides"
SILVER_ZONES = "silver/taxi_zones"
GOLD_ZONE_DEMAND = "gold/zone_demand"
GOLD_OD = "gold/od_aggregates"
DQ_PREFIX = "reports/dq"


@dataclass(frozen=True)
class LakeSettings:
    endpoint: str
    access_key: str
    secret_key: str
    bucket: str
    region: str = "us-east-1"


def settings() -> LakeSettings:
    return LakeSettings(
        # LAKE_S3_ENDPOINT (Cloudflare R2, from .env.local) wins; otherwise the local SeaweedFS lake.
        endpoint=os.environ.get("LAKE_S3_ENDPOINT") or os.environ.get("LAKE_LOCAL_ENDPOINT", "http://localhost:8333"),
        access_key=os.environ.get("LAKE_S3_ACCESS_KEY", "lakeadmin"),
        secret_key=os.environ.get("LAKE_S3_SECRET_KEY", "lakeadmin-secret"),
        bucket=os.environ.get("LAKE_BUCKET", "data-lake"),
        region=os.environ.get("LAKE_S3_REGION", "us-east-1"),  # Cloudflare R2: "auto"
    )


def client():
    s = settings()
    return boto3.client(
        "s3",
        endpoint_url=s.endpoint,
        region_name=s.region,
        aws_access_key_id=s.access_key,
        aws_secret_access_key=s.secret_key,
        config=Config(s3={"addressing_style": "path"}, retries={"max_attempts": 5, "mode": "standard"}),
    )


def uri(path: str) -> str:
    """s3a:// URI for Spark."""
    return f"s3a://{settings().bucket}/{path.strip('/')}"


def bronze_hvfhv_key(period: str) -> str:
    year, month = period.split("-")
    return f"{BRONZE_HVFHV}/year={year}/month={month}/fhvhv_tripdata_{period}.parquet"


def ensure_bucket() -> None:
    s3, bucket = client(), settings().bucket
    try:
        s3.head_bucket(Bucket=bucket)
    except ClientError:
        s3.create_bucket(Bucket=bucket)
        print(f"created bucket {bucket}")


def object_size(key: str) -> int | None:
    try:
        return client().head_object(Bucket=settings().bucket, Key=key)["ContentLength"]
    except ClientError as e:
        if e.response["Error"]["Code"] in ("404", "NoSuchKey", "NotFound"):
            return None
        raise


def upload_file(path: pathlib.Path, key: str, metadata: dict[str, str] | None = None) -> None:
    client().upload_file(str(path), settings().bucket, key, ExtraArgs={"Metadata": metadata or {}})


def put_json(key: str, obj: dict) -> None:
    body = json.dumps(obj, indent=2, default=str).encode()
    client().put_object(Bucket=settings().bucket, Key=key, Body=body, ContentType="application/json")


def put_parquet(df, key: str) -> None:
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    client().put_object(Bucket=settings().bucket, Key=key, Body=buf.getvalue())


def has_prefix(prefix: str) -> bool:
    resp = client().list_objects_v2(Bucket=settings().bucket, Prefix=prefix.rstrip("/") + "/", MaxKeys=1)
    return resp.get("KeyCount", 0) > 0


if __name__ == "__main__":
    import sys

    if sys.argv[1:] != ["init"]:
        sys.exit("usage: python -m common.lake init")
    ensure_bucket()
    print(f"lake ready: {settings().endpoint}/{settings().bucket}")
