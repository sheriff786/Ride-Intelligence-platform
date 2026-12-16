"""Neon services used by the Python side of the platform.

* Postgres (psycopg 3): metadata tables in `meta.*` and reference geography in `geo.*`.
  Normal traffic uses the pooled DATABASE_URL; DDL uses DATABASE_URL_UNPOOLED, because
  PgBouncer's transaction mode drops session state between statements.
* Object Storage (boto3, S3 API): model artifacts and reports. Neon requires path-style
  addressing. Credentials come from the AWS_* variables `neon env pull` writes. They are
  passed explicitly, so this client never mixes with the local MinIO lake client.

CLI:
    python -m common.neon init              apply infrastructure/neon/schema.sql
    python -m common.neon check             round-trip Postgres + Object Storage
    python -m common.neon publish-models    upload models/*.json and record them
"""
from __future__ import annotations

import argparse
import hashlib
import json
import mimetypes
import os
import pathlib
import uuid

import boto3
import psycopg
from botocore.config import Config

from common.config import ROOT, require_env

SCHEMA_SQL = ROOT / "infrastructure" / "neon" / "schema.sql"


# ---------------------------------------------------------------- Postgres
def connect(*, direct: bool = False) -> psycopg.Connection:
    """Open a connection. `direct=True` for DDL, long transactions, LISTEN/NOTIFY."""
    url = require_env("DATABASE_URL_UNPOOLED" if direct else "DATABASE_URL")
    # prepare_threshold=None: no server-side prepared statements through the pooler.
    return psycopg.connect(url, prepare_threshold=None, connect_timeout=15)


def apply_schema() -> None:
    sql = SCHEMA_SQL.read_text(encoding="utf-8")
    with connect(direct=True) as conn:
        conn.execute(sql)  # no parameters -> psycopg sends the multi-statement script as-is
    print(f"applied {SCHEMA_SQL.relative_to(ROOT)}")


# ---------------------------------------------------------------- Object Storage
def artifact_bucket() -> str:
    return os.environ.get("NEON_ARTIFACT_BUCKET", "artifacts")


def storage_client():
    return boto3.client(
        "s3",
        endpoint_url=require_env("AWS_ENDPOINT_URL_S3"),
        region_name=require_env("AWS_REGION"),
        aws_access_key_id=require_env("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=require_env("AWS_SECRET_ACCESS_KEY"),
        config=Config(s3={"addressing_style": "path"}, signature_version="s3v4"),
    )


def _sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def publish_artifact(path: pathlib.Path, key: str, kind: str) -> dict:
    """Upload a file to the artifact bucket and record it in meta.artifacts.

    Skips the upload when the recorded sha256 already matches (idempotent re-runs).
    """
    bucket = artifact_bucket()
    digest = _sha256(path)
    size = path.stat().st_size
    ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    with connect() as conn:
        row = conn.execute(
            "SELECT sha256 FROM meta.artifacts WHERE bucket = %s AND object_key = %s", (bucket, key)
        ).fetchone()
        if row and row[0] == digest:
            return {"key": key, "status": "unchanged", "size_bytes": size}
        storage_client().upload_file(
            str(path), bucket, key,
            ExtraArgs={"ContentType": ctype, "Metadata": {"sha256": digest}},
        )
        conn.execute(
            """INSERT INTO meta.artifacts (bucket, object_key, kind, sha256, size_bytes, content_type)
               VALUES (%s, %s, %s, %s, %s, %s)
               ON CONFLICT (bucket, object_key) DO UPDATE
               SET kind = EXCLUDED.kind, sha256 = EXCLUDED.sha256, size_bytes = EXCLUDED.size_bytes,
                   content_type = EXCLUDED.content_type, uploaded_at = now()""",
            (bucket, key, kind, digest, size, ctype),
        )
    return {"key": key, "status": "uploaded", "size_bytes": size}


def presigned_url(key: str, expires: int = 3600) -> str:
    return storage_client().generate_presigned_url(
        "get_object", Params={"Bucket": artifact_bucket(), "Key": key}, ExpiresIn=expires
    )


# ---------------------------------------------------------------- CLI
def check() -> None:
    """End-to-end smoke test of both Neon services used from Python."""
    with connect() as conn:
        version = conn.execute("SELECT version()").fetchone()[0]
        postgis = conn.execute("SELECT extversion FROM pg_extension WHERE extname = 'postgis'").fetchone()
        tables = conn.execute(
            "SELECT table_schema || '.' || table_name FROM information_schema.tables "
            "WHERE table_schema IN ('meta', 'geo') ORDER BY 1"
        ).fetchall()
    print(f"postgres  ok  {version.split(' on ')[0]}, postgis {postgis[0] if postgis else 'MISSING'}")
    print(f"          tables: {', '.join(t[0] for t in tables) or 'none (run init)'}")

    s3, bucket = storage_client(), artifact_bucket()
    key = f"_smoke/{uuid.uuid4().hex}.json"
    body = json.dumps({"check": "neon-object-storage"}).encode()
    s3.put_object(Bucket=bucket, Key=key, Body=body, ContentType="application/json")
    got = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
    s3.delete_object(Bucket=bucket, Key=key)
    assert got == body, "object storage round-trip returned different bytes"
    print(f"storage   ok  put/get/delete s3://{bucket}/{key} ({len(body)} bytes)")


def publish_models() -> None:
    models = sorted((ROOT / "models").glob("*.json"))
    if not models:
        print("no files in models/")
        return
    for path in models:
        result = publish_artifact(path, f"models/demand/{path.name}", kind="model")
        print(f"{result['status']:>9}  {result['key']}  ({result['size_bytes'] / 1e6:.2f} MB)")


def main() -> None:
    p = argparse.ArgumentParser(prog="python -m common.neon")
    p.add_argument("command", choices=["init", "check", "publish-models"])
    args = p.parse_args()
    {"init": apply_schema, "check": check, "publish-models": publish_models}[args.command]()


if __name__ == "__main__":
    main()
