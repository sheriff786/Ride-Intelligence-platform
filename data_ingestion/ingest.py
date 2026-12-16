"""Land monthly HVFHV Parquet files in Bronze, idempotently.

For each month: reuse the local download (or fetch it), checksum it, validate its schema,
upload it unchanged to bronze/hvfhv/year=YYYY/month=MM/, and record it in Neon's
meta.ingest_manifest. A month whose sha256 matches the manifest and whose object is in
the lake is skipped. A republished file (new sha256) is re-landed with version + 1.

LAKE_BRONZE_REMOTE=0 (the default) keeps Bronze on this machine only (data/raw/), so the
cloud lake (Cloudflare R2, 10 GB free) holds just Silver and Gold. Set it to 1 to upload.

    python -m data_ingestion.ingest                          months from configs/data_sources.yaml
    python -m data_ingestion.ingest --months 2025-01 2025-02
    python -m data_ingestion.ingest --range 2023-01 2025-12 [--force]
"""
from __future__ import annotations

import argparse
import hashlib
import os
import pathlib
import sys

import pandas as pd

from common import lake, storage_budget
from common.config import ROOT, default_months, load_config
from data_ingestion import manifest
from data_ingestion.http import NotPublished, download
from data_ingestion.schema_validator import validate_parquet

SOURCE = "hvfhv"


def bronze_remote() -> bool:
    return os.environ.get("LAKE_BRONZE_REMOTE", "0") == "1"


def sha256_of(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def local_path(period: str) -> pathlib.Path:
    cfg = load_config("data_sources")[SOURCE]
    return ROOT / cfg["local_dir"] / cfg["local_name"].format(ym=period)


def ingest_month(period: str, *, force: bool = False) -> str:
    cfg = load_config("data_sources")[SOURCE]
    url = cfg["url"].format(ym=period)
    try:
        path = download(url, local_path(period))
    except NotPublished:
        return "not-published"

    digest, size = sha256_of(path), path.stat().st_size
    key = lake.bronze_hvfhv_key(period)
    previous = manifest.get(SOURCE, period)

    if (not force and previous and previous["status"] == "loaded"
            and previous["sha256"] == digest and (not bronze_remote() or lake.object_size(key) == size)):
        return "unchanged"

    report = validate_parquet(path)
    version = 1 if previous is None else previous["version"] + (previous["sha256"] != digest)
    record = {
        "source": SOURCE, "period": period, "version": version, "object_key": key,
        "source_url": url, "sha256": digest, "size_bytes": size, "row_count": report.row_count,
        "schema_fingerprint": report.fingerprint, "columns": report.columns,
        "schema_errors": report.errors, "schema_warnings": report.warnings,
        "status": "loaded" if report.ok else "rejected",
    }
    if not report.ok:
        manifest.upsert(record)
        raise ValueError(f"{period}: schema rejected: {'; '.join(report.errors)}")

    if bronze_remote():
        storage_budget.reserve(size, replaces_prefix=key, what=f"bronze {period}")
        lake.upload_file(path, key, metadata={"sha256": digest, "source-url": url, "schema": report.fingerprint})
    manifest.upsert(record)
    for w in report.warnings:
        print(f"  warning {period}: {w}")
    return "loaded"


def main() -> None:
    p = argparse.ArgumentParser(prog="python -m data_ingestion.ingest")
    p.add_argument("--months", nargs="*")
    p.add_argument("--range", nargs=2, metavar=("START", "END"))
    p.add_argument("--force", action="store_true", help="re-upload even if unchanged")
    args = p.parse_args()

    if args.range:
        months = [x.strftime("%Y-%m") for x in pd.period_range(*args.range, freq="M")]
    else:
        months = args.months or default_months()

    lake.ensure_bucket()
    failed = False
    for period in months:
        try:
            status = ingest_month(period, force=args.force)
        except Exception as exc:  # keep going with the other months, fail at the end
            status, failed = f"FAILED: {exc}", True
        print(f"{SOURCE} {period}: {status}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
