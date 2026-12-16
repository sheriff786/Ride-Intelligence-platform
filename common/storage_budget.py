"""Hard cap on how much the data lake may hold, so it never leaves a free tier
(Cloudflare R2: 10 GB). Every job that writes to the lake calls `reserve()` first and
refuses to start when the write could push the bucket past the cap.

The cap is LAKE_MAX_GB (default 9, decimal GB): 1 GB below the 10 GB free tier, because
storage is billed on what the bucket holds, including half-finished uploads, and an
overwrite briefly holds the old and the new copy of a partition at the same time.

    python -m common.storage_budget            show usage per folder against the cap
    python -m common.storage_budget cleanup    abort unfinished uploads, delete Spark staging leftovers
"""
from __future__ import annotations

import os
import sys
from collections import defaultdict

from common import lake

GB = 1_000_000_000

# Observed on Q1 2025 HVFHV (bronze 1.45 GB -> silver 3.32 GB -> gold 0.59 GB), rounded up.
SILVER_PER_BRONZE = 2.5
GOLD_PER_SILVER = 0.25


class BudgetExceeded(RuntimeError):
    pass


def limit_bytes() -> int:
    return int(float(os.environ.get("LAKE_MAX_GB", "9")) * GB)


def usage_bytes(prefix: str = "") -> int:
    """Bytes stored under prefix, plus parts of unfinished multipart uploads (billed too)."""
    s3, bucket = lake.client(), lake.settings().bucket
    total = 0
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        total += sum(o["Size"] for o in page.get("Contents", []))
    if not prefix:
        total += _unfinished_upload_bytes()
    return total


def usage_by_folder() -> dict[str, int]:
    s3, bucket = lake.client(), lake.settings().bucket
    sizes: dict[str, int] = defaultdict(int)
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket):
        for o in page.get("Contents", []):
            sizes["/".join(o["Key"].split("/")[:2])] += o["Size"]
    pending = _unfinished_upload_bytes()
    if pending:
        sizes["(unfinished uploads)"] = pending
    return dict(sorted(sizes.items()))


def reserve(new_bytes: int, *, replaces_prefix: str | None = None, what: str = "write") -> None:
    """Raise BudgetExceeded unless the bucket can take new_bytes more.

    The check uses the peak, current + new: an overwrite writes the new copy before the old
    one under replaces_prefix is deleted, so both exist for a moment. After the write the
    bucket settles at current - old + new, which is printed for information."""
    current, cap = usage_bytes(), limit_bytes()
    old = usage_bytes(replaces_prefix) if replaces_prefix else 0
    peak, after = current + new_bytes, current - old + new_bytes
    line = (f"storage budget [{what}]: {current / GB:.2f} GB used + ~{new_bytes / GB:.2f} GB new "
            f"-> peak {peak / GB:.2f} GB, after {after / GB:.2f} GB (cap {cap / GB:.2f} GB)")
    if peak > cap:
        raise BudgetExceeded(line + " -- refusing to write. Free space or raise LAKE_MAX_GB.")
    print(line)


def assert_within_cap() -> None:
    """Run after a job: fail loudly if the bucket ended up over the cap anyway."""
    used, cap = usage_bytes(), limit_bytes()
    if used > cap:
        raise BudgetExceeded(f"lake holds {used / GB:.2f} GB, over the {cap / GB:.2f} GB cap")


def _unfinished_upload_bytes() -> int:
    s3, bucket = lake.client(), lake.settings().bucket
    total = 0
    try:
        uploads = s3.list_multipart_uploads(Bucket=bucket).get("Uploads", [])
    except Exception:  # not every S3-compatible store lists uploads
        return 0
    for u in uploads:
        try:
            parts = s3.list_parts(Bucket=bucket, Key=u["Key"], UploadId=u["UploadId"]).get("Parts", [])
        except Exception:
            continue
        total += sum(p["Size"] for p in parts)
    return total


def cleanup() -> None:
    """Abort unfinished multipart uploads and delete Spark's leftover staging objects:
    both take billed space and are left behind when a job dies mid-write."""
    s3, bucket = lake.client(), lake.settings().bucket
    try:
        uploads = s3.list_multipart_uploads(Bucket=bucket).get("Uploads", [])
    except Exception:
        uploads = []
    for u in uploads:
        s3.abort_multipart_upload(Bucket=bucket, Key=u["Key"], UploadId=u["UploadId"])
    deleted = 0
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket):
        stale = [{"Key": o["Key"]} for o in page.get("Contents", [])
                 if "/.spark-staging-" in o["Key"] or "/_temporary/" in o["Key"]]
        if stale:
            s3.delete_objects(Bucket=bucket, Delete={"Objects": stale})
            deleted += len(stale)
    print(f"aborted {len(uploads)} unfinished uploads, deleted {deleted} staging objects")


def report() -> None:
    sizes, cap = usage_by_folder(), limit_bytes()
    for folder, size in sizes.items():
        print(f"  {folder:28} {size / GB:6.2f} GB")
    used = sum(sizes.values())
    print(f"  {'TOTAL':28} {used / GB:6.2f} GB of {cap / GB:.2f} GB cap ({used / cap:.0%}), "
          f"{(cap - used) / GB:.2f} GB left")


if __name__ == "__main__":
    {"": report, "cleanup": cleanup}.get(" ".join(sys.argv[1:]), lambda: sys.exit(__doc__))()
