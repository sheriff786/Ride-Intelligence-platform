"""One-off migration: copy the local SeaweedFS lake into Cloudflare R2.

Bronze HVFHV is left out on purpose (raw NYC files: re-downloadable, and kept in
data/raw/ on this PC), which keeps R2 well inside the free 10 GB.
Objects already in R2 with the same size are skipped, so the copy can be re-run.

    python scripts/lake/copy_local_to_r2.py            copy, then verify sizes
    python scripts/lake/copy_local_to_r2.py --verify   verify only
"""
from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

import boto3
from boto3.s3.transfer import TransferConfig
from botocore.config import Config

from common import lake, storage_budget

SOURCE = dict(endpoint="http://localhost:8333", key="lakeadmin", secret="lakeadmin-secret", bucket="data-lake")
SKIP_PREFIXES = ("bronze/hvfhv/",)
GB = storage_budget.GB


def source_client():
    return boto3.client("s3", endpoint_url=SOURCE["endpoint"], region_name="us-east-1",
                        aws_access_key_id=SOURCE["key"], aws_secret_access_key=SOURCE["secret"],
                        config=Config(s3={"addressing_style": "path"}))


def listing(s3, bucket: str) -> dict[str, int]:
    out = {}
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket):
        for o in page.get("Contents", []):
            out[o["Key"]] = o["Size"]
    return out


def main() -> None:
    src, dst, dst_bucket = source_client(), lake.client(), lake.settings().bucket
    wanted = {k: v for k, v in listing(src, SOURCE["bucket"]).items()
              if not k.startswith(SKIP_PREFIXES) and "/.spark-staging-" not in k and "/_temporary/" not in k}
    present = listing(dst, dst_bucket)
    todo = {k: v for k, v in wanted.items() if present.get(k) != v}

    if "--verify" not in sys.argv and todo:
        storage_budget.reserve(sum(todo.values()), what="copy local lake -> R2")
        print(f"copying {len(todo)} objects, {sum(todo.values()) / GB:.2f} GB")
        cfg = TransferConfig(multipart_chunksize=64 * 1024 * 1024, max_concurrency=4)

        def copy(key: str) -> str:
            body = src.get_object(Bucket=SOURCE["bucket"], Key=key)["Body"]
            dst.upload_fileobj(body, dst_bucket, key, Config=cfg)
            return key

        done = 0
        with ThreadPoolExecutor(max_workers=4) as pool:
            for fut in as_completed(pool.submit(copy, k) for k in todo):
                done += todo[fut.result()]
                print(f"  {done / GB:5.2f} / {sum(todo.values()) / GB:.2f} GB  {fut.result()}", flush=True)
        present = listing(dst, dst_bucket)

    missing = [k for k, v in wanted.items() if present.get(k) != v]
    print(f"verify: {len(wanted) - len(missing)}/{len(wanted)} objects match by size"
          + ("" if not missing else f"; MISMATCH: {missing[:5]}"))
    storage_budget.report()
    sys.exit(1 if missing else 0)


if __name__ == "__main__":
    main()
