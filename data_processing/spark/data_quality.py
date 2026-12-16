"""Data-quality metrics, pass/fail checks and the report.

The Spark jobs call profile_*/check_* and record(); results go to Neon (meta.dq_metrics)
and to the lake (reports/dq/<dataset>/<period>.json).

    python -m data_processing.spark.data_quality report
writes reports/data_quality_report.md and publishes it to Neon Object Storage.
"""
from __future__ import annotations

import argparse
import datetime as dt

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql import types as T

from common import lake, neon
from common.config import ROOT
from data_processing.spark.canonical import SILVER_RIDES_SCHEMA
from data_processing.spark.quality_rules import ALL_RULES, CRITICAL_RULES

MIN_VALID_RATE = 0.97
MAX_DUPLICATE_RATE = 0.001
KEY_COLUMNS = ["ride_id", "request_ts", "pickup_ts", "dropoff_ts", "pickup_zone_id", "dropoff_zone_id",
               "trip_miles", "trip_duration_sec", "fare"]


def _shape(schema: T.StructType) -> list[tuple[str, str]]:
    return [(f.name, f.dataType.simpleString()) for f in schema.fields]


def check(name: str, passed: bool, detail: str) -> dict:
    return {"name": name, "passed": bool(passed), "detail": detail}


# ---------------------------------------------------------------- Silver
def profile_silver(df: DataFrame, bronze_rows: int) -> dict:
    row = df.agg(
        F.count(F.lit(1)).alias("silver_rows"),
        F.count_distinct("ride_id").alias("distinct_ride_ids"),
        F.sum(F.col("is_valid").cast("long")).alias("valid_rows"),
        F.count_distinct("pickup_zone_id").alias("distinct_pickup_zones"),
        F.min("pickup_ts").alias("min_pickup_ts"),
        F.max("pickup_ts").alias("max_pickup_ts"),
        F.min("request_ts").alias("min_request_ts"),
        F.max("request_ts").alias("max_request_ts"),
        F.percentile_approx("wait_time_sec", 0.5).alias("median_wait_sec"),
        F.percentile_approx("trip_duration_sec", 0.5).alias("median_trip_duration_sec"),
        *[F.sum(F.col(c).isNull().cast("long")).alias(f"null_{c}") for c in KEY_COLUMNS],
    ).first().asDict()

    issues = {r["issue"]: r["count"] for r in
              df.select(F.explode("dq_issues").alias("issue")).groupBy("issue").count().collect()}
    providers = {r["provider"]: r["count"] for r in df.groupBy("provider").count().collect()}

    silver_rows = row["silver_rows"]
    return {
        "bronze_rows": bronze_rows,
        "silver_rows": silver_rows,
        "duplicates_removed": bronze_rows - silver_rows,
        "distinct_ride_ids": row["distinct_ride_ids"],
        "valid_rows": row["valid_rows"],
        "valid_rate": round(row["valid_rows"] / silver_rows, 6) if silver_rows else 0.0,
        "distinct_pickup_zones": row["distinct_pickup_zones"],
        "pickup_ts_range_utc": [row["min_pickup_ts"], row["max_pickup_ts"]],
        "request_ts_range_utc": [row["min_request_ts"], row["max_request_ts"]],
        "median_wait_sec": row["median_wait_sec"],
        "median_trip_duration_sec": row["median_trip_duration_sec"],
        "null_counts": {c: row[f"null_{c}"] for c in KEY_COLUMNS},
        "issue_counts": {rule: issues.get(rule, 0) for rule in ALL_RULES},
        "provider_counts": providers,
    }


def check_silver(schema: T.StructType, m: dict) -> list[dict]:
    rows = m["silver_rows"] or 1
    dup_rate = m["duplicates_removed"] / max(m["bronze_rows"], 1)
    return [
        check("schema_matches_contract", _shape(schema) == _shape(SILVER_RIDES_SCHEMA),
              "column names and types equal canonical.SILVER_RIDES_SCHEMA"),
        check("rows_present", m["silver_rows"] > 0, f"{m['silver_rows']:,} rows"),
        check("ride_id_unique", m["distinct_ride_ids"] == m["silver_rows"],
              f"{m['distinct_ride_ids']:,} distinct ids for {m['silver_rows']:,} rows"),
        check("duplicate_rate", dup_rate <= MAX_DUPLICATE_RATE,
              f"{m['duplicates_removed']:,} exact duplicates removed ({dup_rate:.4%}, limit {MAX_DUPLICATE_RATE:.1%})"),
        check("pickup_ts_not_null", m["null_counts"]["pickup_ts"] == 0, f"{m['null_counts']['pickup_ts']:,} nulls"),
        check("valid_rate", m["valid_rate"] >= MIN_VALID_RATE,
              f"{m['valid_rate']:.3%} of rows pass every critical rule (limit {MIN_VALID_RATE:.0%})"),
        check("in_period", m["issue_counts"]["out_of_period"] / rows < 0.001,
              f"{m['issue_counts']['out_of_period']:,} pickups outside the file's month"),
    ]


# ---------------------------------------------------------------- Gold
def check_zone_demand(m: dict) -> list[dict]:
    return [
        check("dense_grid", m["gold_rows"] == m["expected_rows"],
              f"{m['gold_rows']:,} rows = {m['zones']} zones x {m['slots']:,} slots"),
        check("requests_reconcile", m["gold_requests"] == m["eligible_requests"],
              f"gold sum {m['gold_requests']:,} vs {m['eligible_requests']:,} eligible Silver requests"),
        check("no_negative_counts", m["min_requests"] >= 0, f"min requests per slot {m['min_requests']}"),
    ]


def check_od(m: dict) -> list[dict]:
    return [
        check("trips_reconcile", m["od_trips"] == m["valid_trips"],
              f"OD sum {m['od_trips']:,} vs {m['valid_trips']:,} valid Silver trips"),
        check("rows_present", m["od_rows"] > 0, f"{m['od_rows']:,} rows"),
    ]


# ---------------------------------------------------------------- persistence
def record(dataset: str, period: str, metrics: dict, checks: list[dict]) -> bool:
    passed = all(c["passed"] for c in checks)
    payload = {"dataset": dataset, "period": period, "passed": passed, "metrics": metrics, "checks": checks,
               "run_at": dt.datetime.now(dt.timezone.utc).isoformat()}
    lake.put_json(f"{lake.DQ_PREFIX}/{dataset}/{period}.json", payload)
    with neon.connect() as conn:
        conn.execute(
            """INSERT INTO meta.dq_metrics (dataset, period, passed, metrics, checks, run_at)
               VALUES (%s, %s, %s, %s, %s, now())
               ON CONFLICT (dataset, period) DO UPDATE
               SET passed = EXCLUDED.passed, metrics = EXCLUDED.metrics, checks = EXCLUDED.checks, run_at = now()""",
            (dataset, period, passed, Jsonb(_jsonable(metrics)), Jsonb(checks)),
        )
    for c in checks:
        print(f"  {'PASS' if c['passed'] else 'FAIL'}  {dataset} {period} {c['name']}: {c['detail']}")
    return passed


def _jsonable(obj):
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (dt.datetime, dt.date)):
        return obj.isoformat()
    return obj


# ---------------------------------------------------------------- report
def build_report() -> str:
    with neon.connect() as conn, conn.cursor(row_factory=dict_row) as cur:
        cur.execute("SELECT dataset, period, passed, metrics, checks, run_at FROM meta.dq_metrics ORDER BY dataset, period")
        rows = cur.fetchall()
    silver = [r for r in rows if r["dataset"] == "silver.rides"]
    gold = [r for r in rows if r["dataset"].startswith("gold.")]

    out = ["# Data quality report: NYC HVFHV", "",
           f"Generated {dt.datetime.now(dt.timezone.utc):%Y-%m-%d %H:%M} UTC from Neon `meta.dq_metrics`.", ""]
    failed = [f"{r['dataset']} {r['period']}" for r in rows if not r["passed"]]
    out += [f"**Result: {'all checks passed' if not failed else 'FAILED: ' + ', '.join(failed)}** "
            f"({len(rows)} dataset partitions).", ""]

    out += ["## Silver `fact_rides`", "",
            "| Month | Bronze rows | Silver rows | Duplicates removed | Valid rows | Valid % | Pickup zones | Median wait | Checks |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in silver:
        m = r["metrics"]
        out.append(f"| {r['period']} | {m['bronze_rows']:,} | {m['silver_rows']:,} | {m['duplicates_removed']:,} | "
                   f"{m['valid_rows']:,} | {m['valid_rate']:.2%} | {m['distinct_pickup_zones']} | "
                   f"{(m['median_wait_sec'] or 0) / 60:.1f} min | {'pass' if r['passed'] else 'FAIL'} |")

    if silver:
        out += ["", "### Rows flagged by each rule", "",
                "Critical rules make a row invalid; warnings are recorded but the row stays valid.", "",
                "| Rule | Kind | " + " | ".join(r["period"] for r in silver) + " |",
                "|---|---|" + "---:|" * len(silver)]
        for rule in ALL_RULES:
            cells = []
            for r in silver:
                n, total = r["metrics"]["issue_counts"][rule], r["metrics"]["silver_rows"]
                cells.append(f"{n:,} ({n / total:.2%})")
            out.append(f"| `{rule}` | {'critical' if rule in CRITICAL_RULES else 'warning'} | " + " | ".join(cells) + " |")

    out += ["", "## Gold", "", "| Dataset | Month | Rows | Checks | Notes |", "|---|---|---:|---|---|"]
    for r in gold:
        m = r["metrics"]
        rows_n = m.get("gold_rows", m.get("od_rows", 0))
        note = "" if m.get("complete_tail", True) else "next month not in Silver: late-night requests picked up after month end are missing"
        out.append(f"| `{r['dataset']}` | {r['period']} | {rows_n:,} | {'pass' if r['passed'] else 'FAIL'} | {note} |")

    out += ["", "## Check details", ""]
    for r in rows:
        out.append(f"**{r['dataset']} {r['period']}**")
        out += [f"- {'pass' if c['passed'] else 'FAIL'} `{c['name']}`: {c['detail']}" for c in r["checks"]]
        out.append("")
    return "\n".join(out)


def write_report() -> None:
    path = ROOT / "reports" / "data_quality_report.md"
    path.parent.mkdir(exist_ok=True)
    path.write_text(build_report(), encoding="utf-8")
    result = neon.publish_artifact(path, "reports/data_quality_report.md", kind="report")
    print(f"wrote {path.relative_to(ROOT)}; Neon artifact {result['status']}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(prog="python -m data_processing.spark.data_quality")
    p.add_argument("command", choices=["report"])
    p.parse_args()
    write_report()
