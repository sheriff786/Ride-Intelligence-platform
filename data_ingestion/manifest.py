"""The ingest manifest in Neon (meta.ingest_manifest): one row per (source, period)."""
from __future__ import annotations

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from common import neon


def get(source: str, period: str) -> dict | None:
    with neon.connect() as conn, conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            "SELECT * FROM meta.ingest_manifest WHERE source = %s AND period = %s", (source, period)
        )
        return cur.fetchone()


def upsert(record: dict) -> None:
    cols = [
        "source", "period", "version", "status", "object_key", "source_url", "sha256", "size_bytes",
        "row_count", "schema_fingerprint", "columns", "schema_errors", "schema_warnings",
    ]
    values = [Jsonb(record[c]) if c in ("columns", "schema_errors", "schema_warnings") else record[c]
              for c in cols]
    updates = ", ".join(f"{c} = EXCLUDED.{c}" for c in cols[2:])
    with neon.connect() as conn:
        conn.execute(
            f"""INSERT INTO meta.ingest_manifest ({", ".join(cols)}, ingested_at)
                VALUES ({", ".join(["%s"] * len(cols))}, now())
                ON CONFLICT (source, period) DO UPDATE SET {updates}, ingested_at = now()""",
            values,
        )


def loaded_periods(source: str) -> list[str]:
    with neon.connect() as conn:
        rows = conn.execute(
            "SELECT period FROM meta.ingest_manifest WHERE source = %s AND status = 'loaded' ORDER BY period",
            (source,),
        ).fetchall()
    return [r[0] for r in rows]
