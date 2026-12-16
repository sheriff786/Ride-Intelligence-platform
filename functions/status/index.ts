// Neon Function: read-only pipeline status for the platform.
//   GET /health  -> {"ok": true}                      (no auth, no database)
//   GET /        -> manifest, DQ results, zones, artifacts (requires `x-api-key: $STATUS_API_KEY`)
// The URL is public, so every data route checks the shared key.
import { timingSafeEqual } from "node:crypto";
import { attachDatabasePool } from "@neon/functions";
import { Pool } from "pg";

// One small pool per isolate, reused across requests (DATABASE_URL is the pooled string Neon injects).
const pool = new Pool({ connectionString: process.env.DATABASE_URL, max: 5 });
attachDatabasePool(pool);

function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body, null, 2), {
    status,
    headers: { "content-type": "application/json", "cache-control": "no-store" },
  });
}

function authorized(req: Request): boolean {
  const expected = process.env.STATUS_API_KEY;
  const given = req.headers.get("x-api-key");
  if (!expected || !given) return false;
  const a = Buffer.from(given);
  const b = Buffer.from(expected);
  return a.length === b.length && timingSafeEqual(a, b);
}

export default async function status(req: Request): Promise<Response> {
  const { pathname } = new URL(req.url);
  if (req.method !== "GET") return json({ error: "method not allowed" }, 405);
  if (pathname === "/health") return json({ ok: true });
  if (pathname !== "/") return json({ error: "not found" }, 404);
  if (!authorized(req)) return json({ error: "unauthorized" }, 401);

  // Only the columns the dashboard needs (egress counts on the Free plan).
  const [manifest, dq, zones, artifacts] = await Promise.all([
    pool.query(
      `SELECT source, period, version, status, row_count, size_bytes, ingested_at
         FROM meta.ingest_manifest ORDER BY source, period`,
    ),
    pool.query(
      `SELECT dataset, period, passed, run_at,
              (metrics->>'silver_rows')::bigint AS silver_rows,
              (metrics->>'valid_rate')::float8  AS valid_rate
         FROM meta.dq_metrics ORDER BY dataset, period`,
    ),
    pool.query(
      `SELECT count(*)::int AS zones, count(geom)::int AS with_geometry FROM geo.dim_taxi_zone`,
    ),
    pool.query(`SELECT kind, count(*)::int AS files FROM meta.artifacts GROUP BY kind ORDER BY kind`),
  ]);

  return json({
    branch: process.env.NEON_BRANCH ?? null,
    ingest_manifest: manifest.rows,
    data_quality: dq.rows,
    taxi_zones: zones.rows[0],
    artifacts: artifacts.rows,
    generated_at: new Date().toISOString(),
  });
}
