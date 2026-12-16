// End-to-end check of Neon Realtime against this project's own table.
// Subscribes to a live query over meta.ingest_manifest, writes a marker row through Postgres,
// and waits for the insert and the delete to arrive over the subscription.
//   npm run smoke:realtime
import { createRealtime, rawSql } from "@neon/realtime/server";
import pg from "pg";

type ManifestRow = { source: string; period: string; status: string; version: number };

const MARKER = "realtime-smoke";
const TIMEOUT_MS = 30_000;

function need(key: string): string {
  const v = process.env[key];
  if (!v) throw new Error(`${key} is not set; run \`neon env pull\``);
  return v;
}

const databaseUrl = need("DATABASE_URL");
const db = new URL(databaseUrl).pathname.slice(1) || "neondb";

const realtime = createRealtime({
  url: need("NEON_REALTIME_URL"),
  secret: need("NEON_REALTIME_SECRET"),
  db,
});
const pool = new pg.Pool({ connectionString: databaseUrl, max: 2 });

function waitFor(label: string, sub: { onChange: Function }, pred: (rows: ManifestRow[]) => boolean) {
  return new Promise<void>((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error(`timed out waiting for: ${label}`)), TIMEOUT_MS);
    const off = sub.onChange((snap: { status: string; data?: ManifestRow[]; error?: Error }) => {
      if (snap.status === "error") {
        clearTimeout(timer);
        off();
        reject(snap.error ?? new Error("subscription error"));
      } else if (snap.status === "live" && snap.data && pred(snap.data)) {
        clearTimeout(timer);
        off();
        resolve();
      }
    });
  });
}

async function main() {
  const started = Date.now();
  // Clean up a marker left by an interrupted earlier run.
  await pool.query("DELETE FROM meta.ingest_manifest WHERE source = $1", [MARKER]);

  const query = rawSql<ManifestRow>(
    `SELECT source, period, status, version FROM meta.ingest_manifest WHERE source = $1`,
    [MARKER],
  );
  const sub = await realtime.subscribe(query);

  await waitFor("initial result", sub, (rows) => rows.length === 0);
  console.log(`realtime  live   initial result: 0 marker rows (${Date.now() - started} ms)`);

  let t = Date.now();
  await pool.query(
    `INSERT INTO meta.ingest_manifest (source, period, status, object_key, sha256, size_bytes)
     VALUES ($1, '0000-00', 'loaded', '_smoke', repeat('0', 64), 0)`,
    [MARKER],
  );
  await waitFor("insert", sub, (rows) => rows.some((r) => r.source === MARKER));
  console.log(`realtime  ok     INSERT reached subscriber in ${Date.now() - t} ms`);

  t = Date.now();
  await pool.query("DELETE FROM meta.ingest_manifest WHERE source = $1", [MARKER]);
  await waitFor("delete", sub, (rows) => rows.length === 0);
  console.log(`realtime  ok     DELETE reached subscriber in ${Date.now() - t} ms`);
}

main()
  .catch((err) => {
    console.error("realtime  FAILED", err);
    process.exitCode = 1;
  })
  .finally(async () => {
    await pool.query("DELETE FROM meta.ingest_manifest WHERE source = $1", [MARKER]).catch(() => {});
    realtime.close();
    await pool.end();
  });
