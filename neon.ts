import { defineConfig } from "@neon/config/v1";

// Neon services for the Ride Intelligence Platform.
// Postgres holds metadata + reference tables only (see infrastructure/neon/schema.sql);
// ride-level data stays in the Bronze/Silver/Gold lake because the Free plan is ~0.5-1 GB.
export default defineConfig({
  preview: {
    realtime: true, // live queries over meta.* for the operations dashboard
  },
  auth: false,
  aiGateway: true, // provisioned; needs AI Gateway credits before any model call works
  functions: {
    // GET /        pipeline status (ingest manifest, DQ results, zones, artifacts); needs x-api-key
    // GET /health  liveness, no auth, no database
    status: {
      name: "Pipeline status API",
      source: "./functions/status/index.ts",
      env: {
        STATUS_API_KEY: { value: process.env.STATUS_API_KEY, required: true },
      },
    },
  },
  buckets: {
    // Model artifacts and data-quality reports (small files; rows in meta.artifacts point here)
    artifacts: { access: "private" },
  },
  branch: (branch) => {
    if (branch.isDefault) return {};
    if (!branch.exists) return { ttl: "7d" }; // dev branches from `neon checkout` auto-expire
    return {};
  },
});
