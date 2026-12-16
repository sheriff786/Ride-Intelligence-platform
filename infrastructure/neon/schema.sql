-- Ride Intelligence Platform: metadata + reference tables on Neon Postgres.
-- Ride-level data lives in the lake (Bronze/Silver/Gold Parquet), never here:
-- the Neon Free plan has ~0.5-1 GB of storage. Everything below stays a few MB.
-- Idempotent: safe to re-run (python -m common.neon init).

CREATE EXTENSION IF NOT EXISTS postgis;

CREATE SCHEMA IF NOT EXISTS meta;
CREATE SCHEMA IF NOT EXISTS geo;

-- One row per (source, period) file landed in Bronze. Re-ingesting the same bytes is a no-op;
-- a republished file (new sha256) bumps version.
CREATE TABLE IF NOT EXISTS meta.ingest_manifest (
    source              text        NOT NULL,           -- e.g. 'hvfhv'
    period              text        NOT NULL,           -- 'YYYY-MM'
    version             integer     NOT NULL DEFAULT 1,
    status              text        NOT NULL CHECK (status IN ('loaded', 'rejected')),
    object_key          text        NOT NULL,           -- key inside the lake bucket
    source_url          text,
    sha256              char(64)    NOT NULL,
    size_bytes          bigint      NOT NULL,
    row_count           bigint,
    schema_fingerprint  text,
    columns             jsonb,
    schema_errors       jsonb       NOT NULL DEFAULT '[]'::jsonb,
    schema_warnings     jsonb       NOT NULL DEFAULT '[]'::jsonb,
    ingested_at         timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (source, period)
);

-- Data-quality metrics per dataset partition, written by the Spark jobs.
CREATE TABLE IF NOT EXISTS meta.dq_metrics (
    dataset     text        NOT NULL,                   -- e.g. 'silver.rides'
    period      text        NOT NULL,                   -- 'YYYY-MM'
    passed      boolean     NOT NULL,
    metrics     jsonb       NOT NULL,
    checks      jsonb       NOT NULL,
    run_at      timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (dataset, period)
);

-- Files published to Neon Object Storage (model artifacts, reports). Bytes live in the
-- bucket; Postgres keeps the key so the row and object branch together.
CREATE TABLE IF NOT EXISTS meta.artifacts (
    bucket       text        NOT NULL,
    object_key   text        NOT NULL,
    kind         text        NOT NULL,                  -- 'model' | 'report'
    sha256       char(64)    NOT NULL,
    size_bytes   bigint      NOT NULL,
    content_type text,
    uploaded_at  timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (bucket, object_key)
);

-- NYC TLC taxi zones (263 polygons + 264 'Unknown' / 265 'Outside of NYC' without geometry).
CREATE TABLE IF NOT EXISTS geo.dim_taxi_zone (
    zone_id       integer PRIMARY KEY,
    borough       text,
    zone_name     text,
    service_zone  text,
    is_airport    boolean NOT NULL DEFAULT false,
    centroid_lat  double precision,
    centroid_lon  double precision,
    geom          geometry(MultiPolygon, 4326)
);
CREATE INDEX IF NOT EXISTS dim_taxi_zone_geom_idx ON geo.dim_taxi_zone USING gist (geom);

-- Serving model registry (Week 2). MLflow tracks every experiment locally; this table is
-- the cloud source of truth the API reads: which version of each model is the champion,
-- what it scored and where its files are in Object Storage (meta.artifacts).
CREATE TABLE IF NOT EXISTS meta.model_registry (
    model_name    text        NOT NULL,                 -- 'demand_h1' | 'demand_h4' | 'eta'
    version       integer     NOT NULL,
    stage         text        NOT NULL CHECK (stage IN ('champion', 'challenger', 'archived')),
    algorithm     text        NOT NULL,                 -- 'xgboost' | 'lightgbm'
    metrics       jsonb       NOT NULL,                 -- val/test MAE, WAPE, baselines, gain
    params        jsonb       NOT NULL,                 -- hyper-parameters + best iteration
    features      jsonb       NOT NULL,                 -- ordered feature list + categories
    train_window  jsonb       NOT NULL,                 -- train / val / test date ranges
    artifact_key  text        NOT NULL,                 -- model file in the artifacts bucket
    mlflow_run_id text,
    decision      text,                                 -- why it was / was not promoted
    trained_at    timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (model_name, version)
);
CREATE UNIQUE INDEX IF NOT EXISTS model_registry_one_champion
    ON meta.model_registry (model_name) WHERE stage = 'champion';
