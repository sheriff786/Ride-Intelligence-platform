"""Spark Structured Streaming: Kafka -> per-zone live demand and supply in Redis.

Two queries share one Kafka source (topics ride-requests and driver-status):

  demand   valid ride_requested events, watermark `stream.watermark` on event time,
           15-min tumbling windows per pickup zone, update mode -> Redis demand:{zone}
           (the window's running total overwrites the stored value: idempotent).
  events   every event, each micro-batch:
             * invalid ones (same rules as streaming.events.validate) -> Kafka dead-letter,
               with the reason and the original payload;
             * valid ride_requested -> Redis trip:{ride_id} (pickup, drop-off, request time);
             * valid driver_status: latest per driver -> Redis availability sets;
             * counters + the live per-zone snapshot (requests, free drivers, ratio).

Checkpoints under `stream.checkpoint_dir` make a restart resume exactly where it stopped.

    python -m streaming.spark.zone_stream                     run until stopped
    python -m streaming.spark.zone_stream --until-idle 60     stop after 60 s without new events
"""
from __future__ import annotations

import argparse
import time

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F
from pyspark.sql import types as T

from common.config import ROOT
from common.spark import get_spark
from streaming import redis_store
from streaming.events import DRIVER_STATUSES, MAX_ZONE, MIN_ZONE, SCHEMA_VERSION
from streaming.settings import bootstrap, cfg, topic

EVENT_SCHEMA = T.StructType([
    T.StructField("schema_version", T.IntegerType()),
    T.StructField("event_type", T.StringType()),
    T.StructField("event_id", T.StringType()),
    T.StructField("event_time", T.StringType()),
    T.StructField("ride_id", T.StringType()),
    T.StructField("pickup_zone_id", T.IntegerType()),
    T.StructField("dropoff_zone_id", T.IntegerType()),
    T.StructField("shared_request", T.BooleanType()),
    T.StructField("wav_request", T.BooleanType()),
    T.StructField("driver_id", T.StringType()),
    T.StructField("status", T.StringType()),
    T.StructField("zone_id", T.IntegerType()),
])
RIDE_REQUIRED = ["event_id", "event_time", "ride_id", "pickup_zone_id", "dropoff_zone_id"]
DRIVER_REQUIRED = ["event_id", "event_time", "driver_id", "status", "zone_id"]


def parse(raw: DataFrame) -> DataFrame:
    """Kafka rows -> parsed events with `reason` (null when valid) and `event_ts`."""
    e = (raw.select(F.col("topic"), F.col("value").cast("string").alias("payload"),
                    F.col("timestamp").alias("kafka_ts"))
         .withColumn("ev", F.from_json("payload", EVENT_SCHEMA, {"mode": "PERMISSIVE"}))
         .select("topic", "payload", "kafka_ts", "ev.*")
         .withColumn("event_ts", F.to_timestamp("event_time")))

    def missing(fields):
        cond = F.lit(None).cast("string")
        for f in reversed(fields):
            cond = F.when(F.col(f).isNull(), F.lit(f"missing_{f}")).otherwise(cond)
        return cond

    in_range = lambda c: F.col(c).between(MIN_ZONE, MAX_ZONE)  # noqa: E731
    is_ride, is_driver = F.col("event_type") == "ride_requested", F.col("event_type") == "driver_status"
    reason = (
        F.when(F.col("event_type").isNull() & F.col("event_id").isNull(), "malformed_json")
        .when(~(is_ride | is_driver) | F.col("event_type").isNull(), "unknown_event_type")
        .when(F.col("schema_version") != SCHEMA_VERSION, "unsupported_schema_version")
        .when(is_ride & missing(RIDE_REQUIRED).isNotNull(), missing(RIDE_REQUIRED))
        .when(is_driver & missing(DRIVER_REQUIRED).isNotNull(), missing(DRIVER_REQUIRED))
        .when(F.col("event_ts").isNull(), "bad_event_time")
        .when(is_ride & ~in_range("pickup_zone_id"), "zone_out_of_range")
        .when(is_driver & ~in_range("zone_id"), "zone_out_of_range")
        .when(is_driver & ~F.col("status").isin(*DRIVER_STATUSES), "unknown_status")
    )
    return e.withColumn("reason", reason)


# ------------------------------------------------------------------ query 1: demand windows
def write_demand(batch: DataFrame, batch_id: int) -> None:
    rows = batch.select("zone_id", F.unix_timestamp("window.start").alias("slot"), "requests").collect()
    r = redis_store.client()
    n = redis_store.write_demand(r, ((x.zone_id, x.slot, x.requests) for x in rows))
    redis_store.bump_stats(r, demand_batches=1, demand_window_updates=n)
    redis_store.refresh_live(r)


# ------------------------------------------------------------------ query 2: all events
def handle_events(batch: DataFrame, batch_id: int) -> None:
    batch = batch.persist()
    r = redis_store.client()

    bad = batch.where(F.col("reason").isNotNull())
    n_bad = bad.count()
    if n_bad:
        (bad.select(F.col("reason").alias("key"),
                    F.to_json(F.struct("reason", F.col("topic").alias("source_topic"), "payload",
                                       F.col("kafka_ts").cast("string").alias("kafka_ts"))).alias("value"))
         .write.format("kafka").option("kafka.bootstrap.servers", bootstrap())
         .option("topic", topic("dead_letter")).save())

    good = batch.where(F.col("reason").isNull())
    trips = (good.where(F.col("event_type") == "ride_requested")
             .select("ride_id", "pickup_zone_id", "dropoff_zone_id",
                     (F.unix_micros("event_ts") / 1000).cast("long").alias("request_ms")))
    redis_store.write_trips(r, (x.asDict() for x in trips.toLocalIterator()))
    latest = (good.where(F.col("event_type") == "driver_status")
              .withColumn("rn", F.row_number().over(Window.partitionBy("driver_id").orderBy(F.col("event_ts").desc())))
              .where("rn = 1")
              .select("driver_id", "status", "zone_id", "ride_id",
                      (F.unix_micros("event_ts") / 1000).cast("long").alias("event_ms")))
    applied = redis_store.apply_driver_events(r, [x.asDict() for x in latest.collect()])

    agg = good.groupBy().agg(
        F.sum(F.when(F.col("event_type") == "ride_requested", 1).otherwise(0)).alias("rides"),
        F.sum(F.when(F.col("event_type") == "driver_status", 1).otherwise(0)).alias("drivers"),
        F.max(F.unix_micros("event_ts")).alias("max_us")).first()
    redis_store.bump_stats(r, event_batches=1, ride_events=agg["rides"] or 0, driver_events=agg["drivers"] or 0,
                           dead_letters=n_bad, driver_updates=applied,
                           last_event_ms=(agg["max_us"] or 0) // 1000)
    redis_store.refresh_live(r)
    batch.unpersist()


def main() -> None:
    p = argparse.ArgumentParser(prog="python -m streaming.spark.zone_stream")
    p.add_argument("--until-idle", type=int, help="stop after this many seconds with no new events")
    args = p.parse_args()
    s = cfg()["stream"]
    checkpoint = ROOT / s["checkpoint_dir"]

    spark = get_spark("zone_stream", kafka=True)
    spark.conf.set("spark.sql.shuffle.partitions", "6")       # small state, low latency
    raw = (spark.readStream.format("kafka")
           .option("kafka.bootstrap.servers", bootstrap())
           .option("subscribe", f"{topic('ride_requests')},{topic('driver_status')}")
           .option("startingOffsets", "earliest")
           .option("maxOffsetsPerTrigger", s["max_offsets_per_trigger"])
           .option("failOnDataLoss", "false")
           .load())
    events = parse(raw)

    demand = (events.where(F.col("reason").isNull() & (F.col("event_type") == "ride_requested"))
              .withWatermark("event_ts", s["watermark"])
              .groupBy(F.window("event_ts", s["window"]), F.col("pickup_zone_id").alias("zone_id"))
              .agg(F.count(F.lit(1)).alias("requests")))
    q1 = (demand.writeStream.outputMode("update").foreachBatch(write_demand)
          .option("checkpointLocation", str(checkpoint / "demand")).trigger(processingTime=s["trigger"])
          .queryName("demand").start())
    q2 = (events.writeStream.foreachBatch(handle_events)
          .option("checkpointLocation", str(checkpoint / "events")).trigger(processingTime=s["trigger"])
          .queryName("events").start())
    print(f"streaming from {bootstrap()} -> {redis_store.redis_url()} (trigger {s['trigger']}, "
          f"window {s['window']}, watermark {s['watermark']})", flush=True)

    idle_since = time.monotonic()
    while q1.isActive and q2.isActive:
        time.sleep(10)
        rows = sum((q.lastProgress or {}).get("numInputRows", 0) for q in (q1, q2))
        if rows:
            idle_since = time.monotonic()
            prog = q2.lastProgress or {}
            print(f"  batch {prog.get('batchId')}: {rows:,} rows, "
                  f"{prog.get('processedRowsPerSecond', 0):,.0f} rows/s", flush=True)
        elif args.until_idle and time.monotonic() - idle_since > args.until_idle:
            print(f"no new events for {args.until_idle}s: stopping", flush=True)
            break
    for q in (q1, q2):
        if q.exception():
            raise q.exception()
        q.stop()
    spark.stop()


if __name__ == "__main__":
    main()
