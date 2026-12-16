"""SparkSession factory: local mode, UTC, dynamic partition overwrite, S3A wired to the lake."""
from __future__ import annotations

import contextlib
import os

from pyspark.sql import SparkSession

from common import lake
from common.config import load_config
from common.spark_packages import IVY_DIR, kafka_packages, s3a_packages


@contextlib.contextmanager
def _without_neon_aws_env():
    """The JVM inherits this process's environment. Hide Neon's AWS_* variables while it
    starts, so the AWS SDK inside S3A can never pick up Neon credentials or endpoint."""
    hidden = {k: os.environ.pop(k) for k in list(os.environ) if k.startswith("AWS_")}
    try:
        yield
    finally:
        os.environ.update(hidden)


def get_spark(app: str, *, s3: bool = True, kafka: bool = False) -> SparkSession:
    cfg = load_config("spark")
    builder = (
        SparkSession.builder.appName(app)
        .master(os.environ.get("SPARK_MASTER", cfg["master"]))
        .config("spark.driver.memory", os.environ.get("SPARK_DRIVER_MEMORY", cfg["driver_memory"]))
    )
    for key, value in cfg["conf"].items():
        builder = builder.config(key, str(value))

    if s3:
        s = lake.settings()
        builder = (
            builder.config("spark.jars.packages", ",".join([s3a_packages()] + ([kafka_packages()] if kafka else [])))
            .config("spark.jars.ivy", IVY_DIR)
            .config("spark.hadoop.fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem")
            .config("spark.hadoop.fs.s3a.endpoint", s.endpoint)
            .config("spark.hadoop.fs.s3a.endpoint.region", s.region)
            .config("spark.hadoop.fs.s3a.path.style.access", "true")
            .config("spark.hadoop.fs.s3a.connection.ssl.enabled", str(s.endpoint.startswith("https")).lower())
            .config("spark.hadoop.fs.s3a.access.key", s.access_key)
            .config("spark.hadoop.fs.s3a.secret.key", s.secret_key)
            .config("spark.hadoop.fs.s3a.aws.credentials.provider",
                    "org.apache.hadoop.fs.s3a.SimpleAWSCredentialsProvider")
            .config("spark.hadoop.fs.s3a.fast.upload", "true")
            .config("spark.hadoop.mapreduce.fileoutputcommitter.algorithm.version", "2")
        )

    with _without_neon_aws_env():
        spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark
