"""Maven coordinates for the S3A and Kafka connectors that match PySpark's bundled Hadoop / Spark.

Standalone (no project imports): the Docker build runs it to pre-fetch the jars.
    python common/spark_packages.py
"""
from __future__ import annotations

import glob
import os
import re

IVY_DIR = os.environ.get("SPARK_IVY_DIR", "/opt/ivy")


def hadoop_version() -> str:
    import pyspark

    jars = glob.glob(os.path.join(os.path.dirname(pyspark.__file__), "jars", "hadoop-client-api-*.jar"))
    if not jars:
        raise RuntimeError("hadoop-client-api jar not found in the PySpark install")
    return re.search(r"hadoop-client-api-(.+)\.jar$", os.path.basename(jars[0])).group(1)


def s3a_packages() -> str:
    # hadoop-aws pulls the matching AWS SDK bundle transitively.
    return f"org.apache.hadoop:hadoop-aws:{hadoop_version()}"


def kafka_packages() -> str:
    """Structured Streaming Kafka source/sink for this PySpark (Spark 4 = Scala 2.13)."""
    import pyspark

    return f"org.apache.spark:spark-sql-kafka-0-10_2.13:{pyspark.__version__}"


def all_packages() -> str:
    return f"{s3a_packages()},{kafka_packages()}"


if __name__ == "__main__":
    from pyspark.sql import SparkSession

    print(f"resolving {all_packages()} into {IVY_DIR}")
    spark = (
        SparkSession.builder.master("local[1]")
        .config("spark.jars.packages", all_packages())
        .config("spark.jars.ivy", IVY_DIR)
        .getOrCreate()
    )
    spark.stop()
