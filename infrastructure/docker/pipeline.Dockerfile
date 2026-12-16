# Batch pipeline image: Python 3.12 + Java 17 + PySpark + the S3A connector.
# The project is mounted at /app at run time, so code changes need no rebuild.
FROM python:3.12-slim-bookworm

RUN apt-get update \
 && apt-get install -y --no-install-recommends openjdk-17-jre-headless procps \
 && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    SPARK_IVY_DIR=/opt/ivy \
    TZ=UTC

COPY requirements-pipeline.txt /tmp/requirements-pipeline.txt
RUN pip install --no-cache-dir -r /tmp/requirements-pipeline.txt

# Resolve hadoop-aws (matching PySpark's bundled Hadoop) and the AWS SDK into the image,
# so jobs start without network downloads.
COPY common/spark_packages.py /opt/spark_packages.py
RUN python /opt/spark_packages.py

WORKDIR /app

# ML libraries in their own layer, so adding them does not rebuild Java/Spark above.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*   # LightGBM needs OpenMP
COPY requirements-ml.txt /tmp/requirements-ml.txt
RUN pip install --no-cache-dir -r /tmp/requirements-ml.txt

# Streaming (Week 3): Kafka + Redis clients, and the Spark Kafka connector jars.
COPY requirements-streaming.txt /tmp/requirements-streaming.txt
RUN pip install --no-cache-dir -r /tmp/requirements-streaming.txt
COPY common/spark_packages.py /opt/spark_packages.py
RUN python /opt/spark_packages.py

# Serving (Week 4): FastAPI gateway.
COPY requirements-serving.txt /tmp/requirements-serving.txt
RUN pip install --no-cache-dir -r /tmp/requirements-serving.txt

# Monitoring + dashboard (Week 5): Prometheus client, Streamlit, PyDeck, Plotly.
COPY requirements-monitoring.txt /tmp/requirements-monitoring.txt
RUN pip install --no-cache-dir -r /tmp/requirements-monitoring.txt
