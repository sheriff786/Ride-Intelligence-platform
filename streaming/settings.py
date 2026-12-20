"""Streaming settings from configs/streaming.yaml, with env overrides for host vs Docker.

Env overrides (all optional):
  KAFKA_BOOTSTRAP         broker address (host: localhost:29092)
  REDIS_URL               Redis database (host: redis://localhost:6379/0)
  KAFKA_TOPIC_PREFIX      prepended to every topic name, e.g. "it-" for an isolated run
  STREAM_CHECKPOINT_DIR   Spark checkpoint folder (relative to the project root)

The integration test (tests/integration) uses the last two plus a separate Redis database,
so it runs next to a live replay without touching its topics, checkpoints or state.
"""
from __future__ import annotations

import copy
import functools
import os

from common.config import load_config


@functools.lru_cache
def cfg() -> dict:
    c = copy.deepcopy(load_config("streaming"))
    prefix = os.environ.get("KAFKA_TOPIC_PREFIX", "")
    for t in c["kafka"]["topics"].values():
        t["name"] = prefix + t["name"]
    if os.environ.get("STREAM_CHECKPOINT_DIR"):
        c["stream"]["checkpoint_dir"] = os.environ["STREAM_CHECKPOINT_DIR"]
    return c


def bootstrap() -> str:
    return os.environ.get("KAFKA_BOOTSTRAP", cfg()["kafka"]["bootstrap"])


def topic(name: str) -> str:
    return cfg()["kafka"]["topics"][name]["name"]


def redis_url() -> str:
    return os.environ.get("REDIS_URL", cfg()["redis"]["url"])
