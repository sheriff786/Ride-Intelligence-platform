"""Streaming settings from configs/streaming.yaml, with env overrides for host vs Docker."""
from __future__ import annotations

import functools
import os

from common.config import load_config


@functools.lru_cache
def cfg() -> dict:
    return load_config("streaming")


def bootstrap() -> str:
    return os.environ.get("KAFKA_BOOTSTRAP", cfg()["kafka"]["bootstrap"])


def topic(name: str) -> str:
    return cfg()["kafka"]["topics"][name]["name"]


def redis_url() -> str:
    return os.environ.get("REDIS_URL", cfg()["redis"]["url"])
