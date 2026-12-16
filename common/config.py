"""Settings shared by every job: YAML files in configs/ plus environment variables.

Environment comes from the process first, then `.env`, then `.env.local` (written by
`neon env pull` / `neon deploy`). Values already set in the process always win, so
docker compose can override anything.
"""
from __future__ import annotations

import functools
import os
import pathlib

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:  # python-dotenv is optional inside containers that get env from compose
        return
    for name in (".env", ".env.local"):
        path = ROOT / name
        if path.exists():
            load_dotenv(path, override=False)


_load_dotenv()


@functools.cache
def load_config(name: str) -> dict:
    """Read configs/<name>.yaml."""
    return yaml.safe_load((ROOT / "configs" / f"{name}.yaml").read_text(encoding="utf-8")) or {}


def require_env(key: str) -> str:
    value = os.environ.get(key)
    if not value:
        raise RuntimeError(
            f"Environment variable {key} is not set. Run `neon env pull` (Neon vars) "
            f"or check docker-compose.yml / .env.example."
        )
    return value


def default_months() -> list[str]:
    return list(load_config("data_sources")["hvfhv"]["months"])
