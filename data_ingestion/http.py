"""HTTP download into the local raw cache (data/raw/...)."""
from __future__ import annotations

import pathlib

import requests
from tqdm import tqdm


class NotPublished(Exception):
    """The source returned 404: the TLC has not published that month yet."""


def download(url: str, dest: pathlib.Path, *, force: bool = False) -> pathlib.Path:
    """Stream `url` to `dest` via a .part file, so an interrupted run never leaves a
    truncated file that looks complete. Existing non-empty files are reused."""
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=60) as r:
        if r.status_code == 404:
            raise NotPublished(url)
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(tmp, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as bar:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
    tmp.replace(dest)
    return dest
