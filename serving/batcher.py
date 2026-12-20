"""Dynamic batching for model calls (Week 6): many concurrent requests, one model call.

Scoring one ETA request costs about the same as scoring 32 at once: the time goes into
pandas and the model call, not the rows. When requests run in parallel threads they also
fight over the GIL, so total throughput drops below one thread's. The batcher fixes both:

    request threads ──put──▶ queue ──▶ one worker thread: wait up to `max_wait_ms` for
                                       more (or until `max_batch`), call fn(batch) once,
                                       hand each request its own result

A request waits at most `max_wait_ms` plus one batch call. The same idea is used by model
servers such as Triton and TF Serving.
"""
from __future__ import annotations

import queue
import threading
import time
from concurrent.futures import Future
from typing import Callable

from prometheus_client import Histogram

BATCH_SIZE = Histogram("model_batch_size", "Requests scored per model call", ["model"],
                       buckets=(1, 2, 4, 8, 16, 32, 64, 128))


class DynamicBatcher:
    def __init__(self, fn: Callable[[list], list], name: str, max_batch: int = 64, max_wait_ms: float = 3.0):
        self.fn, self.name, self.max_batch, self.max_wait = fn, name, max_batch, max_wait_ms / 1000
        self._q: queue.Queue = queue.Queue()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name=f"batcher-{name}")
        self._thread.start()

    def submit(self, item) -> Future:
        fut: Future = Future()
        self._q.put((item, fut))
        return fut

    def __call__(self, item, timeout: float = 30):
        """Score one item through the batcher and return its result (blocking)."""
        return self.submit(item).result(timeout=timeout)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                first = self._q.get(timeout=0.5)
            except queue.Empty:
                continue
            batch = [first]
            deadline = time.perf_counter() + self.max_wait
            while len(batch) < self.max_batch:
                left = deadline - time.perf_counter()
                if left <= 0:
                    break
                try:
                    batch.append(self._q.get(timeout=left))
                except queue.Empty:
                    break
            items, futures = zip(*batch)
            BATCH_SIZE.labels(self.name).observe(len(items))
            try:
                results = self.fn(list(items))
                for fut, res in zip(futures, results):
                    fut.set_result(res)
            except Exception as exc:                   # one bad batch fails its own requests only
                for fut in futures:
                    if not fut.done():
                        fut.set_exception(exc)

    def stop(self) -> None:
        self._stop.set()
