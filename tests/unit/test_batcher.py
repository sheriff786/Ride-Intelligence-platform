"""Week 6: dynamic batching of model calls (serving/batcher.py)."""
import threading
import time

import pytest

from serving.batcher import DynamicBatcher


def test_each_caller_gets_its_own_result():
    b = DynamicBatcher(lambda xs: [x * 10 for x in xs], "t1", max_batch=8, max_wait_ms=5)
    try:
        out = {}
        threads = [threading.Thread(target=lambda i=i: out.__setitem__(i, b(i))) for i in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert out == {i: i * 10 for i in range(20)}
    finally:
        b.stop()


def test_concurrent_requests_share_model_calls():
    calls = []

    def fn(xs):
        calls.append(len(xs))
        time.sleep(0.02)                               # a model call
        return xs

    b = DynamicBatcher(fn, "t2", max_batch=64, max_wait_ms=10)
    try:
        threads = [threading.Thread(target=b, args=(i,)) for i in range(32)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert sum(calls) == 32 and len(calls) < 8      # 32 requests, a handful of model calls
    finally:
        b.stop()


def test_batch_size_is_capped():
    calls = []
    b = DynamicBatcher(lambda xs: calls.append(len(xs)) or xs, "t3", max_batch=4, max_wait_ms=50)
    try:
        futs = [b.submit(i) for i in range(10)]
        assert [f.result(timeout=5) for f in futs] == list(range(10))
        assert max(calls) <= 4
    finally:
        b.stop()


def test_a_failing_batch_fails_only_its_requests():
    def fn(xs):
        if "bad" in xs:
            raise ValueError("bad input")
        return xs

    b = DynamicBatcher(fn, "t4", max_batch=1, max_wait_ms=0)
    try:
        with pytest.raises(ValueError):
            b("bad")
        assert b("good") == "good"                     # the worker survives
    finally:
        b.stop()
