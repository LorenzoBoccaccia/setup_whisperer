# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for the background worker and the memo built on it.

These cover the threading contract only (FIFO processing, off-thread execution,
non-blocking drain, fail-fast on a processor error, ``None`` filtering, and the
memo's request/refresh/stale-drop rules). Every processor is faked, so no DB or
fitting is exercised here.
"""
import gc
import threading
import time
import weakref
from unittest.mock import patch

import pytest

from utils.background_worker import BackgroundMemo, BackgroundWorker


def _wait_until(predicate, timeout=2.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return False


def test_processes_jobs_and_results_are_drainable():
    worker = BackgroundWorker(lambda job: job * 2, name="test-worker")
    worker.start()
    try:
        for n in range(5):
            worker.submit(n)
        assert _wait_until(lambda: len(worker.poll_results()) == 0 and worker.pending_jobs == 0)
    finally:
        worker.stop(timeout=2.0)


def test_results_preserve_submission_order():
    worker = BackgroundWorker(lambda job: job, name="test-worker")
    worker.start()
    try:
        for n in range(20):
            worker.submit(n)
        collected = []
        assert _wait_until(lambda: _collect(worker, collected) == 20)
        assert collected == list(range(20))
    finally:
        worker.stop(timeout=2.0)


def _collect(worker, sink):
    sink.extend(worker.poll_results())
    return len(sink)


def test_processor_runs_off_the_caller_thread():
    caller_thread = threading.current_thread().ident
    seen = {}

    def processor(job):
        seen["thread"] = threading.current_thread().ident
        return job

    worker = BackgroundWorker(processor, name="test-worker")
    worker.start()
    try:
        worker.submit(1)
        assert _wait_until(lambda: "thread" in seen)
        assert seen["thread"] != caller_thread
    finally:
        worker.stop(timeout=2.0)


def test_none_results_are_not_emitted():
    # Even jobs return a value, odd jobs return None (e.g. non-player laps).
    worker = BackgroundWorker(lambda job: job if job % 2 == 0 else None, name="test-worker")
    worker.start()
    try:
        for n in range(6):
            worker.submit(n)
        collected = []
        assert _wait_until(lambda: _collect(worker, collected) == 3)
        assert collected == [0, 2, 4]
    finally:
        worker.stop(timeout=2.0)


def test_a_processor_exception_reaches_the_thread_excepthook():
    # main.py's excepthook takes the process down from there; a dropped job is
    # a result that silently never arrives.
    def processor(job):
        raise ValueError("simulated failure")

    raised = []
    worker = BackgroundWorker(processor, name="test-worker")
    with patch("threading.excepthook", side_effect=lambda args: raised.append(args.exc_type)):
        worker.start()
        worker.submit("boom")
        assert _wait_until(lambda: raised)
    worker.stop(timeout=2.0)
    assert raised == [ValueError]


def test_poll_results_is_non_blocking_when_idle():
    worker = BackgroundWorker(lambda job: job, name="test-worker")
    worker.start()
    try:
        # No jobs submitted: drain must return immediately, not block.
        start = time.time()
        assert worker.poll_results() == []
        assert time.time() - start < 0.5
    finally:
        worker.stop(timeout=2.0)


def test_double_start_is_rejected():
    worker = BackgroundWorker(lambda job: job, name="test-worker")
    worker.start()
    try:
        with pytest.raises(RuntimeError):
            worker.start()
    finally:
        worker.stop(timeout=2.0)


def test_stop_before_start_is_noop():
    worker = BackgroundWorker(lambda job: job, name="test-worker")
    worker.stop()  # must not raise


def test_close_does_not_wait_and_the_queued_jobs_still_run():
    release = threading.Event()
    done = []
    worker = BackgroundWorker(lambda job: (release.wait(timeout=5.0), done.append(job)), name="test-worker")
    worker.start()
    worker.submit("queued")
    started = time.perf_counter()
    worker.close()
    assert time.perf_counter() - started < 0.5
    release.set()
    assert _wait_until(lambda: done == ["queued"])


def test_a_job_submitted_after_close_raises():
    worker = BackgroundWorker(lambda job: job, name="test-worker")
    worker.start()
    worker.close()
    with pytest.raises(RuntimeError):
        worker.submit("never runs")


def test_a_closed_worker_releases_what_its_processor_references():
    # The processor is a bound method, so a running thread keeps its owner
    # alive; a stopped worker must not retain it.
    class Owner:
        def __init__(self):
            self.worker = BackgroundWorker(self.process, name="test-worker")
            self.worker.start()

        def process(self, job):
            return job

    owner = Owner()
    thread = owner.worker._thread
    alive = weakref.ref(owner)
    owner.worker.close()
    del owner
    assert _wait_until(lambda: not thread.is_alive())
    gc.collect()
    assert alive() is None


class _HeldCompute:
    """A compute that records each key and its thread, and waits for release per key."""

    def __init__(self):
        self.calls = []
        self.threads = []
        self._released = {}

    def hold(self, key):
        self._released[key] = threading.Event()

    def release(self, key):
        self._released[key].set()

    def __call__(self, key):
        self.calls.append(key)
        self.threads.append(threading.current_thread().ident)
        if key in self._released:
            assert self._released[key].wait(timeout=5.0)
        return f"value-{key}"


def _memo(compute, name="test-memo"):
    return BackgroundMemo(compute, name=name)


def test_memo_computes_off_the_caller_thread_and_serves_once_landed():
    compute = _HeldCompute()
    memo = _memo(compute)

    memo.request("a")
    assert memo.wait_until_idle(timeout=5.0)

    assert memo.get() == "value-a"
    assert len(compute.threads) == 1
    assert compute.threads[0] != threading.current_thread().ident


def test_memo_serves_nothing_while_the_value_is_pending():
    compute = _HeldCompute()
    compute.hold("a")
    memo = _memo(compute)

    memo.request("a")

    assert memo.pending
    assert memo.get() is None
    compute.release("a")
    assert memo.wait_until_idle(timeout=5.0)
    assert not memo.pending
    assert memo.get() == "value-a"


def test_memo_does_not_recompute_a_key_already_requested():
    compute = _HeldCompute()
    memo = _memo(compute)

    memo.request("a")
    memo.request("a")
    assert memo.wait_until_idle(timeout=5.0)
    memo.request("a")
    assert memo.wait_until_idle(timeout=5.0)

    assert compute.calls == ["a"]


def test_memo_drops_a_value_that_lands_for_a_key_no_longer_requested():
    compute = _HeldCompute()
    compute.hold("a")
    memo = _memo(compute)

    memo.request("a")
    memo.request("b")
    compute.release("a")
    assert memo.wait_until_idle(timeout=5.0)

    assert compute.calls == ["a", "b"]
    assert memo.get() == "value-b"
    assert memo.generation == 1


def test_memo_stays_pending_while_only_a_stale_key_has_landed():
    compute = _HeldCompute()
    compute.hold("b")
    memo = _memo(compute)

    memo.request("a")
    memo.request("b")
    assert _wait_until(lambda: compute.calls == ["a", "b"])

    assert memo.pending
    assert memo.get() is None
    compute.release("b")
    assert memo.wait_until_idle(timeout=5.0)
    assert memo.get() == "value-b"


def test_memo_refresh_recomputes_and_serves_the_old_value_meanwhile():
    results = iter(["first", "second"])
    released = threading.Event()

    def compute(key):
        value = next(results)
        if value == "second":
            assert released.wait(timeout=5.0)
        return value

    memo = _memo(compute)
    memo.request("a")
    assert memo.wait_until_idle(timeout=5.0)

    memo.refresh()

    assert memo.pending
    assert memo.get() == "first"
    released.set()
    assert memo.wait_until_idle(timeout=5.0)
    assert not memo.pending
    assert memo.get() == "second"


def test_memo_refresh_with_nothing_requested_is_rejected():
    memo = _memo(_HeldCompute())
    with pytest.raises(RuntimeError):
        memo.refresh()


def test_memo_clear_drops_the_value_and_whatever_is_still_computing():
    compute = _HeldCompute()
    memo = _memo(compute)
    memo.request("a")
    assert memo.wait_until_idle(timeout=5.0)
    assert memo.get() == "value-a"
    compute.hold("b")
    memo.request("b")

    memo.clear()
    compute.release("b")
    assert memo.wait_until_idle(timeout=5.0)

    assert memo.get() is None
    assert not memo.pending


def test_memo_generation_counts_a_landing_even_before_anyone_looks():
    # An owner that deferred on a pending value compares generations to learn
    # that one landed since - including a landing it never saw as pending.
    compute = _HeldCompute()
    memo = _memo(compute)
    before = memo.generation

    memo.request("a")
    assert memo.wait_until_idle(timeout=5.0)

    assert memo.generation == before + 1


def test_memo_request_after_close_raises():
    memo = _memo(_HeldCompute())
    memo.request("a")
    memo.close()
    with pytest.raises(RuntimeError):
        memo.request("b")


def test_memo_closed_before_any_request_never_computes():
    memo = _memo(_HeldCompute())
    memo.close()
    with pytest.raises(RuntimeError):
        memo.request("a")


def test_memo_starts_no_thread_until_the_first_request():
    name = "test-memo-lazy-start"
    memo = _memo(_HeldCompute(), name=name)

    assert memo.get() is None
    assert not memo.pending
    assert memo.wait_until_idle(timeout=5.0)
    assert name not in {thread.name for thread in threading.enumerate()}

    memo.request("a")

    assert name in {thread.name for thread in threading.enumerate()}


def test_memo_compute_exception_reaches_the_thread_excepthook():
    def compute(key):
        raise ValueError("simulated failure")

    raised = []
    memo = _memo(compute)
    with patch("threading.excepthook", side_effect=lambda args: raised.append(args.exc_type)):
        memo.request("boom")
        assert _wait_until(lambda: raised)
    assert raised == [ValueError]
