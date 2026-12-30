# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Background threads for work a realtime loop must never wait on.

Exceptions are not caught: a processor that raises kills its thread through
``threading.excepthook``, taking the process down rather than dropping a result.
"""
from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from typing import Callable, Generic, List, Optional, TypeVar

_Job = TypeVar("_Job")
_Result = TypeVar("_Result")
_Key = TypeVar("_Key")
_Value = TypeVar("_Value")


class BackgroundWorker(Generic[_Job, _Result]):
    """Single-consumer background thread that runs an injected ``processor``.

    Jobs are processed FIFO by one consumer, so any state the processor owns is
    mutated by exactly one thread and needs no locking. Results are collected on
    an output queue and drained non-blocking by the consumer at its own cadence;
    a processor returning None yields no result.
    """

    _STOP = object()

    def __init__(
        self,
        processor: Callable[[_Job], Optional[_Result]],
        *,
        name: str,
    ) -> None:
        self._processor = processor
        self._name = name
        self._jobs: "queue.Queue[object]" = queue.Queue()
        self._results: "queue.Queue[_Result]" = queue.Queue()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError(f"BackgroundWorker {self._name} already started")
        self._thread = threading.Thread(target=self._run, name=self._name, daemon=True)
        self._thread.start()

    def submit(self, job: _Job) -> None:
        """Enqueue a job. Never blocks the caller."""
        if self._thread is None:
            raise RuntimeError(f"BackgroundWorker {self._name} is not running; a job submitted now would never run")
        self._jobs.put(job)

    def poll_results(self) -> List[_Result]:
        """Drain all ready results without blocking. Empty list when idle."""
        drained: List[_Result] = []
        while True:
            try:
                drained.append(self._results.get_nowait())
            except queue.Empty:
                break
        return drained

    def wait_until_idle(self, *, timeout: Optional[float] = None) -> bool:
        """Block until every submitted job has finished processing.

        Returns True if the worker drained within the timeout, False otherwise.
        For session-end / shutdown / tests where the per-frame drain won't fire
        again. Mirrors ``queue.Queue.join`` but with a timeout.
        """
        deadline = None if timeout is None else time.perf_counter() + timeout
        with self._jobs.all_tasks_done:
            while self._jobs.unfinished_tasks:
                remaining = None if deadline is None else deadline - time.perf_counter()
                if remaining is not None and remaining <= 0:
                    return False
                self._jobs.all_tasks_done.wait(remaining)
        return True

    def close(self) -> None:
        """Take no more jobs. Never blocks: the thread finishes the queued ones, then exits.

        The thread references everything its processor reaches, so a worker that
        is never closed keeps its owner's whole object graph alive for the life
        of the process.
        """
        if self._thread is None:
            return
        self._jobs.put(self._STOP)
        self._thread = None

    def stop(self, *, timeout: Optional[float] = None) -> None:
        """Close, then wait up to ``timeout`` for the queued jobs to finish."""
        thread = self._thread
        self.close()
        if thread is not None:
            thread.join(timeout=timeout)

    @property
    def pending_jobs(self) -> int:
        """Approximate backlog depth, for backpressure logging."""
        return self._jobs.qsize()

    def _run(self) -> None:
        while True:
            job = self._jobs.get()
            try:
                if job is self._STOP:
                    return
                result = self._processor(job)  # type: ignore[arg-type]
                if result is not None:
                    self._results.put(result)
            finally:
                self._jobs.task_done()


@dataclass(frozen=True, slots=True)
class _Computation(Generic[_Key]):
    ticket: int
    key: _Key


@dataclass(frozen=True, slots=True)
class _Landed(Generic[_Key, _Value]):
    ticket: int
    key: _Key
    value: _Value


_NOTHING_REQUESTED = object()


class BackgroundMemo(Generic[_Key, _Value]):
    """The value of a pure ``compute(key)`` for the one key currently wanted, computed off-thread.

    Only the latest request matters; values for keys no longer requested are dropped.
    Every method runs on the owner's thread and results are installed only there,
    so the memo's own state needs no lock.
    """

    def __init__(self, compute: Callable[[_Key], _Value], *, name: str) -> None:
        self._compute = compute
        self._name = name
        self._worker: Optional[BackgroundWorker[_Computation[_Key], _Landed[_Key, _Value]]] = None
        self._key: object = _NOTHING_REQUESTED
        self._value: Optional[_Value] = None
        self._tickets_issued = 0
        # The ticket whose landing brings the value up to date: the latest
        # computation submitted for the requested key.
        self._awaited_ticket = 0
        self._pending = False
        self._generation = 0
        self._closed = False

    def request(self, key: _Key) -> None:
        """Want ``key``'s value from now on, computing it unless it is already wanted."""
        if self._key is not _NOTHING_REQUESTED and self._key == key:
            return
        self._key = key
        self._value = None
        self._submit()

    def refresh(self) -> None:
        """Compute the requested key again; its current value is served until the new one lands."""
        if self._key is _NOTHING_REQUESTED:
            raise RuntimeError(f"BackgroundMemo {self._name}: refresh() with no key requested")
        self._submit()

    def clear(self) -> None:
        """Want nothing: the value goes, and whatever is still computing is dropped as it lands."""
        self._key = _NOTHING_REQUESTED
        self._value = None
        self._pending = False

    def get(self) -> Optional[_Value]:
        """The requested key's value, or None until one has landed for it."""
        self._install_landed()
        return self._value

    @property
    def pending(self) -> bool:
        """Whether the requested key's latest computation has yet to land."""
        self._install_landed()
        return self._pending

    @property
    def generation(self) -> int:
        """How many values have landed for requested keys, over the memo's life.

        Lets an owner that deferred on a pending value tell, later, that a
        value has landed since - even one that landed before it looked again.
        """
        self._install_landed()
        return self._generation

    def wait_until_idle(self, *, timeout: Optional[float] = None) -> bool:
        """Block until every submitted computation has finished. For tests, which cannot drive on."""
        if self._worker is None:
            return True
        return self._worker.wait_until_idle(timeout=timeout)

    def close(self) -> None:
        """Stop computing for good; a request after this raises."""
        self._closed = True
        if self._worker is not None:
            self._worker.close()

    def _submit(self) -> None:
        if self._closed:
            raise RuntimeError(f"BackgroundMemo {self._name} is closed; a request now would never be computed")
        if self._worker is None:
            self._worker = BackgroundWorker(self._computed, name=self._name)
            self._worker.start()
        self._tickets_issued += 1
        self._awaited_ticket = self._tickets_issued
        self._pending = True
        self._worker.submit(_Computation(ticket=self._tickets_issued, key=self._key))

    def _computed(self, computation: _Computation[_Key]) -> _Landed[_Key, _Value]:
        return _Landed(
            ticket=computation.ticket,
            key=computation.key,
            value=self._compute(computation.key),
        )

    def _install_landed(self) -> None:
        if self._worker is None:
            return
        for landed in self._worker.poll_results():
            if self._key is _NOTHING_REQUESTED or landed.key != self._key:
                continue
            self._value = landed.value
            self._generation += 1
            if landed.ticket == self._awaited_ticket:
                self._pending = False
