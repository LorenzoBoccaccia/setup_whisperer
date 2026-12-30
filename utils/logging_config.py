# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

import copy
import logging
import sys


class _PendingRun:
    """The run of identical lines a single call site is currently repeating."""

    __slots__ = ("record", "message", "count")

    def __init__(self, record: logging.LogRecord, message: str):
        self.record = record
        self.message = message
        self.count = 1


class DuplicateCollapsingHandler(logging.Handler):
    """Forwards records to a target handler, collapsing repeated lines per call site.

    The first occurrence is written immediately; repeats are counted and flushed
    as '<line> (xN)' when the site logs something different, or on flush/close.
    """

    def __init__(self, target: logging.Handler):
        super().__init__(target.level)
        self._target = target
        self._pending: dict[tuple, _PendingRun] = {}

    def emit(self, record: logging.LogRecord) -> None:
        key = (record.name, record.levelno, record.pathname, record.lineno)
        message = record.getMessage()
        pending = self._pending.get(key)
        if pending is not None:
            if pending.message == message:
                pending.count += 1
                return
            self._flush_run(pending)
        self._pending[key] = _PendingRun(record, message)
        self._target.handle(record)

    def _flush_run(self, pending: _PendingRun) -> None:
        if pending.count <= 1:
            return
        summary = copy.copy(pending.record)
        summary.msg = f"{pending.message} (x{pending.count})"
        summary.args = None
        self._target.handle(summary)

    def flush(self) -> None:
        with self.lock:
            for pending in self._pending.values():
                self._flush_run(pending)
            self._pending.clear()
        self._target.flush()

    def close(self) -> None:
        # The target closes itself via logging.shutdown (it was created first,
        # so it is processed after this wrapper); only the pending counts
        # must be pushed out here.
        self.flush()
        super().close()


def setup_logging(log_file):
    """Logging for a standalone entry point such as a test or ad-hoc script.

    ``log_file`` has no default because it is opened in "w" mode.
    """
    formatter = logging.Formatter('%(name)s - %(levelname)s - %(message)s')

    file_handler = logging.FileHandler(log_file, mode="w", encoding='utf-8')
    file_handler.setFormatter(formatter)
    file_handler.setLevel(logging.INFO)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    stream_handler.setLevel(logging.INFO)

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    for target in (file_handler, stream_handler):
        logger.addHandler(DuplicateCollapsingHandler(target))

    return logger
