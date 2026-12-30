# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

import logging
import unittest

from utils.logging_config import DuplicateCollapsingHandler


class _RecordingHandler(logging.Handler):
    def __init__(self):
        super().__init__()
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(record.getMessage())


class TestDuplicateCollapsingHandler(unittest.TestCase):
    def setUp(self):
        self.target = _RecordingHandler()
        self.handler = DuplicateCollapsingHandler(self.target)
        self.logger = logging.getLogger(f"test.dedup.{self.id()}")
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False
        self.logger.addHandler(self.handler)

    def tearDown(self):
        self.logger.removeHandler(self.handler)

    def test_distinct_lines_pass_through_unchanged(self):
        self.logger.info("a")
        self.logger.info("b")
        self.assertEqual(self.target.lines, ["a", "b"])

    def test_repeats_collapse_into_count_when_the_site_changes_message(self):
        for _ in range(3):
            self.logger.info("a")
        self.logger.info("b")  # different call site: does not flush "a"
        self.handler.flush()
        self.assertEqual(self.target.lines, ["a", "b", "a (x3)"])

    def test_same_site_changing_message_flushes_previous_run(self):
        for value in ("a", "a", "a", "b"):
            self.logger.info(value)
        self.assertEqual(self.target.lines, ["a", "a (x3)", "b"])

    def test_first_occurrence_is_forwarded_immediately(self):
        for _ in range(2):
            self.logger.info("a")
        self.assertEqual(self.target.lines, ["a"])

    def test_interleaved_sites_each_collapse_their_own_run(self):
        # Two sites logging every tick alternate, so a strictly-consecutive
        # rule never sees a repeat and writes all of them.
        for _ in range(3):
            self.logger.info("diag state")
            self.logger.info("aborted")
        self.handler.flush()
        self.assertEqual(
            self.target.lines,
            ["diag state", "aborted", "diag state (x3)", "aborted (x3)"],
        )

    def test_flush_emits_pending_count(self):
        for _ in range(2):
            self.logger.info("a")
        self.handler.flush()
        self.assertEqual(self.target.lines, ["a", "a (x2)"])

    def test_close_emits_pending_count(self):
        for _ in range(3):
            self.logger.info("a")
        self.handler.close()
        self.assertEqual(self.target.lines, ["a", "a (x3)"])

    def test_flush_without_repeats_adds_nothing(self):
        self.logger.info("a")
        self.handler.flush()
        self.assertEqual(self.target.lines, ["a"])

    def test_run_restarts_after_flush(self):
        for _ in range(2):
            self.logger.info("a")
        self.handler.flush()
        for _ in range(2):
            self.logger.info("a")
        self.handler.flush()
        self.assertEqual(self.target.lines, ["a", "a (x2)", "a", "a (x2)"])

    def test_dedup_uses_interpolated_message(self):
        for value in (30, 30, 31):
            self.logger.info("laps=%d", value)
        self.assertEqual(self.target.lines, ["laps=30", "laps=30 (x2)", "laps=31"])

    def test_same_message_different_level_is_a_separate_run(self):
        for _ in range(2):
            self.logger.info("a")
        self.logger.warning("a")
        self.handler.flush()
        self.assertEqual(self.target.lines, ["a", "a", "a (x2)"])


if __name__ == "__main__":
    unittest.main()
