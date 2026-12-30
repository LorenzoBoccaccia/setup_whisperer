# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for the lap-delta accounting written behind the overlay strip.

The strip reports corner sequences and says nothing about the runs between
them, so the split the ledger logs - shown against unattributed - is the only
thing that tells a reader whether the numbers on screen could ever add up to
the lap. These pin that split, and that the four parts still describe one lap.
"""

import unittest

from ui.lap_delta_ledger import LapDeltaLedger
from ui.segment_delta_report import (
    MARK_ACCELERATION,
    MARK_BRAKING,
    MARK_ENTRY,
    MARK_EXIT,
    PhaseRun,
    RunGroup,
    SegmentDeltaReport,
    StraightProjection,
)

_MARKS = (MARK_BRAKING, MARK_ENTRY, MARK_EXIT, MARK_ACCELERATION)


def _sequence(first, last, start_delta_s, deltas, straight_s=None, straight_to=None):
    """One report as the strip latched it: runs tiling ``first``..``last``.

    ``straight_to`` is the last segment the projection speaks for; it runs
    from the segment after the sequence, as the builder lays it out.
    """
    runs = []
    edge = first
    for index, delta in enumerate(deltas):
        end = last if index == len(deltas) - 1 else edge
        runs.append(
            PhaseRun(
                mark=_MARKS[index % len(_MARKS)],
                delta_s=delta,
                start_segment=edge,
                end_segment=end,
            )
        )
        edge = end + 1
    straight = None
    if straight_s is not None:
        straight = StraightProjection(
            delta_s=straight_s,
            length_m=(straight_to - last) * 10.0,
            player_exit_kph=150.0,
            reference_exit_kph=148.0,
            first_segment=last + 1,
            last_segment=straight_to,
        )
    return SegmentDeltaReport(
        sector_start_segment=first,
        groups=(RunGroup(is_corner=True, runs=tuple(runs)),),
        straight=straight,
        start_delta_s=start_delta_s,
    )


class TestLapDeltaAccount(unittest.TestCase):
    """A lap the strip measured in three places and forecast between them."""

    def setUp(self):
        # The running delta the graph carried, segment by segment.
        self.deltas = {19: 0.15, 29: 0.22, 49: 0.25, 79: 0.60, 89: 0.75}
        self.ledger = LapDeltaLedger(
            segment_count=100, cumulative_delta=self.deltas.get
        )
        # Opens at +0.10 (already down the road), gains 0.05 across 10-19, so
        # the running delta leaves the span at +0.15. Its straight is forecast
        # at +0.04 across 20-29, where the graph actually ran to +0.22.
        self.ledger.record(
            _sequence(10, 19, 0.10, [0.02, 0.03], straight_s=0.04, straight_to=29)
        )
        self.ledger.record(_sequence(40, 49, 0.30, [-0.10, 0.05]))
        self.ledger.record(
            _sequence(70, 79, 0.40, [0.20], straight_s=0.01, straight_to=89)
        )

    def test_measured_is_the_sum_of_every_printed_run(self):
        account = self.ledger.account(lap_delta_s=0.90)
        self.assertAlmostEqual(account.measured_s, 0.20, places=9)

    def test_projected_is_the_sum_of_every_forecast(self):
        account = self.ledger.account(lap_delta_s=0.90)
        self.assertAlmostEqual(account.projected_s, 0.05, places=9)

    def test_each_projection_is_held_against_its_own_stretch(self):
        account = self.ledger.account(lap_delta_s=0.90)
        first, second = account.straights
        self.assertEqual((first.first_segment, first.last_segment), (20, 29))
        # The graph ran +0.15 -> +0.22 there against a +0.04 forecast.
        self.assertAlmostEqual(first.measured_s, 0.07, places=9)
        self.assertAlmostEqual(first.error_s, -0.03, places=9)
        # +0.60 -> +0.75 against +0.01.
        self.assertAlmostEqual(second.measured_s, 0.15, places=9)
        self.assertAlmostEqual(account.projection_error_s, -0.17, places=9)

    def test_uncovered_is_what_neither_currency_spoke_for(self):
        account = self.ledger.account(lap_delta_s=0.90)
        # Runs took 0.20 and the projected stretches really cost 0.22; the
        # rest of the lap - never measured, never forecast - carries 0.48.
        self.assertAlmostEqual(account.uncovered_s, 0.48, places=9)

    def test_coverage_counts_measured_and_projected_segments_apart(self):
        account = self.ledger.account(lap_delta_s=0.90)
        self.assertEqual(account.segments_measured, 30)
        self.assertEqual(account.segments_projected, 20)
        self.assertEqual(account.segments_uncovered, 50)
        self.assertEqual(account.segments_total, 100)
        self.assertEqual(account.sequences, 3)

    def test_the_accounting_is_logged_at_the_lap_boundary(self):
        with self.assertLogs("ui.lap_delta_ledger", level="INFO") as captured:
            self.ledger.account(lap_delta_s=0.90)
        summary = [line for line in captured.output if "Lap delta accounting" in line]
        self.assertEqual(len(summary), 1)
        self.assertIn("measured +0.200s over 3 sequences (30 segments, 300m)", summary[0])
        self.assertIn("projected +0.050s over 2 straights (20 segments, 200m)", summary[0])
        self.assertIn("off -0.170s", summary[0])
        self.assertIn("uncovered +0.480s over 50 segments (500m)", summary[0])
        self.assertIn("lap delta +0.900s", summary[0])

    def test_every_projection_is_logged_against_its_stretch(self):
        with self.assertLogs("ui.lap_delta_ledger", level="INFO") as captured:
            self.ledger.account(lap_delta_s=0.90)
        checks = [line for line in captured.output if "Straight check" in line]
        self.assertEqual(len(checks), 2)
        self.assertIn("segments 20-29 projected +0.040s", checks[0])
        self.assertIn("measured +0.070s", checks[0])
        self.assertIn("off -0.030s", checks[0])


class TestStraightOverTheLine(unittest.TestCase):
    """The last projection of a lap runs to the line, however far it reached."""

    def setUp(self):
        self.ledger = LapDeltaLedger(
            segment_count=100, cumulative_delta={79: 0.60}.get
        )
        self.ledger.record(
            _sequence(70, 79, 0.40, [0.20], straight_s=0.05, straight_to=9)
        )

    def test_the_last_straight_is_measured_against_the_lap_s_own_close(self):
        account = self.ledger.account(lap_delta_s=0.90)
        # It left the sequence at +0.60 and the lap closed at +0.90.
        self.assertAlmostEqual(account.straights[0].measured_s, 0.30, places=9)
        self.assertAlmostEqual(account.straights[0].error_s, -0.25, places=9)

    def test_only_this_lap_s_share_of_it_counts_as_covered(self):
        account = self.ledger.account(lap_delta_s=0.90)
        # Segments 80-99 are this lap's; 0-9 belong to the next one.
        self.assertEqual(account.segments_projected, 20)

    def test_the_lap_is_fully_accounted_once_it_is_measured(self):
        account = self.ledger.account(lap_delta_s=0.90)
        # Runs +0.20, that straight +0.30, and nothing before segment 70.
        self.assertAlmostEqual(account.uncovered_s, 0.40, places=9)


class TestUnreachedStraightMidLap(unittest.TestCase):
    """A straight the driver never finished is not measured off another one."""

    def setUp(self):
        self.ledger = LapDeltaLedger(
            segment_count=100, cumulative_delta={19: 0.15, 89: 0.80}.get
        )
        self.ledger.record(
            _sequence(10, 19, 0.10, [0.05], straight_s=0.04, straight_to=29)
        )
        self.ledger.record(
            _sequence(70, 79, 0.40, [0.20], straight_s=0.01, straight_to=89)
        )

    def test_an_unreachable_end_leaves_the_projection_unchecked(self):
        account = self.ledger.account(lap_delta_s=0.90)
        self.assertIsNone(account.straights[0].measured_s)
        self.assertIsNone(account.straights[0].error_s)

    def test_it_is_logged_as_unmeasurable_rather_than_guessed(self):
        with self.assertLogs("ui.lap_delta_ledger", level="INFO") as captured:
            self.ledger.account(lap_delta_s=0.90)
        checks = [line for line in captured.output if "Straight check" in line]
        self.assertIn("measured n/a", checks[0])

    def test_only_the_checkable_projections_count_towards_the_error(self):
        account = self.ledger.account(lap_delta_s=0.90)
        # Only the second: +0.80 - +0.60 measured against a +0.01 forecast.
        self.assertAlmostEqual(account.projection_error_s, -0.19, places=9)


class TestSequenceLogging(unittest.TestCase):
    @staticmethod
    def _ledger():
        return LapDeltaLedger(segment_count=100, cumulative_delta=lambda idx: None)

    def test_each_sequence_is_logged_as_the_strip_starts_showing_it(self):
        with self.assertLogs("ui.lap_delta_ledger", level="INFO") as captured:
            self._ledger().record(
                _sequence(10, 19, 0.10, [0.02, 0.03], straight_s=0.04, straight_to=29)
            )
        self.assertEqual(len(captured.records), 1)
        line = captured.output[0]
        self.assertIn("segments 10-19", line)
        self.assertIn("shown +0.050s", line)
        self.assertIn(f"{MARK_BRAKING} +0.020", line)
        self.assertIn(f"{MARK_ENTRY} +0.030", line)
        self.assertIn("straight 20-29 projected +0.040", line)
        self.assertIn("running delta +0.150s", line)

    def test_a_sequence_without_a_straight_says_nothing_about_one(self):
        with self.assertLogs("ui.lap_delta_ledger", level="INFO") as captured:
            self._ledger().record(_sequence(10, 19, 0.10, [0.05]))
        self.assertNotIn("straight", captured.output[0])


class TestEmptyLedger(unittest.TestCase):
    @staticmethod
    def _ledger():
        return LapDeltaLedger(segment_count=100, cumulative_delta=lambda idx: None)

    def test_a_lap_that_showed_nothing_has_no_split_to_report(self):
        self.assertIsNone(self._ledger().account(lap_delta_s=1.0))

    def test_a_lap_that_showed_nothing_logs_nothing(self):
        with self.assertNoLogs("ui.lap_delta_ledger", level="INFO"):
            self._ledger().account(lap_delta_s=1.0)

    def test_a_negative_segment_count_is_rejected(self):
        with self.assertRaises(ValueError):
            LapDeltaLedger(segment_count=-1, cumulative_delta=lambda idx: None)


if __name__ == "__main__":
    unittest.main()
