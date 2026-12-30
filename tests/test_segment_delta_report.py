# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for the corner-sequence delta report behind the overlay strip."""

import math
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from models.track.phase_runs import consecutive_runs
from models.track.segment_sample import (
    PHASE_ACCELERATION,
    PHASE_BRAKING,
    PHASE_END,
    PHASE_ENTRY,
    PHASE_EXIT,
    PHASE_MAX_ROT,
    PHASE_TRANSITION,
)
from models.track.segmented_lap import InputCurveModel
from ui.segment_delta_report import (
    JOIN_STRAIGHT_S,
    MARK_ACCELERATION,
    MARK_BRAKING,
    MARK_ENTRY,
    MARK_EXIT,
    MIN_STRAIGHT_M,
    braking_point,
    build_segment_delta_report,
    project_straight_delta,
    sequence_span,
)


def _report_for(segments, segment_count, cumulative, speed=lambda i: 150.0):
    """Resolve the span for a sector the way the overlay does, then report."""
    start = braking_point(segments)
    if start is None:
        return None
    return build_segment_delta_report(
        span=sequence_span(start, segment_count),
        cumulative_delta=cumulative,
        player_speed_kph=speed,
        curve_model=_curve_model(),
    )


class _Segment:
    """Only what the report reads off a SegmentSample."""

    def __init__(self, index, phase, speed):
        self.index = index
        self.phase = phase
        self.speed = speed
        self.prev_segment = None
        self.next_segment = None


def _ring(phases, speed=150.0):
    """Circular segment chain, as SegmentedLap builds."""
    segments = [_Segment(idx, phase, speed) for idx, phase in enumerate(phases)]
    for idx, seg in enumerate(segments):
        seg.next_segment = segments[(idx + 1) % len(segments)]
        seg.prev_segment = segments[(idx - 1) % len(segments)]
    return segments


def _curve_model(accel_at_100_kph=5.0, decay=-0.9):
    log_k = decay
    log_a0 = math.log(accel_at_100_kph) - log_k * math.log1p(100.0)
    empty = np.empty((0, 2))
    return InputCurveModel(
        max_curve_log_a0=log_a0,
        max_curve_log_k=log_k,
        brake_curve_a0=10.0,
        brake_curve_a2=0.0,
        coast_curve_coeffs=np.array([0.0, 0.0, 1.0]),
        coast_curve_poly=np.poly1d([0.0, 0.0, 1.0]),
        max_accel_points=empty,
        coast_points=empty,
        braking_power_points=empty,
        raw_accel_samples=empty,
        raw_brake_samples=empty,
    )


class TestConsecutiveRuns(unittest.TestCase):
    def test_groups_maximal_runs(self):
        self.assertEqual(
            consecutive_runs(["a", "a", "b", "a"]),
            [("a", 0, 1), ("b", 2, 2), ("a", 3, 3)],
        )

    def test_empty(self):
        self.assertEqual(consecutive_runs([]), [])

    def test_runs_tile_the_input_exactly(self):
        keys = ["a", "b", "b", "c", "c", "c", "a"]
        runs = consecutive_runs(keys)
        covered = [pos for _, first, last in runs for pos in range(first, last + 1)]
        self.assertEqual(covered, list(range(len(keys))))


class TestPhaseRuns(unittest.TestCase):
    """Grouping of a sequence into the four driver-facing marks."""

    def _report(self, phases, deltas, *, speed=150.0, straight_len=0):
        # Pad a straight of the requested length after the sequence so the
        # sector end always has somewhere to lead.
        ring_phases = list(phases) + [PHASE_ACCELERATION] * straight_len + [PHASE_BRAKING]
        segments = _ring(ring_phases, speed=speed)
        sector = segments[: len(phases)]
        cumulative = dict(deltas)
        return _report_for(sector, len(segments), lambda idx: cumulative.get(idx),
                           lambda idx: speed)

    def test_apex_joins_the_phases_it_separates(self):
        phases = [PHASE_BRAKING, PHASE_ENTRY, PHASE_MAX_ROT, PHASE_EXIT, PHASE_END]
        deltas = {5: 0.0, 0: 0.10, 1: 0.15, 2: 0.15, 3: 0.05, 4: 0.05}
        report = self._report(phases, deltas)
        self.assertEqual(
            [run.mark for run in report.runs],
            [MARK_BRAKING, MARK_ENTRY, MARK_EXIT],
        )

    def test_apex_time_is_charged_to_the_exit_it_leads_into(self):
        """The apex is paid for by the exit it sets up, not the entry behind."""
        phases = [PHASE_ENTRY, PHASE_MAX_ROT, PHASE_EXIT, PHASE_END]
        # Nothing is lost on entry or exit; the whole 0.20 goes at the apex.
        deltas = {4: 0.0, 0: 0.0, 1: 0.20, 2: 0.20, 3: 0.20}
        report = self._report(phases, deltas)
        entry, exit_run = report.runs
        self.assertEqual((entry.mark, exit_run.mark), (MARK_ENTRY, MARK_EXIT))
        self.assertAlmostEqual(entry.delta_s, 0.0, places=9)
        self.assertAlmostEqual(exit_run.delta_s, 0.20, places=9)

    def test_trailing_join_closes_the_run_behind_it(self):
        """The end boundary has nothing left to lead into."""
        phases = [PHASE_BRAKING, PHASE_EXIT, PHASE_END]
        deltas = {3: 0.0, 0: 0.0, 1: 0.05, 2: 0.12}
        report = self._report(phases, deltas)
        self.assertEqual([run.mark for run in report.runs], [MARK_BRAKING, MARK_EXIT])
        # The END segment's 0.07 lands on the exit, not off the books.
        self.assertAlmostEqual(report.runs[-1].delta_s, 0.12, places=9)

    def test_no_two_adjacent_runs_share_a_mark(self):
        """Multi-apex corners must not print the same icon twice in a row."""
        phases = [
            PHASE_BRAKING, PHASE_ENTRY, PHASE_MAX_ROT, PHASE_ENTRY,
            PHASE_MAX_ROT, PHASE_EXIT, PHASE_TRANSITION, PHASE_EXIT, PHASE_END,
        ]
        deltas = {9: 0.0}
        deltas.update({idx: 0.01 * idx for idx in range(9)})
        report = self._report(phases, deltas)
        marks = [run.mark for run in report.runs]
        self.assertEqual(marks, [MARK_BRAKING, MARK_ENTRY, MARK_EXIT])
        self.assertEqual(len(marks), len(set(marks)))

    def test_run_deltas_still_sum_to_the_measured_delta(self):
        """Whatever the joins do, the runs must reconcile with the lap timer."""
        phases = [
            PHASE_BRAKING, PHASE_ENTRY, PHASE_MAX_ROT, PHASE_EXIT,
            PHASE_TRANSITION, PHASE_ENTRY, PHASE_EXIT, PHASE_END,
        ]
        deltas = {8: 0.0}
        deltas.update({idx: 0.03 * (idx + 1) for idx in range(8)})
        report = self._report(phases, deltas)
        self.assertAlmostEqual(report.runs_delta_s, deltas[7] - 0.0, places=9)

    def test_run_deltas_sum_to_the_sequence_delta(self):
        phases = [PHASE_BRAKING, PHASE_ENTRY, PHASE_EXIT, PHASE_END]
        deltas = {4: 0.0, 0: 0.10, 1: 0.15, 2: -0.05, 3: -0.02}
        report = self._report(phases, deltas)
        # Last cumulative minus the baseline before the sequence.
        self.assertAlmostEqual(report.total_delta_s, -0.02 - 0.0, places=9)

    def test_each_run_delta_is_its_own_stretch_not_cumulative(self):
        phases = [PHASE_BRAKING, PHASE_ENTRY, PHASE_END]
        deltas = {3: 0.0, 0: 0.20, 1: 0.30, 2: 0.30}
        report = self._report(phases, deltas)
        braking, entry = report.runs
        self.assertAlmostEqual(braking.delta_s, 0.20, places=9)
        # Entry cost 0.10 more, not the 0.30 running total.
        self.assertAlmostEqual(entry.delta_s, 0.10, places=9)

    def test_complex_sequence_reports_each_braking_area(self):
        """An esse: two braking areas in one sequence, both reported."""
        phases = [
            PHASE_BRAKING, PHASE_ENTRY, PHASE_EXIT,
            PHASE_BRAKING, PHASE_ENTRY, PHASE_EXIT,
            PHASE_ACCELERATION, PHASE_END,
        ]
        deltas = {8: 0.0}
        deltas.update({idx: 0.01 * idx for idx in range(8)})
        report = self._report(phases, deltas)
        self.assertEqual(
            [run.mark for run in report.runs],
            [MARK_BRAKING, MARK_ENTRY, MARK_EXIT,
             MARK_BRAKING, MARK_ENTRY, MARK_EXIT, MARK_ACCELERATION],
        )

    def test_a_transition_separates_two_corners_into_their_own_groups(self):
        """A TRANSITION closes a corner, so what follows is a second one."""
        phases = [PHASE_BRAKING, PHASE_ENTRY, PHASE_TRANSITION, PHASE_ENTRY, PHASE_END]
        deltas = {5: 0.0}
        deltas.update({idx: 0.0 for idx in range(5)})
        report = self._report(phases, deltas)
        self.assertEqual(report.corner_count, 2)
        self.assertEqual(
            [[run.mark for run in group.runs] for group in report.groups],
            [[MARK_BRAKING, MARK_ENTRY], [MARK_ENTRY]],
        )

    def test_marks_never_repeat_inside_one_corner(self):
        """Adjacent same-type runs merge; only a bracket may separate them."""
        phases = [
            PHASE_BRAKING, PHASE_ENTRY, PHASE_MAX_ROT, PHASE_ENTRY,
            PHASE_MAX_ROT, PHASE_EXIT, PHASE_END,
        ]
        deltas = {7: 0.0}
        deltas.update({idx: 0.01 * idx for idx in range(7)})
        report = self._report(phases, deltas)
        for group in report.groups:
            marks = [run.mark for run in group.runs]
            self.assertEqual(len(marks), len(set(marks)))

    def test_returns_none_when_the_player_has_not_driven_the_sequence(self):
        phases = [PHASE_BRAKING, PHASE_ENTRY, PHASE_END]
        deltas = {3: 0.0, 0: 0.20}  # segments 1-2 never driven
        self.assertIsNone(self._report(phases, deltas))

    def test_returns_none_without_a_baseline_before_the_sequence(self):
        # A corner away from the line: its baseline is a real segment, and
        # without it there is nothing to measure the sequence against.
        segments = _ring(
            [PHASE_ACCELERATION] * 20 + [PHASE_BRAKING, PHASE_ENTRY, PHASE_END]
        )
        deltas = {20: 0.20, 21: 0.30, 22: 0.30}  # segment 19 never driven
        self.assertIsNone(
            _report_for(segments, len(segments), lambda idx: deltas.get(idx))
        )

    def test_a_sequence_opening_at_the_line_needs_no_prior_segment(self):
        phases = [PHASE_BRAKING, PHASE_ENTRY, PHASE_END]
        deltas = {0: 0.20, 1: 0.30, 2: 0.30}  # nothing before the line
        report = self._report(phases, deltas)
        self.assertIsNotNone(report)
        self.assertAlmostEqual(report.runs[0].delta_s, 0.20, places=9)


class TestSequenceCrossingTheStartLine(unittest.TestCase):
    """The lap's first corner: its sector opens on the previous lap."""

    def _wrapped(self, driven_before_line):
        # A lap whose last corner's exit boundary sits well before the line,
        # so the sector holding turn 1 spans the main straight and the line.
        phases = (
            [PHASE_BRAKING, PHASE_ENTRY, PHASE_EXIT, PHASE_END]  # turn 1, after the line
            + [PHASE_ACCELERATION] * 60
            + [PHASE_BRAKING, PHASE_ENTRY, PHASE_EXIT, PHASE_END]  # last corner
            + [PHASE_ACCELERATION] * 8  # main straight, before the line
        )
        segments = _ring(phases)
        sector = segments[-8:] + segments[:4]  # last corner's exit -> turn 1's exit
        # Only this lap's segments have accumulator data; everything before the
        # line was retired when the lap rolled over.
        deltas = {idx: 0.02 * idx for idx in range(4)}
        if driven_before_line:
            deltas.update({seg.index: 0.0 for seg in segments[-8:]})
        return _report_for(sector, len(segments), lambda idx: deltas.get(idx))

    def test_first_corner_reports_without_last_laps_accumulators(self):
        """The lap's first corner reports without the previous lap's accumulators."""
        report = self._wrapped(driven_before_line=False)
        self.assertIsNotNone(report)
        self.assertEqual(
            [run.mark for run in report.runs], [MARK_BRAKING, MARK_ENTRY, MARK_EXIT]
        )

    def test_reporting_resumes_at_the_line(self):
        report = self._wrapped(driven_before_line=False)
        self.assertEqual(report.sector_start_segment, 0)
        # Measured from zero at the line, not from last lap's running delta.
        self.assertAlmostEqual(report.runs[0].delta_s, 0.0, places=9)

    def test_pre_line_stretch_is_dropped_even_when_data_survives(self):
        """That acceleration run belongs to the lap that just ended."""
        report = self._wrapped(driven_before_line=True)
        self.assertEqual(report.sector_start_segment, 0)
        self.assertNotIn(MARK_ACCELERATION, [run.mark for run in report.runs])


class TestTotalDelta(unittest.TestCase):
    def _report(self, straight_segments):
        phases = (
            [PHASE_BRAKING, PHASE_ENTRY, PHASE_EXIT, PHASE_END]
            + [PHASE_ACCELERATION] * straight_segments
            + [PHASE_BRAKING]
        )
        segments = _ring(phases)
        # The reference accelerates away down the straight, so its top speed
        # there — the cap — is well clear of the corner exit speed.
        for offset, segment in enumerate(segments[4:], start=1):
            segment.speed = min(150.0 + 2.0 * offset, 250.0)
        deltas = {len(phases) - 1: 0.0, 0: 0.10, 1: 0.10, 2: 0.10, 3: 0.10}
        return _report_for(
            segments[:4], len(segments), lambda idx: deltas.get(idx),
            lambda idx: 160.0,  # quicker exit than the 150 reference
        )

    def test_total_includes_the_straight_projection(self):
        report = self._report(60)
        self.assertIsNotNone(report.straight)
        self.assertAlmostEqual(
            report.total_delta_s,
            report.runs_delta_s + report.straight.delta_s,
            places=9,
        )
        # A better exit pulls the total below the corner-only figure.
        self.assertLess(report.total_delta_s, report.runs_delta_s)

    def test_total_is_the_runs_alone_without_a_straight(self):
        report = self._report(2)
        self.assertIsNone(report.straight)
        self.assertAlmostEqual(report.total_delta_s, report.runs_delta_s, places=9)


class TestSequenceStartsAtTheBrakingPoint(unittest.TestCase):
    """A sector opens on the straight into the corner; the report does not."""

    def _report(self, lead_in):
        phases = (
            [PHASE_ACCELERATION] * lead_in
            + [PHASE_BRAKING, PHASE_ENTRY, PHASE_EXIT, PHASE_END]
            + [PHASE_ACCELERATION] * 60
            + [PHASE_BRAKING]
        )
        segments = _ring(phases)
        deltas = {idx: 0.02 * idx for idx in range(lead_in + 4)}
        return _report_for(segments[: lead_in + 4], len(segments),
                           lambda idx: deltas.get(idx))

    def test_the_straight_into_the_corner_is_not_reported(self):
        report = self._report(lead_in=30)
        self.assertEqual(
            [run.mark for run in report.runs],
            [MARK_BRAKING, MARK_ENTRY, MARK_EXIT],
        )

    def test_the_sequence_starts_at_the_braking_segment(self):
        report = self._report(lead_in=30)
        self.assertEqual(report.sector_start_segment, 30)
        self.assertEqual(report.runs[0].start_segment, 30)

    def test_time_lost_on_the_approach_is_not_billed_to_the_corner(self):
        """That straight was already priced by the previous corner's report."""
        report = self._report(lead_in=30)
        # The approach cost 0.58s by segment 29 and is left out entirely; the
        # corner is measured from there across segments 30-33.
        self.assertAlmostEqual(report.runs_delta_s, 0.08, places=9)

    def test_the_span_carries_the_running_delta_either_side(self):
        """What the lap accounting reconciles the strip against."""
        report = self._report(lead_in=30)
        self.assertEqual(report.last_segment, 33)
        self.assertAlmostEqual(report.start_delta_s, 0.58, places=9)
        self.assertAlmostEqual(report.end_delta_s, 0.66, places=9)
        self.assertAlmostEqual(
            report.end_delta_s - report.start_delta_s, report.runs_delta_s, places=9
        )


class TestJoiningNearbyCorners(unittest.TestCase):
    """Corners under JOIN_STRAIGHT_S apart are reported as one sequence."""

    CORNER = [PHASE_BRAKING, PHASE_ENTRY, PHASE_EXIT, PHASE_END]

    def _track(self, gap_segments, speed=150.0):
        """Two corners `gap_segments` apart, then a long straight home."""
        phases = (
            list(self.CORNER)
            + [PHASE_ACCELERATION] * gap_segments
            + list(self.CORNER)
            + [PHASE_ACCELERATION] * 200
        )
        segments = _ring(phases, speed=speed)
        return segments

    def _span(self, gap_segments, speed=150.0):
        segments = self._track(gap_segments, speed)
        span = sequence_span(segments[0], len(segments))
        return ([seg.index for seg in span.segments],
                [seg.index for seg in span.straight_ahead])

    def test_a_short_gap_joins_the_next_corner(self):
        # 4 segments at 150 kph is 0.96s — under the threshold.
        span, _ = self._span(4)
        self.assertEqual(span, list(range(0, 12)))

    def test_a_long_gap_leaves_the_corners_apart(self):
        # 60 segments at 150 kph is 14.4s — well over.
        span, straight = self._span(60)  # noqa: keeps the long-gap case honest
        self.assertEqual(span, [0, 1, 2, 3])
        self.assertEqual(straight, list(range(4, 64)))

    def test_the_threshold_is_measured_on_the_reference_not_in_metres(self):
        """The same gap joins at low speed and does not at high speed."""
        gap = 5  # 50 m
        slow, _ = self._span(gap, speed=100.0)  # 1.8s apart
        fast, _ = self._span(gap, speed=400.0)  # 0.45s apart
        self.assertEqual(slow, [0, 1, 2, 3])
        self.assertEqual(fast, list(range(0, 13)))

    def test_a_chicane_with_no_straight_between_still_joins(self):
        span, _ = self._span(0)
        self.assertEqual(span, list(range(0, 8)))

    def test_the_connecting_straight_is_reported_as_a_measured_run(self):
        segments = self._track(4)
        deltas = {idx: 0.01 * idx for idx in range(20)}
        report = _report_for(segments[:4], len(segments), lambda i: deltas.get(i))
        self.assertEqual(
            [run.mark for run in report.runs],
            [MARK_BRAKING, MARK_ENTRY, MARK_EXIT,
             MARK_ACCELERATION,
             MARK_BRAKING, MARK_ENTRY, MARK_EXIT],
        )

    def test_a_joined_sequence_still_reconciles_with_the_lap_timer(self):
        segments = self._track(4)
        deltas = {idx: 0.01 * idx for idx in range(20)}
        report = _report_for(segments[:4], len(segments), lambda i: deltas.get(i))
        # Baseline is the segment before the first braking point (the ring's
        # last segment, delta absent -> falls back to the line at index 0).
        self.assertAlmostEqual(report.runs_delta_s, deltas[11] - 0.0, places=9)

    def test_a_lone_corner_is_a_single_group(self):
        """Nothing to tell apart, so the strip draws no brackets."""
        segments = self._track(60)
        deltas = {idx: 0.01 * idx for idx in range(8)}
        report = _report_for(segments[:4], len(segments), lambda i: deltas.get(i))
        self.assertEqual(report.corner_count, 1)
        self.assertEqual(len(report.groups), 1)

    def test_joined_corners_are_grouped_one_per_corner(self):
        segments = self._track(4)
        deltas = {idx: 0.01 * idx for idx in range(20)}
        report = _report_for(segments[:4], len(segments), lambda i: deltas.get(i))
        self.assertEqual(report.corner_count, 2)
        self.assertEqual(
            [(group.is_corner, [run.mark for run in group.runs])
             for group in report.groups],
            [(True, [MARK_BRAKING, MARK_ENTRY, MARK_EXIT]),
             (False, [MARK_ACCELERATION]),
             (True, [MARK_BRAKING, MARK_ENTRY, MARK_EXIT])],
        )

    def test_a_corner_boundary_stays_with_its_own_corner(self):
        """Its end segment must not leak an acceleration mark into the group."""
        segments = self._track(4)
        deltas = {idx: 0.01 * idx for idx in range(20)}
        report = _report_for(segments[:4], len(segments), lambda i: deltas.get(i))
        first_corner = report.groups[0]
        self.assertNotIn(MARK_ACCELERATION, [run.mark for run in first_corner.runs])
        # The boundary's time is still counted, on the exit that closes it.
        self.assertEqual(first_corner.runs[-1].end_segment, 3)

    def test_grouping_does_not_change_what_the_sequence_cost(self):
        segments = self._track(4)
        deltas = {idx: 0.01 * idx for idx in range(20)}
        report = _report_for(segments[:4], len(segments), lambda i: deltas.get(i))
        self.assertAlmostEqual(
            report.runs_delta_s,
            sum(run.delta_s for group in report.groups for run in group.runs),
            places=9,
        )

    def test_a_chain_of_close_corners_joins_all_of_them(self):
        phases = (
            list(self.CORNER) + [PHASE_ACCELERATION] * 3
            + list(self.CORNER) + [PHASE_ACCELERATION] * 3
            + list(self.CORNER) + [PHASE_ACCELERATION] * 200
        )
        segments = _ring(phases)
        span = sequence_span(segments[0], len(segments))
        self.assertEqual([seg.index for seg in span.segments], list(range(0, 18)))

    def test_joining_never_swallows_the_whole_lap(self):
        """A layout with no long straight must still terminate."""
        segments = _ring(list(self.CORNER) * 6)
        span = sequence_span(segments[0], len(segments))
        self.assertLessEqual(len(span.segments), len(segments))
        self.assertEqual(span.segments[0].index, 0)


class TestStraightProjection(unittest.TestCase):
    def setUp(self):
        self.model = _curve_model()

    def test_equal_exit_speeds_cost_nothing(self):
        self.assertAlmostEqual(
            project_straight_delta(self.model, 100.0, 100.0, 500.0, 280.0), 0.0, places=9
        )

    def test_faster_exit_gains_time(self):
        self.assertLess(
            project_straight_delta(self.model, 108.0, 100.0, 500.0, 280.0), 0.0
        )

    def test_slower_exit_loses_time(self):
        self.assertGreater(
            project_straight_delta(self.model, 92.0, 100.0, 500.0, 280.0), 0.0
        )

    def test_gain_grows_with_straight_length(self):
        short = project_straight_delta(self.model, 108.0, 100.0, 200.0, 280.0)
        long = project_straight_delta(self.model, 108.0, 100.0, 800.0, 280.0)
        self.assertLess(long, short)

    def test_gain_is_monotone_in_exit_speed(self):
        deltas = [
            project_straight_delta(self.model, v, 100.0, 500.0, 280.0)
            for v in (95.0, 100.0, 105.0, 110.0)
        ]
        self.assertEqual(deltas, sorted(deltas, reverse=True))

    def test_gain_saturates_once_both_cars_reach_the_cap(self):
        """Past the cap the advantage stops paying, so the delta converges."""
        cap = 180.0
        long = project_straight_delta(self.model, 110.0, 100.0, 1500.0, cap)
        longer = project_straight_delta(self.model, 110.0, 100.0, 3000.0, cap)
        self.assertAlmostEqual(long, longer, places=6)

    def test_exit_above_the_cap_is_clamped_to_it(self):
        cap = 150.0
        self.assertAlmostEqual(
            project_straight_delta(self.model, 200.0, cap, 400.0, cap), 0.0, places=9
        )

    def test_magnitude_is_physically_plausible(self):
        """~5 kph better exit onto a 500 m straight is worth ~0.1-0.2 s."""
        gain = -project_straight_delta(self.model, 105.0, 100.0, 500.0, 280.0)
        self.assertGreater(gain, 0.05)
        self.assertLess(gain, 0.30)


class TestStraightDetection(unittest.TestCase):
    def _report_with_straight(self, straight_segments, player_speed=150.0):
        phases = (
            [PHASE_BRAKING, PHASE_ENTRY, PHASE_EXIT, PHASE_END]
            + [PHASE_ACCELERATION] * straight_segments
            + [PHASE_BRAKING]
        )
        segments = _ring(phases)
        sector = segments[:4]
        deltas = {len(phases) - 1: 0.0}
        deltas.update({idx: 0.0 for idx in range(4)})
        return _report_for(sector, len(segments), lambda idx: deltas.get(idx),
                           lambda idx: player_speed)

    def test_no_projection_when_the_next_corner_is_immediate(self):
        report = self._report_with_straight(2)  # 20 m
        self.assertIsNone(report.straight)

    def test_projects_over_a_real_straight(self):
        report = self._report_with_straight(60)  # 600 m
        self.assertIsNotNone(report.straight)
        self.assertAlmostEqual(report.straight.length_m, 600.0, places=6)

    def test_straight_length_threshold_is_respected(self):
        segments_needed = int(MIN_STRAIGHT_M // 10)
        self.assertIsNone(self._report_with_straight(segments_needed - 1).straight)
        self.assertIsNotNone(self._report_with_straight(segments_needed).straight)

    def test_no_projection_without_player_exit_speed(self):
        phases = [PHASE_BRAKING, PHASE_ENTRY, PHASE_EXIT, PHASE_END] + [
            PHASE_ACCELERATION
        ] * 60 + [PHASE_BRAKING]
        segments = _ring(phases)
        deltas = {len(phases) - 1: 0.0}
        deltas.update({idx: 0.0 for idx in range(4)})
        report = _report_for(segments[:4], len(segments), lambda idx: deltas.get(idx),
                             lambda idx: None)
        self.assertIsNotNone(report)
        self.assertIsNone(report.straight)


class TestOverlayLatch(unittest.TestCase):
    """The overlay latches a report only when a sequence is actually left."""

    WIDTH = 640
    HEIGHT = 280

    def setUp(self):
        self.sdl2_patcher = patch("ui.overlay_window.sdl2_video", MagicMock())
        self.sdl2_patcher.start()
        self.os_patcher = patch("ui.overlay_window.os")
        self.os_patcher.start().name = "posix"
        self.config_patcher = patch("ui.overlay_window.Config")
        config_cls = self.config_patcher.start()
        config_cls.return_value.get.return_value = f"{self.WIDTH}x{self.HEIGHT}+100+100"

        from ui.overlay_window import DeltaGraphWindow

        self.window = DeltaGraphWindow(use_mock_renderer=True)
        self.window.window.size = (self.WIDTH, self.HEIGHT)

        phases = (
            [PHASE_BRAKING, PHASE_ENTRY, PHASE_EXIT, PHASE_END]
            + [PHASE_ACCELERATION] * 60
            + [PHASE_BRAKING, PHASE_ENTRY, PHASE_EXIT, PHASE_END]
        )
        self.segments = _ring(phases)
        # Sectors partition the lap: the second runs from the first corner's
        # exit, down the straight, to its own corner's exit — so its braking
        # point sits 60 segments in, not at its start.
        self.first = SimpleNamespace(
            segments=self.segments[:4],
            corner_stack_start_idx=0,
            sector_end=self.segments[3],
        )
        self.second = SimpleNamespace(
            segments=self.segments[4:68],
            corner_stack_start_idx=60,
            sector_end=self.segments[67],
        )
        self.window._segment_count = len(self.segments)
        self.window._reference_curve_model = _curve_model()
        self.window._segment_accumulators = {
            seg.index: {
                "time_count": 1,
                "time_avg": 0.01 * seg.index,
                "speed_count": 1,
                "speed_avg": 150.0,
            }
            for seg in self.segments
        }

    def tearDown(self):
        patch.stopall()

    def _reference_lap(self, benchmark):
        return SimpleNamespace(
            segments=self.segments,
            get_sector_benchmark_at_distance=lambda dist: benchmark,
        )

    def test_no_report_while_still_inside_the_first_sequence(self):
        lap = self._reference_lap(self.first)
        self.window._update_segment_delta_report(lap, 10.0)
        self.window._update_segment_delta_report(lap, 20.0)
        self.assertIsNone(self.window._segment_delta_report)

    def test_report_latches_on_leaving_a_sequence(self):
        self.window._update_segment_delta_report(self._reference_lap(self.first), 10.0)
        self.window._update_segment_delta_report(self._reference_lap(self.second), 700.0)
        report = self.window._segment_delta_report
        self.assertIsNotNone(report)
        self.assertEqual(report.sector_start_segment, 0)
        self.assertEqual(
            [run.mark for run in report.runs], [MARK_BRAKING, MARK_ENTRY, MARK_EXIT]
        )
        self.assertIsNotNone(report.straight)

    def test_report_is_held_across_the_straight(self):
        self.window._update_segment_delta_report(self._reference_lap(self.first), 10.0)
        self.window._update_segment_delta_report(self._reference_lap(self.second), 700.0)
        latched = self.window._segment_delta_report
        for distance in (710.0, 720.0, 730.0):
            self.window._update_segment_delta_report(
                self._reference_lap(self.second), distance
            )
        self.assertIs(self.window._segment_delta_report, latched)

    def test_resetting_accumulators_retires_the_report(self):
        """A new lap must not keep showing time spent on the previous one."""
        self.window._update_segment_delta_report(self._reference_lap(self.first), 10.0)
        self.window._update_segment_delta_report(self._reference_lap(self.second), 700.0)
        self.assertIsNotNone(self.window._segment_delta_report)
        self.window._reset_segment_accumulators()
        self.assertIsNone(self.window._segment_delta_report)

    def test_report_survives_the_approach_and_the_entry(self):
        """Braking and turn-in are where a driver still has eyes for it."""
        self.window._update_segment_delta_report(self._reference_lap(self.first), 10.0)
        self.window._update_segment_delta_report(self._reference_lap(self.second), 700.0)
        self.assertIsNotNone(self.window._segment_delta_report)
        # On the straight, then braking (64), then turning in (65).
        for segment in (300, 64, 65):
            self.window._update_segment_delta_report(
                self._reference_lap(self.second), segment * 10.0
            )
            self.assertIsNotNone(self.window._segment_delta_report)

    def test_report_blanks_past_the_end_of_the_entry_phase(self):
        """It still has to go away, so its return reads as fresh data."""
        self.window._update_segment_delta_report(self._reference_lap(self.first), 10.0)
        self.window._update_segment_delta_report(self._reference_lap(self.second), 700.0)
        self.window._update_segment_delta_report(
            self._reference_lap(self.second), 66 * 10.0
        )
        self.assertIsNone(self.window._segment_delta_report)

    def test_drawing_a_latched_report_touches_the_surface(self):
        import pygame

        self.window._update_segment_delta_report(self._reference_lap(self.first), 10.0)
        self.window._update_segment_delta_report(self._reference_lap(self.second), 700.0)
        self.window._last_render_context = {"bands": self.window._graph_bands(120)}
        surface = pygame.Surface((self.WIDTH, 120), pygame.SRCALPHA)
        self.window._draw_segment_delta_overlay(surface)
        self.assertGreater(pygame.surfarray.array3d(surface).sum(), 0)

    def test_drawing_without_a_report_is_a_no_op(self):
        import pygame

        self.window._last_render_context = {"bands": self.window._graph_bands(120)}
        surface = pygame.Surface((self.WIDTH, 120), pygame.SRCALPHA)
        self.window._draw_segment_delta_overlay(surface)
        self.assertEqual(pygame.surfarray.array3d(surface).sum(), 0)


class TestOverlayWaitsForJoinedCorners(unittest.TestCase):
    """A joined sequence is shown only once its last corner is done."""

    WIDTH = 640
    HEIGHT = 280

    def setUp(self):
        self.sdl2_patcher = patch("ui.overlay_window.sdl2_video", MagicMock())
        self.sdl2_patcher.start()
        self.os_patcher = patch("ui.overlay_window.os")
        self.os_patcher.start().name = "posix"
        self.config_patcher = patch("ui.overlay_window.Config")
        config_cls = self.config_patcher.start()
        config_cls.return_value.get.return_value = f"{self.WIDTH}x{self.HEIGHT}+100+100"

        from ui.overlay_window import DeltaGraphWindow

        self.window = DeltaGraphWindow(use_mock_renderer=True)
        self.window.window.size = (self.WIDTH, self.HEIGHT)

        corner = [PHASE_BRAKING, PHASE_ENTRY, PHASE_EXIT, PHASE_END]
        # Two corners 4 segments apart (0.96s) — joined — then a long straight.
        phases = corner + [PHASE_ACCELERATION] * 4 + corner + [PHASE_ACCELERATION] * 200
        self.segments = _ring(phases)
        self.first = SimpleNamespace(
            segments=self.segments[:4],
            corner_stack_start_idx=0,
            sector_end=self.segments[3],
        )
        self.second = SimpleNamespace(
            segments=self.segments[4:12],
            corner_stack_start_idx=4,
            sector_end=self.segments[11],
        )
        self.third = SimpleNamespace(
            segments=self.segments[12:],
            corner_stack_start_idx=200,
            sector_end=self.segments[-1],
        )
        self.window._segment_count = len(self.segments)
        self.window._reference_curve_model = _curve_model()
        self.window._segment_accumulators = {
            seg.index: {
                "time_count": 1,
                "time_avg": 0.01 * seg.index,
                "speed_count": 1,
                "speed_avg": 150.0,
            }
            for seg in self.segments
        }

    def tearDown(self):
        patch.stopall()

    def _lap(self, benchmark):
        return SimpleNamespace(
            segments=self.segments,
            get_sector_benchmark_at_distance=lambda dist: benchmark,
        )

    def test_nothing_is_shown_after_only_the_first_of_two_joined_corners(self):
        self.window._update_segment_delta_report(self._lap(self.first), 10.0)
        self.window._update_segment_delta_report(self._lap(self.second), 50.0)
        self.assertIsNone(self.window._segment_delta_report)
        self.assertIsNotNone(self.window._pending_group_start)

    def test_the_pair_is_shown_once_the_second_corner_is_done(self):
        self.window._update_segment_delta_report(self._lap(self.first), 10.0)
        self.window._update_segment_delta_report(self._lap(self.second), 50.0)
        self.window._update_segment_delta_report(self._lap(self.third), 200.0)
        report = self.window._segment_delta_report
        self.assertIsNotNone(report)
        self.assertIsNone(self.window._pending_group_start)
        self.assertEqual(report.sector_start_segment, 0)
        self.assertEqual(report.corner_count, 2)
        self.assertEqual(
            [[run.mark for run in group.runs] for group in report.groups],
            [[MARK_BRAKING, MARK_ENTRY, MARK_EXIT],
             [MARK_ACCELERATION],
             [MARK_BRAKING, MARK_ENTRY, MARK_EXIT]],
        )

    def test_a_new_lap_drops_a_half_finished_group(self):
        self.window._update_segment_delta_report(self._lap(self.first), 10.0)
        self.window._update_segment_delta_report(self._lap(self.second), 50.0)
        self.assertIsNotNone(self.window._pending_group_start)
        self.window._reset_segment_accumulators()
        self.assertIsNone(self.window._pending_group_start)


if __name__ == "__main__":
    unittest.main()
