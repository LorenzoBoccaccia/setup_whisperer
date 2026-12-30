# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""LapTrace: a lap's frames read as one pass from the line to the line.

Each case is a shape found among the stored laps: frames the sims publish at
the line, and buffers that hold part of a lap or more than one.
"""

import unittest
from pathlib import Path

import numpy as np

from models.telemetry import LapTrace
from models.telemetry.lap_trace import MIN_ADVANCE_M, TIMER_RESTART_S, _unwrapped
from storage.lap_recordings import LapRecording

RECORDINGS = Path(__file__).resolve().parent.parent / "recordings"

TRACK_M = 1000.0
SPEED_MS = 50.0
LAP_S = TRACK_M / SPEED_MS


def _pass(start_m=0.5, end_m=TRACK_M - 0.5, step_m=1.0, time_offset_s=0.0):
    """(distance, lap timer ms) at constant speed from start_m to end_m."""
    samples = []
    distance = start_m
    while distance <= end_m:
        samples.append((distance, (distance / SPEED_MS + time_offset_s) * 1000.0))
        distance += step_m
    return samples


def _trace(samples):
    return LapTrace.from_samples([d for d, _ in samples], [t for _, t in samples], TRACK_M)


class TestWholeLaps(unittest.TestCase):
    def test_a_steady_lap_is_whole_and_reaches_the_line_at_its_time(self):
        trace = _trace(_pass())
        self.assertIsNone(trace.line_to_line_shortfall())
        self.assertAlmostEqual(trace.line_time_s, LAP_S, places=6)

    def test_a_first_frame_reset_to_zero_and_arriving_late_is_still_the_line(self):
        # LMU forces the first frame of a lap to distance zero, even when an AI
        # car's frame arrives a fifth of a second after the crossing.
        trace = _trace([(0.0, 180.0)] + _pass(start_m=12.0))
        self.assertIsNone(trace.line_to_line_shortfall())
        self.assertAlmostEqual(trace.line_time_s, LAP_S, places=6)

    def test_an_opening_frame_from_the_previous_lap_is_set_aside(self):
        # AC: the first frame still carries the previous lap's timer, its
        # distance already wrapped; the timer restarts on the next frame.
        trace = _trace([(1.6, 139_560.0)] + _pass(start_m=5.0))
        self.assertIsNone(trace.line_to_line_shortfall())
        self.assertAlmostEqual(trace.line_time_s, LAP_S, places=6)

    def test_opening_frames_still_reading_the_end_of_the_lap_are_before_the_line(self):
        # BeamNG: the distance has not wrapped yet on the first frames.
        trace = _trace([(TRACK_M - 0.3, 30.0), (TRACK_M - 0.3, 30.0)] + _pass(start_m=3.0))
        self.assertIsNone(trace.line_to_line_shortfall())
        self.assertAlmostEqual(trace.line_time_s, LAP_S, places=6)

    def test_closing_frames_whose_distance_already_wrapped_lie_past_the_line(self):
        closing = [(0.4, (TRACK_M + 0.4) / SPEED_MS * 1000.0), (1.4, (TRACK_M + 1.4) / SPEED_MS * 1000.0)]
        trace = _trace(_pass() + closing)
        self.assertIsNone(trace.line_to_line_shortfall())
        self.assertAlmostEqual(trace.line_time_s, LAP_S, places=6)

    def test_a_distance_that_stalls_short_of_the_line_does_not_stretch_the_lap(self):
        # LMU AI: the scoring distance creeps by millimetres for the last few
        # frames.
        stalled = [(TRACK_M - 1.2 + k * 0.001, (LAP_S - 1.2 / SPEED_MS + 0.04 * k) * 1000.0) for k in range(4)]
        trace = _trace(_pass(end_m=TRACK_M - 1.2) + stalled)
        self.assertAlmostEqual(trace.line_time_s, LAP_S, delta=0.01)

    def test_a_few_segments_missing_at_either_end_are_tolerated(self):
        trace = _trace([(0.0, 10.0)] + _pass(start_m=36.0, end_m=TRACK_M - 30.0))
        self.assertIsNone(trace.line_to_line_shortfall())


class TestNotWholeLaps(unittest.TestCase):
    def test_two_laps_in_one_buffer(self):
        # LMU, lap number stuck at 0: the end of one lap, the timer restarting
        # at the line, then the next lap.
        end_of_one = _pass(start_m=600.0, end_m=TRACK_M - 0.5, time_offset_s=40.0)
        trace = _trace(end_of_one + _pass())
        self.assertIn("restarted", trace.line_to_line_shortfall())

    def test_a_lap_joined_midway(self):
        trace = _trace(_pass(start_m=600.0))
        self.assertIn("opened", trace.line_to_line_shortfall())

    def test_a_lap_the_timer_never_started(self):
        # An untimed lap: frames from the line, but the timer counts from
        # somewhere else entirely.
        trace = _trace(_pass(time_offset_s=42.0))
        self.assertIn("opened 42.0 s", trace.line_to_line_shortfall())

    def test_a_lap_that_ends_before_the_line(self):
        # A return to the garage ends the lap wherever the car is.
        trace = _trace(_pass(end_m=TRACK_M - 100.0))
        self.assertIn("short of the line", trace.line_to_line_shortfall())

    def test_a_hole_inside_the_lap_is_measured(self):
        trace = _trace(_pass(end_m=400.0) + _pass(start_m=460.5))
        self.assertIsNone(trace.line_to_line_shortfall())
        self.assertAlmostEqual(trace.largest_gap_m, 61.0, places=6)


def _greedy_trace(distances_m, times_ms, track_length_m):
    """The kept samples: each advances MIN_ADVANCE_M past the last kept one, with a time no earlier."""
    times_s = np.asarray(times_ms, dtype=float) / 1000.0
    restarts = np.nonzero(np.diff(times_s) < -TIMER_RESTART_S)[0]
    first = int(restarts[-1]) + 1 if restarts.size else 0
    kept_m, kept_s = [0.0], [0.0]
    for distance, time_s in zip(_unwrapped(np.asarray(distances_m, dtype=float)[first:], track_length_m), times_s[first:]):
        if distance >= kept_m[-1] + MIN_ADVANCE_M and time_s >= kept_s[-1]:
            kept_m.append(float(distance))
            kept_s.append(float(time_s))
    return kept_m, kept_s


class TestKeptSamples(unittest.TestCase):
    def assertKeptAsGreedy(self, distances_m, times_ms, track_length_m=TRACK_M):
        trace = LapTrace.from_samples(distances_m, times_ms, track_length_m)
        kept_m, kept_s = _greedy_trace(distances_m, times_ms, track_length_m)
        np.testing.assert_array_equal(trace.distances_m, kept_m)
        np.testing.assert_array_equal(trace.times_s, kept_s)
        return trace

    def test_a_lap_empty_of_frames_is_refused(self):
        with self.assertRaises(ValueError):
            LapTrace.from_samples([], [], TRACK_M)

    def test_a_track_without_length_is_refused(self):
        with self.assertRaises(ValueError):
            LapTrace.from_samples([1.0], [20.0], 0.0)

    def test_every_advancing_frame_is_kept_behind_the_line(self):
        samples = _pass()
        trace = self.assertKeptAsGreedy([d for d, _ in samples], [t for _, t in samples])
        self.assertEqual(trace.distances_m.size, len(samples) + 1)
        self.assertEqual((trace.distances_m[0], trace.times_s[0]), (0.0, 0.0))

    def test_a_stalled_car_keeps_its_first_frame_of_the_stall(self):
        distances = [1.0, 2.0, 3.0, 3.0, 3.0, 3.0, 4.0, 5.0]
        trace = self.assertKeptAsGreedy(distances, [t * 20.0 for t in range(1, 9)])
        np.testing.assert_array_equal(trace.distances_m, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0])

    def test_a_creeping_car_keeps_a_frame_each_time_the_creep_adds_up(self):
        distances = [1.0 + 0.02 * k for k in range(11)]
        trace = self.assertKeptAsGreedy(distances, [20.0 * (k + 1) for k in range(11)])
        self.assertEqual(trace.distances_m.size, 5)

    def test_a_backward_glitch_is_dropped_and_the_pass_resumes(self):
        distances = [1.0, 2.0, 3.0, 2.5, 1.0, 4.0, 5.0]
        trace = self.assertKeptAsGreedy(distances, [t * 20.0 for t in range(1, 8)])
        np.testing.assert_array_equal(trace.distances_m, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0])

    def test_a_timer_going_back_a_little_drops_that_frame_only(self):
        distances = [1.0, 2.0, 3.0, 4.0, 5.0]
        trace = self.assertKeptAsGreedy(distances, [20.0, 40.0, 60.0, 40.0, 80.0])
        np.testing.assert_array_equal(trace.distances_m, [0.0, 1.0, 2.0, 3.0, 5.0])

    def test_a_timer_restart_leaves_only_the_frames_after_it(self):
        distances = [900.0, 910.0, 920.0, 1.0, 2.0, 3.0]
        trace = self.assertKeptAsGreedy(distances, [40_000.0, 40_100.0, 40_200.0, 20.0, 40.0, 60.0])
        np.testing.assert_array_equal(trace.distances_m, [0.0, 1.0, 2.0, 3.0])
        self.assertAlmostEqual(trace.recorded_before_restart_m, 20.0)
        self.assertAlmostEqual(trace.opening_time_s, 0.02)

    def test_a_first_frame_reading_just_before_the_line_is_unwrapped_behind_it(self):
        distances = [TRACK_M - 0.4, 0.3, 1.3, 2.3]
        trace = self.assertKeptAsGreedy(distances, [10.0, 30.0, 50.0, 70.0])
        np.testing.assert_allclose(trace.distances_m, [0.0, 0.3, 1.3, 2.3])

    def test_a_car_stopped_for_the_whole_lap_keeps_only_its_first_frame(self):
        trace = self.assertKeptAsGreedy([5.0] * 100, [20.0 * k for k in range(1, 101)])
        self.assertEqual(trace.distances_m.size, 2)

    def test_laps_of_thousands_of_frames_with_stalls_creeps_and_glitches(self):
        generator = np.random.default_rng(7)
        step_sizes = [0.0, 0.01, 0.04, 0.06, 0.5, 1.0, -0.3, 2.0]
        step_odds = [0.1, 0.1, 0.1, 0.1, 0.2, 0.2, 0.05, 0.15]
        for frames in (5_000, 9_000, 15_000):
            distances = np.cumsum(generator.choice(step_sizes, size=frames, p=step_odds)) % TRACK_M
            times_ms = np.cumsum(generator.choice([20.0, 16.0, 0.0, -5.0], size=frames, p=[0.7, 0.2, 0.05, 0.05])) + 20.0
            self.assertKeptAsGreedy(distances, times_ms)


@unittest.skipUnless(RECORDINGS.is_dir(), "no recordings directory to read laps from")
class TestRecordedLaps(unittest.TestCase):
    def test_every_recorded_lap_is_kept_as_the_greedy_rule_keeps_it(self):
        # Recordings in the pre-Parquet format are read too.
        for path in sorted([*RECORDINGS.rglob("*.npz"), *RECORDINGS.rglob("*.parquet")]):
            recording = LapRecording.read(path)
            distances = recording.columns["lap_distance_meters"]
            times_ms = recording.columns["time_from_lap_start_ms"]
            track_length_m = recording.metadata["session"]["track_length_m"]
            with self.subTest(lap=path.name):
                trace = LapTrace.from_samples(distances, times_ms, track_length_m)
                kept_m, kept_s = _greedy_trace(distances, times_ms, track_length_m)
                np.testing.assert_array_equal(trace.distances_m, kept_m)
                np.testing.assert_array_equal(trace.times_s, kept_s)


if __name__ == "__main__":
    unittest.main()
