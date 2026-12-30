# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""LapClock: when one lap reached each point of the track."""

import unittest

from models.track import LapClock

TRACK_M = 1000.0
SPEED_MS = 50.0


def _clock(samples, lap_time_s):
    """Clock over (lap distance m, lap time s) samples, in recording order."""
    distances_m = [distance for distance, _ in samples]
    times_ms = [time_s * 1000.0 for _, time_s in samples]
    return LapClock.from_samples(distances_m, times_ms, lap_time_s, TRACK_M)


def _steady_lap(start_m=0.5, end_m=TRACK_M - 0.5):
    """A lap at constant speed, one sample per metre."""
    distance = start_m
    samples = []
    while distance <= end_m:
        samples.append((distance, distance / SPEED_MS))
        distance += 1.0
    return samples


class TestLapClock(unittest.TestCase):
    def test_a_steady_lap_is_timed_in_proportion_to_distance(self):
        clock = _clock(_steady_lap(), 20.0)
        self.assertAlmostEqual(clock.time_at(0.0), 0.0)
        self.assertAlmostEqual(clock.time_at(500.0), 10.0, places=6)
        self.assertAlmostEqual(clock.time_at(TRACK_M), 20.0, places=6)

    def test_a_span_across_the_line_joins_the_end_of_the_lap_to_its_start(self):
        clock = _clock(_steady_lap(), 20.0)
        self.assertAlmostEqual(clock.elapsed(900.0, 1100.0), 4.0, places=6)
        self.assertAlmostEqual(clock.elapsed(900.0, 1100.0), clock.elapsed(900.0, TRACK_M) + clock.elapsed(0.0, 100.0))

    def test_spans_that_tile_the_lap_add_up_to_the_lap_time(self):
        clock = _clock(_steady_lap(), 20.0)
        cuts = [130.0, 420.0, 777.0, 1130.0]
        total = sum(clock.elapsed(a, b) for a, b in zip(cuts, cuts[1:]))
        self.assertAlmostEqual(total, 20.0, places=9)

    def test_the_clock_is_pinned_to_the_recorded_lap_time(self):
        clock = _clock(_steady_lap(), 19.8)
        self.assertAlmostEqual(clock.frame_span_s, 20.0, places=6)
        self.assertAlmostEqual(clock.time_at(TRACK_M), 19.8, places=9)
        self.assertAlmostEqual(clock.time_at(500.0), 9.9, places=6)

    def test_an_opening_frame_still_reading_the_previous_lap_is_before_the_line(self):
        samples = [(TRACK_M - 0.4, 0.005)] + _steady_lap()
        clock = _clock(samples, 20.0)
        self.assertAlmostEqual(clock.time_at(100.0), 2.0, places=6)

    def test_closing_frames_whose_distance_already_wrapped_lie_past_the_line(self):
        samples = _steady_lap() + [(0.2, (TRACK_M + 0.2) / SPEED_MS), (1.2, (TRACK_M + 1.2) / SPEED_MS)]
        clock = _clock(samples, 20.0)
        self.assertAlmostEqual(clock.frame_span_s, 20.0, places=6)

    def test_a_distance_reset_at_the_first_frame_does_not_hold_the_clock_back(self):
        # LMU forces the first frame of a lap to distance zero even when it
        # arrives late; the line is at time zero regardless.
        samples = [(0.0, 0.18)] + _steady_lap(start_m=10.0)
        clock = _clock(samples, 20.0)
        self.assertAlmostEqual(clock.time_at(500.0), 10.0, places=6)

    def test_a_frame_reading_backwards_is_dropped(self):
        samples = _steady_lap()
        samples.insert(-5, (TRACK_M - 12.0, 19.8))
        clock = _clock(samples, 20.0)
        self.assertAlmostEqual(clock.time_at(TRACK_M - 3.0), (TRACK_M - 3.0) / SPEED_MS, places=6)

    def test_frames_ending_short_of_the_line_finish_at_their_last_pace(self):
        clock = _clock(_steady_lap(end_m=TRACK_M - 3.0), 20.0)
        self.assertAlmostEqual(clock.frame_span_s, 20.0, places=6)

    def test_a_span_is_one_pass_of_the_lap_at_most(self):
        clock = _clock(_steady_lap(), 20.0)
        self.assertAlmostEqual(clock.elapsed(300.0, 300.0 + TRACK_M), 20.0, places=9)
        with self.assertRaises(ValueError):
            clock.elapsed(300.0, 300.0 + TRACK_M + 1.0)
        with self.assertRaises(ValueError):
            clock.elapsed(300.0, 299.0)

    def test_every_elapsed_time_lies_within_the_lap(self):
        clock = _clock(_steady_lap(), 20.0)
        for start in range(0, int(TRACK_M), 37):
            for length in range(0, int(TRACK_M) + 1, 53):
                elapsed = clock.elapsed(float(start), float(start + length))
                self.assertGreaterEqual(elapsed, 0.0)
                self.assertLessEqual(elapsed, 20.0 + 1e-9)


if __name__ == "__main__":
    unittest.main()
