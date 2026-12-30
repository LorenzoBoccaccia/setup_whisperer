# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""A completed lap is valid only when its frames hold one lap from the line to the line.

A few segments without a frame at either end - position rounding, a lap change
stamped a frame early or late - are part of a whole lap; a lap joined midway,
two laps under one lap number, or a lap that stops short of the line are not.
"""

import unittest
from uuid import uuid4

from game_monitor.tracking.lap_validator import assess_completed_lap
from models.telemetry import DriverTelemetry, LapFrames, TelemetryLap, WheelCompoundData

TRACK_M = 4000.0
SPEED_MS = 50.0


def _lap(samples):
    """A lap whose frames sit at the given (distance, lap timer seconds) samples."""
    lap = TelemetryLap(
        session_id=uuid4(), driver_id="d", lap_number=3, lap_time_seconds=0.0, is_valid=False,
        is_full_coverage=False, car_name="Car", is_player=False, frames=LapFrames(DriverTelemetry),
    )
    for distance, time_s in samples:
        frame = DriverTelemetry(
            driver_id="d", is_player=False, car_name="Car", class_uuid=uuid4(), class_label="GT3",
            position_x=0.0, position_y=0.0, position_z=0.0, speed_kph=SPEED_MS * 3.6, lap_progress=0.0,
            lap_distance_meters=distance, lap_number=3, is_valid_lap=True, is_in_pit=False,
            time_from_lap_start_ms=time_s * 1000.0, session_time_s=time_s, velocity_x=0.0, velocity_y=0.0,
            velocity_z=0.0, wheel_compounds=[WheelCompoundData(index=i, tyre_compound="M") for i in range(4)],
        )
        lap.add_frame(frame, segment_length_m=10.0, track_length_m=TRACK_M)
    return lap


def _pass(start_m=0.5, end_m=TRACK_M - 0.5, time_offset_s=0.0):
    samples = []
    distance = start_m
    while distance <= end_m:
        samples.append((distance, distance / SPEED_MS + time_offset_s))
        distance += 1.0
    return samples


def _assessed(samples, hint=TRACK_M / SPEED_MS):
    lap = _lap(samples)
    timed = assess_completed_lap(lap, hint, TRACK_M)
    return lap, timed


class TestWholeLapAcceptance(unittest.TestCase):
    def test_a_whole_lap_is_valid(self):
        lap, _ = _assessed(_pass())
        self.assertTrue(lap.is_full_coverage)
        self.assertIsNone(lap.validation_cause)

    def test_the_last_segments_missing_through_rounding_is_still_a_whole_lap(self):
        lap, _ = _assessed(_pass(end_m=TRACK_M - 30.0))
        self.assertIsNone(lap.validation_cause)

    def test_two_laps_under_one_lap_number_are_a_partial_lap(self):
        end_of_previous = _pass(start_m=2500.0, time_offset_s=30.0)
        lap, _ = _assessed(end_of_previous + _pass())
        self.assertFalse(lap.is_full_coverage)
        self.assertEqual(lap.validation_cause, "partial_lap")

    def test_a_lap_that_stops_short_of_the_line_is_a_partial_lap(self):
        lap, _ = _assessed(_pass(end_m=TRACK_M - 300.0))
        self.assertEqual(lap.validation_cause, "partial_lap")

    def test_a_hole_inside_the_lap_is_a_frame_gap(self):
        lap, _ = _assessed(_pass(end_m=2000.0) + _pass(start_m=2060.5))
        self.assertTrue(lap.is_full_coverage)
        self.assertEqual(lap.validation_cause, "frame_gap")

    def test_without_a_hint_a_lap_joined_midway_is_not_timed(self):
        _, timed = _assessed(_pass(start_m=1500.0), hint=None)
        self.assertFalse(timed)

    def test_without_a_hint_a_whole_lap_is_timed_by_its_frames(self):
        lap, timed = _assessed(_pass(), hint=None)
        self.assertTrue(timed)
        self.assertAlmostEqual(lap.lap_time_seconds, TRACK_M / SPEED_MS, places=6)


if __name__ == "__main__":
    unittest.main()
