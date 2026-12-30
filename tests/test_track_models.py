# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

import unittest
import math
import sys
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4
from models.track.segmented_lap import SegmentedLap
from models.track.segment_sample import SegmentSample, PHASE_ACCELERATION, PHASE_BRAKING
from models.track.point import Point
from models.telemetry import DriverTelemetry, LapFrames, TelemetryLap, WheelCompoundData

sys.path.insert(0, str(Path(__file__).resolve().parent))
from synthetic_circuit import PATH_LENGTH_M, drive_lap

class TestSegmentSample(unittest.TestCase):
    def test_linkage(self):
        s1 = SegmentSample(1)
        s2 = SegmentSample(2)
        s1.next_segment = s2
        s2.prev_segment = s1
        self.assertEqual(s1.next_segment, s2)
        self.assertEqual(s2.prev_segment, s1)

    def test_add_sample(self):
        s = SegmentSample(1)
        s.add_sample(10.0, 0.0, 20.0, 100.0, 1000.0)

        self.assertEqual(s.samples, 1)
        self.assertEqual(s.position.x, 10.0)
        self.assertEqual(s.speed, 100.0)

        s.add_sample(20.0, 0.0, 20.0, 200.0, 2000.0)
        self.assertEqual(s.samples, 2)
        self.assertAlmostEqual(s.position.x, 16.0)

class TestSegmentedLap(unittest.TestCase):
    def setUp(self):
        self.track_length = 100.0
        self.lap = SegmentedLap(self.track_length)

    def test_initialization(self):
        self.assertEqual(len(self.lap.segments), 11)
        self.assertEqual(self.lap.segments[0].index, 0)
        self.assertEqual(self.lap.segments[-1].index, 10)
        self.assertEqual(self.lap.segments[0].prev_segment, self.lap.segments[-1])
        self.assertEqual(self.lap.segments[-1].next_segment, self.lap.segments[0])

    def test_put_data(self):
        class_uuid = uuid4()
        wheel_compounds = [WheelCompoundData(index=i, tyre_compound="Medium") for i in range(4)]
        frames = [
            DriverTelemetry(
                driver_id="ai", is_player=False, car_name="Car", class_uuid=class_uuid, class_label="GT3",
                position_x=float(i), position_y=0.0, position_z=0.0,
                speed_kph=100.0 + (i * 10.0),
                lap_progress=i / 10.0, lap_distance_meters=i * 10.0, lap_number=1,
                is_valid_lap=True, is_in_pit=False, time_from_lap_start_ms=i * 1000.0,
                session_time_s=float(i), velocity_x=0.0, velocity_y=0.0, velocity_z=0.0,
                wheel_compounds=wheel_compounds,
            )
            for i in range(11)
        ]
        telemetry_lap = TelemetryLap(
            session_id=uuid4(), driver_id="ai", lap_number=1, lap_time_seconds=10.0,
            is_valid=True, is_full_coverage=True, car_name="Car", is_player=False,
            frames=LapFrames.of(DriverTelemetry, frames),
        )

        with patch.object(self.lap, 'calculate_inputs') as mock_calc:
            segments = self.lap.put_data(telemetry_lap)

        self.assertTrue(self.lap.populated)
        self.assertEqual(len(segments), 11)
        self.assertEqual(segments[0].samples, 1)
        self.assertEqual(segments[10].samples, 1)

        accel_segments = [s for s in segments if s.phase == PHASE_ACCELERATION]
        self.assertTrue(len(accel_segments) > 0)

    def test_fix_gaps(self):
        s0 = self.lap.segments[0]
        s0.position = Point()
        s0.position.x = 0; s0.position.z = 0; s0.position.y = 0
        s0.speed = 100
        s0.samples = 1
        s0.elapsed_time = 0

        s1 = self.lap.segments[1]
        s1.position = Point()
        s1.position.x = 10; s1.position.z = 0; s1.position.y = 0
        s1.speed = 100
        s1.samples = 1
        s1.elapsed_time = 1

        # s2 left empty (samples=0)

        s3 = self.lap.segments[3]
        s3.position = Point()
        s3.position.x = 30; s3.position.z = 0; s3.position.y = 0
        s3.speed = 100
        s3.samples = 1
        s3.elapsed_time = 3

        self.lap.fix_gaps()

        s2 = self.lap.segments[2]
        self.assertTrue(s2.is_interpolated)
        self.assertEqual(s2.samples, 1)
        self.assertAlmostEqual(s2.position.x, 20.0) # Interpolated between 10 and 30 m/s
        self.assertAlmostEqual(s2.speed, 100.0)

if __name__ == '__main__':
    unittest.main()


class TestSegmentGeometryConvention(unittest.TestCase):
    """Positive angle turns left, and the normal points to the driver's left.

    Connectors publish a right-handed frame with y up; heading +x, the driver's left is -z."""

    @staticmethod
    def _bend(next_z: float) -> SegmentSample:
        segments = [SegmentSample(index) for index in range(3)]
        for segment, (x, z) in zip(segments, [(0.0, 0.0), (10.0, 0.0), (20.0, next_z)]):
            segment.position = Point()
            segment.position.x = x
            segment.position.y = 0.0
            segment.position.z = z
            segment.samples = 1
        segments[1].prev_segment = segments[0]
        segments[1].next_segment = segments[2]
        segments[1]._calculate_angle()
        return segments[1]

    def test_a_left_turn_is_positive_and_the_normal_points_left(self):
        bend = self._bend(-2.0)
        self.assertGreater(bend.angle, 0.0)
        self.assertAlmostEqual(bend.normal_dx, 0.0)
        self.assertAlmostEqual(bend.normal_dz, -1.0)

    def test_a_right_turn_is_negative(self):
        self.assertLess(self._bend(2.0).angle, 0.0)

    def test_a_clockwise_circuit_turns_right_by_one_full_turn(self):
        # The synthetic circuit swings from +x towards +z: clockwise from above.
        lap = SegmentedLap(PATH_LENGTH_M, tyre_compound="Medium")
        lap.put_data(drive_lap())
        self.assertAlmostEqual(math.degrees(sum(seg.angle for seg in lap.segments)), -360.0, delta=1.0)
