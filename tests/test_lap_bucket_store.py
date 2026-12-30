# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""The store never replaces a faster stored lap, in any conditions.

The gate compares across all conditions, not only the player's compound and
temperature bucket at session start.
"""
import json
import unittest
from unittest.mock import MagicMock, patch
from uuid import uuid4

from game_monitor.tracking.lap_bucket_store import LapBucketStore
from models.telemetry import DriverTelemetry, LapFrames, TelemetryLap, WheelCompoundData
from models.tracking import LapBucketKey

MEDIUM = json.dumps({"fl": "Medium", "fr": "Medium", "rl": "Medium", "rr": "Medium"}, sort_keys=True)


def _key(temperature_bucket=2, car="BMW M4 LMGT3"):
    return LapBucketKey(
        simulator="Le Mans Ultimate", track="Michelin Raceway Road Atlanta", layout_length_m=4080.0,
        car=car, wetness_bucket=0, temperature_bucket=temperature_bucket, tyre_compound=MEDIUM,
    )


def _lap(lap_time_s, car="BMW M4 LMGT3"):
    frame = DriverTelemetry(
        driver_id="ai", is_player=False, car_name=car, class_uuid=uuid4(), class_label="GT3",
        position_x=0.0, position_y=0.0, position_z=0.0, speed_kph=150.0, lap_progress=0.0,
        lap_distance_meters=0.0, lap_number=3, is_valid_lap=True, is_in_pit=False,
        time_from_lap_start_ms=0.0, session_time_s=0.0, velocity_x=0.0, velocity_y=0.0, velocity_z=0.0,
        wheel_compounds=[WheelCompoundData(index=i, tyre_compound="Medium") for i in range(4)],
    )
    return TelemetryLap(
        session_id=uuid4(), driver_id="ai", lap_number=3, lap_time_seconds=lap_time_s,
        is_valid=True, is_full_coverage=True, car_name=car, is_player=False,
        frames=LapFrames.of(DriverTelemetry, [frame]),
    )


class LapStoreGateTests(unittest.TestCase):
    def setUp(self):
        self.db = MagicMock()
        self.db.get_lap_bucket_best_times.return_value = {"BMW M4 LMGT3": 80.0}
        with patch("game_monitor.tracking.lap_bucket_store.DatabaseManager.get_instance", return_value=self.db):
            self.store = LapBucketStore(top_n=1)

    def test_a_slower_lap_never_replaces_the_faster_stored_one(self):
        self.store.store_completed_lap(_key(temperature_bucket=3), _lap(84.0))
        self.db.store_lap_bucket.assert_not_called()

    def test_a_faster_lap_is_stored_and_becomes_the_bar(self):
        self.store.store_completed_lap(_key(), _lap(79.5))
        self.store.store_completed_lap(_key(), _lap(79.8))
        self.assertEqual(self.db.store_lap_bucket.call_count, 1)

    def test_stored_best_times_are_read_once_per_conditions(self):
        for lap_time in (84.0, 83.0, 82.0):
            self.store.store_completed_lap(_key(), _lap(lap_time))
        self.store.store_completed_lap(_key(temperature_bucket=3), _lap(84.0))
        self.assertEqual(self.db.get_lap_bucket_best_times.call_count, 2)

    def test_a_car_with_no_stored_lap_is_stored(self):
        self.store.store_completed_lap(_key(car="Ferrari 296 LMGT3"), _lap(90.0, car="Ferrari 296 LMGT3"))
        self.db.store_lap_bucket.assert_called_once()

    def test_a_bucket_nobody_reads_is_persisted_not_kept(self):
        self.store.store_completed_lap(_key(), _lap(79.5))
        self.assertEqual(self.store._buckets, {})

    def test_a_failed_persist_raises(self):
        self.db.store_lap_bucket.side_effect = RuntimeError("disk full")
        with self.assertRaises(RuntimeError):
            self.store.store_completed_lap(_key(), _lap(79.5))


if __name__ == "__main__":
    unittest.main()
