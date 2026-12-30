# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Rewrites stored frame values that were published wrong once, touching nothing else."""

import dataclasses
import pickle
import shutil
import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

import ormsgpack

sys.path.insert(0, str(Path(__file__).resolve().parent))

from models.telemetry import DriverTelemetry, LapFrames, PlayerTelemetry, TelemetryLap
from models.tracking import LapBucketKey, LapBucketSnapshot
from storage.database import DatabaseManager
from storage.stored_frame_repair import FRAME_REWRITES, rewrite_stored_frames
from synthetic_circuit import PATH_LENGTH_M, drive_lap

BEAMNG = "BeamNG.drive"
AC = "Assetto Corsa"
LMU = "Le Mans Ultimate"
# A Kunos page's third gear.
KUNOS_THIRD = 4
# A Kunos page's clutch with the pedal up.
KUNOS_RELEASED = 1.0
STINT_FRAME = {
    "position_x": 1.0, "position_z": 2.0, "velocity_z": 3.0, "heading_z": 0.5, "gear": KUNOS_THIRD,
    "clutch": KUNOS_RELEASED, "fuel_liters": 40.0,
}


def _lap():
    lap = drive_lap()
    lap.frames = LapFrames.of(
        PlayerTelemetry,
        (
            dataclasses.replace(frame, heading_x=0.6, heading_z=0.8, gear=KUNOS_THIRD, clutch=KUNOS_RELEASED)
            for frame in lap.frames
        ),
    )
    return lap


def _as_driver(frame):
    names = {field.name for field in dataclasses.fields(DriverTelemetry)}
    return DriverTelemetry(**{name: getattr(frame, name) for name in names})


def _values(lap):
    return [
        (frame.position_x, frame.position_z, frame.velocity_z, frame.heading_z, frame.gear, frame.clutch)
        for frame in lap.frames
    ]


class StoredFrameRepairTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.db_path = str(Path(self.dir) / "records.db")
        self.original = _values(_lap())
        self._start()
        with closing(sqlite3.connect(self.db_path)) as conn, conn:
            for simulator in (BEAMNG, AC, LMU):
                self._insert_bucket(conn, simulator)
                self._insert_stint(conn, simulator)
            for rewrite in FRAME_REWRITES:
                conn.execute("DELETE FROM settings WHERE key = ?", (rewrite.setting,))
        self._start()

    def tearDown(self):
        DatabaseManager._instance = None
        DatabaseManager._initialized = False
        shutil.rmtree(self.dir, ignore_errors=True)

    def _start(self):
        DatabaseManager._instance = None
        DatabaseManager._initialized = False
        DatabaseManager.get_instance(self.db_path)

    def _insert_bucket(self, conn, simulator):
        lap = _lap()
        key = LapBucketKey(simulator, "Stadium", PATH_LENGTH_M, "Car", 0, 1, "Medium")
        snapshot = LapBucketSnapshot(key=key, tyre_compound="Medium", top_laps=[lap])
        conn.execute(
            "INSERT INTO lap_buckets (simulator, track, layout_length, car, wetness, temperature, tyre_compound, "
            "is_player_lap, payload, player_payload, updated_at) VALUES (?, 'Stadium', ?, 'Car', 0, 1, 'Medium', 1, ?, ?, 0)",
            (simulator, PATH_LENGTH_M, pickle.dumps(snapshot), pickle.dumps(lap)),
        )

    def _insert_stint(self, conn, simulator):
        frame = ormsgpack.packb(STINT_FRAME)
        conn.execute(
            "INSERT INTO race_stints (simulator, track, wetness, temperature, car_name, tyre_compound, tyre_age_laps, "
            "lap_time, fuel_used_liters, is_valid, start_in_pit, end_in_pit, start_frame, end_frame, session_id, "
            "lap_number, updated_at) VALUES (?, 'Stadium', 0, 1, 'Car', 'Medium', 1, 80.0, 1.0, 1, 0, 0, ?, ?, ?, 1, 0)",
            (simulator, frame, frame, simulator),
        )

    def _stored(self, simulator):
        with closing(sqlite3.connect(self.db_path)) as conn:
            payload, player_payload = conn.execute(
                "SELECT payload, player_payload FROM lap_buckets WHERE simulator = ?", (simulator,)
            ).fetchone()
            start_frame, end_frame = conn.execute(
                "SELECT start_frame, end_frame FROM race_stints WHERE simulator = ?", (simulator,)
            ).fetchone()
        return (
            _values(pickle.loads(payload).top_laps[0]),
            _values(pickle.loads(player_payload)),
            ormsgpack.unpackb(start_frame),
            ormsgpack.unpackb(end_frame),
        )

    def _assert_stored(self, simulator, lap_values, stint_frame):
        top_lap, player_lap, start_frame, end_frame = self._stored(simulator)
        self.assertEqual(top_lap, lap_values)
        self.assertEqual(player_lap, lap_values)
        self.assertEqual((start_frame, end_frame), (stint_frame, stint_frame))

    def test_beamng_vectors_have_their_z_negated(self):
        self._assert_stored(
            BEAMNG,
            [(x, -z, -vz, -hz, gear, clutch) for x, z, vz, hz, gear, clutch in self.original],
            {**STINT_FRAME, "position_z": -2.0, "velocity_z": -3.0, "heading_z": -0.5},
        )

    def test_kunos_gears_are_renumbered_and_the_clutch_read_as_pedal_travel(self):
        self._assert_stored(
            AC,
            [(x, z, vz, hz, gear - 1, 0.0) for x, z, vz, hz, gear, _ in self.original],
            {**STINT_FRAME, "gear": KUNOS_THIRD - 1, "clutch": 0.0},
        )

    def test_other_sims_are_untouched(self):
        self._assert_stored(LMU, self.original, STINT_FRAME)

    def test_a_row_whose_frames_have_none_of_the_fields_is_left_alone(self):
        # Stored bests hold driver frames, which carry no gear.
        player_lap = drive_lap()
        driver_lap = TelemetryLap(
            session_id=player_lap.session_id, driver_id="d1", lap_number=3, lap_time_seconds=player_lap.lap_time_seconds,
            is_valid=True, is_full_coverage=True, car_name="Car", is_player=False,
            frames=LapFrames.of(DriverTelemetry, (_as_driver(frame) for frame in player_lap.frames)),
        )
        key = LapBucketKey(AC, "Driver only", PATH_LENGTH_M, "Car", 0, 1, "Medium")
        kunos = next(rewrite for rewrite in FRAME_REWRITES if rewrite.setting == "kunos_gears_renumbered_v1")
        with closing(sqlite3.connect(self.db_path)) as conn, conn:
            conn.execute(
                "INSERT INTO lap_buckets (simulator, track, layout_length, car, wetness, temperature, tyre_compound, "
                "is_player_lap, payload, player_payload, updated_at) "
                "VALUES (?, 'Driver only', ?, 'Car', 0, 1, 'Medium', 0, ?, NULL, 0)",
                (AC, PATH_LENGTH_M, pickle.dumps(LapBucketSnapshot(key=key, tyre_compound="Medium", top_laps=[driver_lap]))),
            )
            rows = rewrite_stored_frames(conn.cursor(), kunos)
        # The AC bucket holding player laps and the AC stint, not the driver-only bucket.
        self.assertEqual(rows, 2)

    def test_each_rewrite_runs_once(self):
        before = [self._stored(simulator) for simulator in (BEAMNG, AC)]
        self._start()
        self.assertEqual([self._stored(simulator) for simulator in (BEAMNG, AC)], before)


if __name__ == "__main__":
    unittest.main()
