# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Stored laps are repaired once: whole laps only, and LMU laps timed by themselves.

Each table gets the stored shapes: LMU laps carrying the previous lap's time,
buffers holding the end of one lap and the whole of the next, and laps timed by
their own starts, which must come through untouched.
"""

import os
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

from models.telemetry import LapFrames, PlayerTelemetry, PlayerTelemetryLap
from models.tracking import LapBucketKey, LapBucketSnapshot
from storage.database import LAP_REPAIR_BACKUP_SUFFIX, DatabaseManager
from storage.lap_time_repair import LMU_OWN_LAP_TIME_SINCE, LMU_SIMULATOR
from synthetic_circuit import PATH_LENGTH_M, drive_lap

BEFORE_FIX = LMU_OWN_LAP_TIME_SINCE - 86_400.0
AFTER_FIX = LMU_OWN_LAP_TIME_SINCE + 86_400.0
TRUE_LAP_S = drive_lap().lap_time_seconds
REPAIR_SETTING = "stored_laps_whole_and_lmu_retimed_v1"


def _two_laps_in_one_buffer() -> PlayerTelemetryLap:
    """The end of one lap, the lap timer restarting at the line, then the next lap."""
    frames = list(drive_lap().frames)
    end_of_previous = [frame for frame in frames if frame.lap_distance_meters > 700.0]
    lap = drive_lap()
    lap.frames = LapFrames.of(PlayerTelemetry, end_of_previous + frames)
    lap.lap_time_seconds = (frames[-1].time_from_lap_start_ms - end_of_previous[0].time_from_lap_start_ms) / 1000.0
    return lap


def _frame_blob(session_time_s: float, lap_timer_s: float, distance_m: float) -> bytes:
    return ormsgpack.packb(
        {"session_time_s": session_time_s, "time_from_lap_start_ms": lap_timer_s * 1000.0, "lap_distance_meters": distance_m}
    )


class LapTimeRepairTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.db_path = str(Path(self.dir) / "records.db")
        self._start()
        with closing(sqlite3.connect(self.db_path)) as conn, conn:
            self._insert_buckets(conn)
            self._insert_stints_and_samples(conn)
            conn.execute("DELETE FROM settings WHERE key = ?", (REPAIR_SETTING,))
        self._start()

    def tearDown(self):
        DatabaseManager._instance = None
        DatabaseManager._initialized = False
        shutil.rmtree(self.dir, ignore_errors=True)

    def _start(self):
        DatabaseManager._instance = None
        DatabaseManager._initialized = False
        DatabaseManager.get_instance(self.db_path)

    # -- fixtures -----------------------------------------------------------

    def _insert_bucket(self, conn, simulator, car, lap, updated_at, player=True):
        key = LapBucketKey(simulator, "Stadium", PATH_LENGTH_M, car, 0, 1, "Medium")
        snapshot = LapBucketSnapshot(key=key, tyre_compound="Medium", top_laps=[lap])
        conn.execute(
            "INSERT INTO lap_buckets (simulator, track, layout_length, car, wetness, temperature, tyre_compound, "
            "is_player_lap, payload, player_payload, updated_at) VALUES (?, 'Stadium', ?, ?, 0, 1, 'Medium', ?, ?, ?, ?)",
            (simulator, PATH_LENGTH_M, car, int(player), pickle.dumps(snapshot), pickle.dumps(lap) if player else None, updated_at),
        )

    def _insert_buckets(self, conn):
        self._insert_bucket(conn, LMU_SIMULATOR, "stale", drive_lap(lap_time_scale=0.99), BEFORE_FIX)
        self._insert_bucket(conn, LMU_SIMULATOR, "after the fix", drive_lap(lap_time_scale=0.999), AFTER_FIX)
        self._insert_bucket(conn, LMU_SIMULATOR, "two laps", _two_laps_in_one_buffer(), AFTER_FIX, player=False)
        self._insert_bucket(conn, "Assetto Corsa", "other sim", drive_lap(lap_time_scale=0.99), BEFORE_FIX)

    def _insert_stint(self, conn, session, lap_number, lap_time, start, end, updated_at, age):
        conn.execute(
            "INSERT INTO race_stints (simulator, track, wetness, temperature, car_name, tyre_compound, tyre_age_laps, "
            "lap_time, fuel_used_liters, is_valid, start_in_pit, end_in_pit, start_frame, end_frame, session_id, "
            "lap_number, updated_at) VALUES (?, 'Stadium', 0, 1, 'Car', 'Medium', ?, ?, 1.0, 1, 0, 0, ?, ?, ?, ?, ?)",
            (LMU_SIMULATOR, age, lap_time, start, end, session, lap_number, updated_at),
        )

    def _insert_sample(self, conn, session, lap_number, lap_time, session_time, recorded_at):
        conn.execute(
            "INSERT INTO lap_samples (session_id, stint_index, simulator, track_raw, circuit, layout, car_raw, car_id, "
            "car_class, wetness, temperature, tyre_age_laps, lap_number, lap_time_seconds, is_valid, start_in_pit, "
            "end_in_pit, session_time_s, provenance, recorded_at) "
            "VALUES (?, 0, ?, 'Stadium', 'stadium', 'stadium', 'Car', 'car', 'GT3', 0, 1, ?, ?, ?, 1, 0, 0, ?, 'live', ?)",
            (session, LMU_SIMULATOR, float(lap_number), lap_number, lap_time, session_time, recorded_at),
        )

    def _insert_stints_and_samples(self, conn):
        # Session "stints": laps 5-7 of 80.0, 81.0 and 82.0 s, each stored with
        # the time of the lap before it.
        self.true_times = {5: 80.0, 6: 81.0, 7: 82.0}
        start = 1000.0
        for age, lap_number in enumerate((5, 6, 7)):
            time = self.true_times[lap_number]
            stored = self.true_times.get(lap_number - 1, 79.0)
            self._insert_stint(
                conn, "stints", lap_number, stored,
                _frame_blob(start + 0.02, 0.02, 1.2), _frame_blob(start + time - 0.01, time - 0.01, 1379.4),
                BEFORE_FIX, age,
            )
            self._insert_sample(conn, "stints", lap_number, stored, start + 0.02, BEFORE_FIX)
            start += time
        # A stint lap recorded from 66 s into the lap, and its sample.
        self._insert_stint(conn, "joined", 0, 52.2, _frame_blob(66.2, 66.2, 900.0), _frame_blob(118.4, 118.4, 1379.0), AFTER_FIX, 10)
        self._insert_sample(conn, "joined", 0, 52.2, 66.2, AFTER_FIX)
        # A stint lap timed by its own start whose frames would put the time elsewhere.
        self._insert_stint(conn, "after", 3, 79.5, _frame_blob(10.02, 0.02, 1.0), _frame_blob(90.0, 80.0, 1379.0), AFTER_FIX, 11)
        # Session "samples": no stint laps. Laps 1-3 of 90, 91 and 92 s, each
        # stored with the previous lap's time; lap 3 has nothing after it.
        start = 500.0
        for lap_number, (time, stored) in enumerate(((90.0, 88.0), (91.0, 90.0), (92.0, 91.0)), start=1):
            self._insert_sample(conn, "samples", lap_number, stored, start + 0.02, BEFORE_FIX)
            start += time
        self._insert_sample(conn, "isolated after", 4, 95.5, 10.0, AFTER_FIX)

    # -- reads ----------------------------------------------------------------

    def _bucket_laps(self, car):
        with closing(sqlite3.connect(self.db_path)) as conn:
            row = conn.execute("SELECT payload, player_payload FROM lap_buckets WHERE car = ?", (car,)).fetchone()
        if row is None:
            return None
        return [pickle.loads(row[0]).top_laps[0]] + ([pickle.loads(row[1])] if row[1] else [])

    def _stint_times(self, session):
        with closing(sqlite3.connect(self.db_path)) as conn:
            return dict(conn.execute("SELECT lap_number, lap_time FROM race_stints WHERE session_id = ?", (session,)))

    def _sample_times(self, session):
        with closing(sqlite3.connect(self.db_path)) as conn:
            return dict(conn.execute("SELECT lap_number, lap_time_seconds FROM lap_samples WHERE session_id = ?", (session,)))

    # -- lap_buckets ----------------------------------------------------------

    def test_an_lmu_best_recorded_before_the_fix_takes_the_time_its_frames_took(self):
        for lap in self._bucket_laps("stale"):
            self.assertAlmostEqual(lap.lap_time_seconds, TRUE_LAP_S, delta=0.03)

    def test_an_lmu_best_recorded_after_the_fix_is_untouched(self):
        for lap in self._bucket_laps("after the fix"):
            self.assertAlmostEqual(lap.lap_time_seconds, TRUE_LAP_S * 0.999, places=9)

    def test_another_sims_best_is_not_retimed(self):
        for lap in self._bucket_laps("other sim"):
            self.assertAlmostEqual(lap.lap_time_seconds, TRUE_LAP_S * 0.99, places=9)

    def test_a_best_holding_two_laps_is_removed(self):
        self.assertIsNone(self._bucket_laps("two laps"))

    # -- race_stints -----------------------------------------------------------

    def test_stint_laps_take_the_gap_between_lap_starts_or_their_last_frame(self):
        times = self._stint_times("stints")
        self.assertAlmostEqual(times[5], 80.0, places=6)
        self.assertAlmostEqual(times[6], 81.0, places=6)
        self.assertAlmostEqual(times[7], 82.0 - 0.01, places=6)

    def test_a_stint_lap_recorded_from_midway_is_removed_with_its_sample(self):
        self.assertEqual(self._stint_times("joined"), {})
        self.assertEqual(self._sample_times("joined"), {})

    def test_a_stint_lap_recorded_after_the_fix_is_untouched(self):
        self.assertEqual(self._stint_times("after"), {3: 79.5})

    # -- lap_samples -------------------------------------------------------------

    def test_a_sample_takes_its_stint_laps_time(self):
        times = self._sample_times("stints")
        self.assertAlmostEqual(times[5], 80.0, places=6)
        self.assertAlmostEqual(times[6], 81.0, places=6)

    def test_a_sample_takes_the_clock_gap_the_next_laps_stored_time_vouches_for(self):
        times = self._sample_times("samples")
        self.assertAlmostEqual(times[1], 90.0, places=6)
        self.assertAlmostEqual(times[2], 91.0, places=6)

    def test_a_sample_whose_time_nothing_establishes_is_removed(self):
        self.assertNotIn(3, self._sample_times("samples"))

    def test_a_sample_recorded_after_the_fix_is_untouched(self):
        self.assertEqual(self._sample_times("isolated after"), {4: 95.5})

    # -- once, after a backup ----------------------------------------------------

    def test_the_database_is_backed_up_before_the_repair(self):
        with closing(sqlite3.connect(self.db_path + LAP_REPAIR_BACKUP_SUFFIX)) as conn:
            self.assertEqual(conn.execute("SELECT count(*) FROM lap_buckets").fetchone()[0], 4)

    def test_a_second_start_repairs_nothing(self):
        with closing(sqlite3.connect(self.db_path)) as conn, conn:
            conn.execute("UPDATE race_stints SET lap_time = 70.0 WHERE session_id = 'stints' AND lap_number = 5")
        self._start()
        self.assertEqual(self._stint_times("stints")[5], 70.0)


if __name__ == "__main__":
    unittest.main()
