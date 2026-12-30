# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Stored laps are rewritten once with their frames as columns, after a backup.

test_records.database is kept in the old format - a list of frame objects per
lap - so this runs the real rewrite on real stored laps every time.
"""
import os
import pickle
import shutil
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from storage.database import LAP_COLUMNS_BACKUP_SUFFIX, DatabaseManager
from storage.stored_frame_repair import FRAME_REWRITES

LEGACY_DB = Path(__file__).resolve().parent.parent / "test_records.database"


def _rows(db_path):
    with closing(sqlite3.connect(db_path)) as conn:
        return conn.execute("SELECT rowid, payload, player_payload FROM lap_buckets ORDER BY rowid").fetchall()


def _laps(payload, player_payload):
    laps = list(pickle.loads(payload).top_laps)
    if player_payload is not None:
        laps.append(pickle.loads(player_payload))
    return laps


class StoredLapColumnsMigrationTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.db_path = str(Path(self.dir) / "records.db")
        shutil.copy2(LEGACY_DB, self.db_path)
        # The stored frame rewrites change values on purpose; this is about the columns alone.
        with closing(sqlite3.connect(self.db_path)) as conn, conn:
            conn.executemany(
                "INSERT INTO settings (key, value) VALUES (?, 'done')",
                [(rewrite.setting,) for rewrite in FRAME_REWRITES],
            )
        self.legacy_rows = _rows(self.db_path)
        self._start()

    def tearDown(self):
        DatabaseManager._instance = None
        DatabaseManager._initialized = False
        shutil.rmtree(self.dir, ignore_errors=True)

    def _start(self):
        DatabaseManager._instance = None
        DatabaseManager._initialized = False
        DatabaseManager.get_instance(self.db_path)

    def test_every_stored_lap_is_rewritten_with_its_frames_as_columns(self):
        rewritten = _rows(self.db_path)
        self.assertEqual(len(rewritten), len(self.legacy_rows))
        for (_, old_payload, old_player), (_, new_payload, new_player) in zip(self.legacy_rows, rewritten):
            self.assertNotIn(b"LapFrames", old_payload)
            self.assertIn(b"LapFrames", new_payload)
            for old_lap, new_lap in zip(_laps(old_payload, old_player), _laps(new_payload, new_player), strict=True):
                self.assertEqual(new_lap.lap_time_seconds, old_lap.lap_time_seconds)
                self.assertEqual(list(new_lap.frames), list(old_lap.frames))

    def test_the_space_the_rewrite_freed_is_given_back(self):
        with closing(sqlite3.connect(self.db_path)) as conn:
            self.assertEqual(conn.execute("PRAGMA freelist_count").fetchone()[0], 0)

    def test_the_database_is_backed_up_before_the_rewrite(self):
        self.assertEqual(_rows(self.db_path + LAP_COLUMNS_BACKUP_SUFFIX), self.legacy_rows)

    def test_a_second_start_rewrites_nothing(self):
        rewritten = _rows(self.db_path)
        self._start()
        self.assertEqual(_rows(self.db_path), rewritten)

    def test_an_interrupted_rewrite_finishes_on_the_next_start_and_keeps_the_first_backup(self):
        row_id, legacy_payload, legacy_player = self.legacy_rows[0]
        backup_path = self.db_path + LAP_COLUMNS_BACKUP_SUFFIX
        backed_up_at = os.path.getmtime(backup_path)
        with closing(sqlite3.connect(self.db_path)) as conn, conn:
            conn.execute("DELETE FROM settings WHERE key = 'lap_buckets_frames_as_columns_v1'")
            conn.execute(
                "UPDATE lap_buckets SET payload = ?, player_payload = ? WHERE rowid = ?",
                (legacy_payload, legacy_player, row_id),
            )

        self._start()

        self.assertIn(b"LapFrames", _rows(self.db_path)[0][1])
        self.assertEqual(os.path.getmtime(backup_path), backed_up_at)


if __name__ == "__main__":
    unittest.main()
