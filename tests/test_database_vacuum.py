# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Startup compacts the database once enough of it is free pages, and only then.

A VACUUM rebuilds the whole file, so running one on every start would cost that
every start for nothing.
"""
import shutil
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from storage.database import VACUUM_FREE_FRACTION, DatabaseManager


def _free_fraction(db_path):
    with closing(sqlite3.connect(db_path)) as conn:
        pages = conn.execute("PRAGMA page_count").fetchone()[0]
        free = conn.execute("PRAGMA freelist_count").fetchone()[0]
    return free / pages


class StartupVacuumTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.db_path = str(Path(self.dir) / "records.db")
        self._start()

    def tearDown(self):
        DatabaseManager._instance = None
        DatabaseManager._initialized = False
        shutil.rmtree(self.dir, ignore_errors=True)

    def _start(self):
        DatabaseManager._instance = None
        DatabaseManager._initialized = False
        DatabaseManager.get_instance(self.db_path)

    def _free_up(self, share_deleted):
        """Grow the file with a scratch table, then delete this share of it."""
        with closing(sqlite3.connect(self.db_path)) as conn, conn:
            conn.execute("CREATE TABLE scratch (blob BLOB)")
            conn.executemany("INSERT INTO scratch VALUES (?)", [(bytes(4000),)] * 1000)
        with closing(sqlite3.connect(self.db_path)) as conn, conn:
            conn.execute("DELETE FROM scratch WHERE rowid <= ?", (int(1000 * share_deleted),))

    def test_a_file_that_is_largely_free_pages_is_vacuumed_at_startup(self):
        self._free_up(0.5)
        self.assertGreaterEqual(_free_fraction(self.db_path), VACUUM_FREE_FRACTION)
        self._start()
        self.assertEqual(_free_fraction(self.db_path), 0.0)

    def test_a_compact_file_is_left_alone(self):
        self._free_up(0.05)
        before = _free_fraction(self.db_path)
        self.assertGreater(before, 0.0)
        self._start()
        self.assertEqual(_free_fraction(self.db_path), before)


if __name__ == "__main__":
    unittest.main()
