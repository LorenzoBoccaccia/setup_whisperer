# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

import dataclasses
import datetime
import functools
import logging
import os
import pickle
import sqlite3
import threading
from contextlib import closing, contextmanager
from typing import Callable, Dict, List, Optional

import ormsgpack

from models.telemetry import PlayerTelemetry, REFUEL_DETECTION_LITERS
from storage.stored_frame_repair import FRAME_REWRITES, rewrite_stored_frames
from storage.lap_time_repair import repair_stored_laps

logger = logging.getLogger(__name__)

# Presence means the one-shot stint backfill of live lap_samples has run.
_STINT_BACKFILL_SETTING = "lap_samples_stint_backfill_v1"
# Presence means every stored lap has been re-pickled with its frames as columns.
_LAP_COLUMNS_SETTING = "lap_buckets_frames_as_columns_v1"
# Where the database is copied before that rewrite, next to it.
LAP_COLUMNS_BACKUP_SUFFIX = ".bak-before-lap-columns"
# Presence means stored laps have been through storage.lap_time_repair.
_LAP_REPAIR_SETTING = "stored_laps_whole_and_lmu_retimed_v1"
# Where the database is copied before that repair, next to it.
LAP_REPAIR_BACKUP_SUFFIX = ".bak-before-lap-repair"
# A VACUUM rebuilds the whole file (~34 s on a 560 MB database), so startup runs
# one only once at least this share of the file is free pages.
VACUUM_FREE_FRACTION = 0.20

class DatabaseManager:
    _instance = None
    _initialized = False

    # The web app and game-monitor process write to the same SQLite file from
    # separate processes; WAL lets readers and the single writer proceed
    # concurrently and the busy timeout makes a contending writer wait.
    _BUSY_TIMEOUT_MS = 30000

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super(DatabaseManager, cls).__new__(cls)
        return cls._instance

    @classmethod
    def get_instance(cls, db_path: str = "records.db"):
        if cls._instance is None:
             cls._instance = cls(db_path)
        return cls._instance

    def __init__(self, db_path: str = "records.db"):
        if not self._initialized:
             self._initialize_singleton(db_path)
             self._initialized = True

    def _initialize_singleton(self, db_path: str):
        self.db_path = db_path
        # lap_samples write generation (see lap_sample_generation). Established
        # before _initialize_db so migrations can invalidate caches safely.
        self._lap_sample_generation = 0
        # `+= 1` is not atomic: live storage and pooled-degradation background
        # threads touch the counter, so bumps take a lock; reads need none.
        self._lap_sample_generation_lock = threading.Lock()
        self._initialize_db()
        self._rewrite_stored_laps_as_columns()
        self._repair_stored_laps()
        self._rewrite_stored_frames()
        self._vacuum_if_worthwhile()

    def _connect(self) -> sqlite3.Connection:
        """Open a connection tuned for concurrent multi-process access.

        Passing ``timeout`` arms the busy handler before the PRAGMAs; WAL is a
        persistent database property while the busy timeout and synchronous
        level are re-applied on every connect.
        """
        conn = sqlite3.connect(self.db_path, timeout=self._BUSY_TIMEOUT_MS / 1000)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(f"PRAGMA busy_timeout={self._BUSY_TIMEOUT_MS}")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    @contextmanager
    def _db_context(self):
        """Context manager for database connections with error handling."""
        conn = None
        try:
            conn = self._connect()
            yield conn
            conn.commit()
        except sqlite3.Error as e:
            if conn:
                conn.rollback()
            logger.error(f"Database SQL error: {e}", exc_info=True)
            raise
        except Exception as e:
            if conn:
                conn.rollback()
            logger.error(f"Unexpected database error: {e}", exc_info=True)
            raise
        finally:
            if conn:
                conn.close()

    def _initialize_db(self):
        with self._db_context() as conn:
            c = conn.cursor()

            c.execute('''
                CREATE TABLE IF NOT EXISTS simulator (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT UNIQUE NOT NULL
                )
            ''')

            c.execute('''
                CREATE TABLE IF NOT EXISTS track (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    simulator_id INTEGER NOT NULL,
                    name TEXT NOT NULL,
                    FOREIGN KEY (simulator_id) REFERENCES simulator(id),
                    UNIQUE(simulator_id, name)
                )
            ''')

            c.execute('''
                CREATE TABLE IF NOT EXISTS record (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    track_id INTEGER NOT NULL,
                    car_name TEXT NOT NULL,
                    lap_time REAL NOT NULL,
                    lap_data BLOB NOT NULL,
                    wetness INTEGER DEFAULT 0, -- 0: Dry, 1: Damp, 2: Wet, 3: Flooded
                    FOREIGN KEY (track_id) REFERENCES track(id),
                    UNIQUE(track_id, car_name, wetness)
                )
            ''')
            c.execute('''
                CREATE TABLE IF NOT EXISTS last_laps (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    track_id INTEGER NOT NULL,
                    car_name TEXT NOT NULL,
                    lap_time REAL NOT NULL,
                    lap_data BLOB NOT NULL,
                    wetness INTEGER DEFAULT 0, -- 0: Dry, 1: Damp, 2: Wet, 3: Flooded
                    FOREIGN KEY (track_id) REFERENCES track(id),
                    UNIQUE(track_id, car_name, wetness)
                )
            ''')

            c.execute('CREATE INDEX IF NOT EXISTS idx_track_simulator_id ON track(simulator_id)')
            c.execute('CREATE INDEX IF NOT EXISTS idx_record_track_car_wetness ON record(track_id, car_name, wetness)')
            c.execute('CREATE INDEX IF NOT EXISTS idx_last_laps_track_car_wetness ON last_laps(track_id, car_name, wetness)')
            c.execute('''
                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
            ''')
            c.execute('CREATE INDEX IF NOT EXISTS idx_settings_key ON settings(key)')

            self._ensure_lap_bucket_schema(c)
            self._ensure_race_stints_schema(c)
            self._ensure_lap_samples_schema(c)
            self._backfill_lap_sample_stints(c)

    def _ensure_race_stints_schema(self, cursor: sqlite3.Cursor) -> None:
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='race_stints'")
        exists = cursor.fetchone() is not None
        if not exists:
            self._create_race_stints_table(cursor)
            return

        cursor.execute("PRAGMA table_info(race_stints)")
        columns = {row[1] for row in cursor.fetchall()}
        required_columns = {
            "id",
            "simulator",
            "track",
            "wetness",
            "temperature",
            "car_name",
            "tyre_compound",
            "tyre_age_laps",
            "lap_time",
            "fuel_used_liters",
            "is_valid",
            "start_in_pit",
            "end_in_pit",
            "start_frame",
            "end_frame",
            "session_id",
            "lap_number",
            "updated_at",
        }
        if columns == required_columns - {"updated_at"}:
            # Legacy tables without updated_at get the column with default 0,
            # sorting behind any row written after the migration.
            cursor.execute(
                "ALTER TABLE race_stints ADD COLUMN updated_at REAL NOT NULL DEFAULT 0"
            )
            columns.add("updated_at")
        missing = required_columns - columns
        extra = columns - required_columns
        if missing or extra:
            raise ValueError(
                "race_stints schema mismatch: "
                f"missing={sorted(missing)} extra={sorted(extra)}"
            )

    def _create_race_stints_table(self, cursor: sqlite3.Cursor) -> None:
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS race_stints (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                simulator TEXT NOT NULL,
                track TEXT NOT NULL,
                wetness INTEGER NOT NULL,
                temperature INTEGER NOT NULL,
                car_name TEXT NOT NULL,
                tyre_compound TEXT NOT NULL,
                tyre_age_laps REAL NOT NULL,
                lap_time REAL NOT NULL,
                fuel_used_liters REAL NOT NULL,
                is_valid INTEGER NOT NULL,
                start_in_pit INTEGER NOT NULL,
                end_in_pit INTEGER NOT NULL,
                start_frame BLOB NOT NULL,
                end_frame BLOB NOT NULL,
                session_id TEXT NOT NULL,
                lap_number INTEGER NOT NULL,
                updated_at REAL NOT NULL DEFAULT 0,
                UNIQUE(simulator, track, wetness, temperature, car_name, tyre_compound, tyre_age_laps)
            )
        ''')
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_race_stints_lookup "
            "ON race_stints(simulator, track, wetness, temperature, car_name)"
        )

    def _ensure_lap_samples_schema(self, cursor: sqlite3.Cursor) -> None:
        """Create or verify the lap_samples table (one row per clean lap).

        Append-only: one plain INSERT per lap, never an upsert, carrying summary
        numbers only; the pooled-degradation model needs N and every lap time.
        """
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='lap_samples'")
        exists = cursor.fetchone() is not None
        if not exists:
            self._create_lap_samples_table(cursor)
            return

        cursor.execute("PRAGMA table_info(lap_samples)")
        columns = {row[1] for row in cursor.fetchall()}
        required_columns = {
            "id",
            "session_id",
            "stint_index",
            "simulator",
            "track_raw",
            "circuit",
            "layout",
            "track_length_m",
            "car_raw",
            "car_id",
            "car_class",
            "compound_raw",
            "compound_class",
            "wetness",
            "temperature",
            "tyre_age_laps",
            "lap_number",
            "lap_time_seconds",
            "fuel_start_liters",
            "fuel_end_liters",
            "is_valid",
            "start_in_pit",
            "end_in_pit",
            "session_time_s",
            "tire_multiplier",
            "fuel_multiplier",
            "provenance",
            "recorded_at",
        }
        # No additive migrations exist yet; follow the updated_at precedent in
        # _ensure_race_stints_schema (ALTER TABLE ... ADD COLUMN before this
        # strict comparison).
        missing = required_columns - columns
        extra = columns - required_columns
        if missing or extra:
            raise ValueError(
                "lap_samples schema mismatch: "
                f"missing={sorted(missing)} extra={sorted(extra)}"
            )

    def _create_lap_samples_table(self, cursor: sqlite3.Cursor) -> None:
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS lap_samples (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                stint_index INTEGER NOT NULL,  -- 0-based within the session; groups laps for per-stint intercepts
                simulator TEXT NOT NULL,
                track_raw TEXT NOT NULL,       -- exactly as the sim reported it (audit trail for canonicalization)
                circuit TEXT NOT NULL,         -- canonical circuit: the identity k_track pools over
                layout TEXT NOT NULL,          -- canonical layout: length (and thus tyre-km) differs per layout
                track_length_m REAL,           -- for the tyre-km axis; NULL when the session never reported one
                car_raw TEXT NOT NULL,
                car_id TEXT NOT NULL,          -- canonical car identity
                car_class TEXT NOT NULL,       -- pooling key: degradation shape is a class property
                compound_raw TEXT,
                compound_class TEXT,           -- pooling key for the global shape g(.)
                wetness INTEGER NOT NULL,      -- bucket 0-3; 0 is dry, >0 pools as wet
                temperature INTEGER NOT NULL,  -- bucket 0-2
                tyre_age_laps REAL NOT NULL,
                lap_number INTEGER,
                lap_time_seconds REAL NOT NULL,
                fuel_start_liters REAL,        -- optional: fuel-less laps still carry degradation signal
                fuel_end_liters REAL,
                is_valid INTEGER NOT NULL,
                start_in_pit INTEGER NOT NULL,
                end_in_pit INTEGER NOT NULL,
                session_time_s REAL,           -- sim clock at lap end; orders laps within a session
                tire_multiplier REAL,          -- NULL = unknown (seeded rows); needed to unscale stored ages
                fuel_multiplier REAL,
                provenance TEXT NOT NULL DEFAULT 'live',  -- 'live' or 'seeded' (race_stints backfill)
                recorded_at REAL NOT NULL
            )
        ''')
        # The two read paths the pooled model takes: everything at one circuit
        # for the local severity (k_track) fit, and everything for one compound
        # class across all circuits for the global shape (g) fit.
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_lap_samples_track_lookup "
            "ON lap_samples(circuit, car_class, wetness)"
        )
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_lap_samples_global_lookup "
            "ON lap_samples(compound_class, car_class, temperature, wetness)"
        )

    def _backfill_lap_sample_stints(self, cursor: sqlite3.Cursor) -> None:
        """Re-segment live lap_samples rows by stint, once.

        A compound_class change is a tyre change; a refuel just opens a new
        stint group. Same rule as the live path. Seeded rows are left alone, as
        are same-compound tyre changes, which no stored column can distinguish.
        """
        if self._setting_value(cursor, _STINT_BACKFILL_SETTING) is not None:
            return

        cursor.execute(
            "SELECT id, session_id, lap_number, compound_class, "
            "fuel_start_liters, fuel_end_liters, stint_index, tyre_age_laps "
            "FROM lap_samples WHERE provenance = 'live' "
            "ORDER BY session_id, lap_number, session_time_s, id"
        )
        rows = cursor.fetchall()

        updates = []
        session_id = None
        for row in rows:
            row_id, row_session, lap_number, compound, fuel_start, fuel_end, stint_index, age = row
            if row_session != session_id:
                session_id = row_session
                stint = 0
                fitted_lap = lap_number
                previous_compound = compound
                previous_fuel_end = fuel_end
            else:
                tyres_changed = compound != previous_compound
                refuelled = (
                    fuel_start is not None
                    and previous_fuel_end is not None
                    and fuel_start > previous_fuel_end + REFUEL_DETECTION_LITERS
                )
                if tyres_changed or refuelled:
                    stint += 1
                if tyres_changed:
                    fitted_lap = lap_number
                previous_compound = compound
                previous_fuel_end = fuel_end

            new_age = float(lap_number - fitted_lap) if lap_number is not None else age
            if stint != stint_index or new_age != age:
                updates.append((stint, new_age, row_id))

        if updates:
            cursor.executemany(
                "UPDATE lap_samples SET stint_index = ?, tyre_age_laps = ? WHERE id = ?",
                updates,
            )
        self._save_setting_value(cursor, _STINT_BACKFILL_SETTING, "done")
        logger.info(
            "DB: Stint backfill re-segmented %d of %d live lap samples",
            len(updates), len(rows),
        )

    def _rewrite_stored_laps_as_columns(self) -> None:
        """Re-pickle every stored lap so its frames are held as columns, once.

        The database is copied first since the rewrite cannot be undone; rows
        commit one at a time so an interrupted run resumes on the next start.
        """
        with self._db_context() as conn:
            cursor = conn.cursor()
            if self._setting_value(cursor, _LAP_COLUMNS_SETTING) is not None:
                return
            row_ids = [row_id for (row_id,) in cursor.execute("SELECT rowid FROM lap_buckets ORDER BY rowid")]
        if row_ids:
            self._back_up_once(self.db_path + LAP_COLUMNS_BACKUP_SUFFIX)
            logger.info("DB: Rewriting %d stored lap buckets with their frames as columns", len(row_ids))
        for done, row_id in enumerate(row_ids, start=1):
            self._rewrite_lap_bucket_row(row_id)
            if done % 50 == 0 or done == len(row_ids):
                logger.info("DB: Rewrote %d of %d stored lap buckets", done, len(row_ids))
        with self._db_context() as conn:
            self._save_setting_value(conn.cursor(), _LAP_COLUMNS_SETTING, "done")

    def _vacuum_if_worthwhile(self) -> None:
        """Compact the file once enough of it is free pages.

        SQLite keeps freed pages for reuse; they accumulate after a big shrink
        such as the stored-lap rewrite.
        """
        with closing(self._connect()) as conn:
            page_count = conn.execute("PRAGMA page_count").fetchone()[0]
            free_pages = conn.execute("PRAGMA freelist_count").fetchone()[0]
            if not page_count or free_pages / page_count < VACUUM_FREE_FRACTION:
                return
            conn.execute("VACUUM")
        logger.info("DB: Vacuumed %s, %.0f%% of which was free pages", self.db_path, 100 * free_pages / page_count)

    def _repair_stored_laps(self) -> None:
        """Remove stored bests that are not one whole lap and re-time LMU laps, once.

        See storage.lap_time_repair. Backed up first and run in one transaction.
        """
        with self._db_context() as conn:
            cursor = conn.cursor()
            if self._setting_value(cursor, _LAP_REPAIR_SETTING) is not None:
                return
            has_laps = any(
                cursor.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone()
                for table in ("lap_buckets", "race_stints", "lap_samples")
            )
        if has_laps:
            self._back_up_once(self.db_path + LAP_REPAIR_BACKUP_SUFFIX)
        with self._db_context() as conn:
            cursor = conn.cursor()
            tally = repair_stored_laps(cursor)
            self._save_setting_value(cursor, _LAP_REPAIR_SETTING, "done")
        logger.info("DB: Repaired stored laps: %s", tally)
        if tally.samples_changed:
            self._clear_lap_sample_caches()

    def _rewrite_stored_frames(self) -> None:
        """Apply each of storage.stored_frame_repair's rewrites once.

        Each runs in one transaction with its settings key; every rewrite has an
        exact inverse, so no backup is taken.
        """
        for rewrite in FRAME_REWRITES:
            with self._db_context() as conn:
                cursor = conn.cursor()
                if self._setting_value(cursor, rewrite.setting) is not None:
                    continue
                rows = rewrite_stored_frames(cursor, rewrite)
                self._save_setting_value(cursor, rewrite.setting, "done")
            logger.info("DB: Rewrote stored frames in %d rows for %s", rows, rewrite.setting)

    def _back_up_once(self, backup_path: str) -> None:
        """Copy the database to backup_path unless an earlier, interrupted run already did."""
        if os.path.exists(backup_path):
            return
        with self._db_context() as source, closing(sqlite3.connect(backup_path)) as backup:
            source.backup(backup)
        logger.info("DB: Backed up %s to %s", self.db_path, backup_path)

    def _rewrite_lap_bucket_row(self, row_id: int) -> None:
        with self._db_context() as conn:
            cursor = conn.cursor()
            payload, player_payload = cursor.execute(
                "SELECT payload, player_payload FROM lap_buckets WHERE rowid = ?", (row_id,)
            ).fetchone()
            cursor.execute(
                "UPDATE lap_buckets SET payload = ?, player_payload = ? WHERE rowid = ?",
                (
                    pickle.dumps(pickle.loads(payload)),
                    None if player_payload is None else pickle.dumps(pickle.loads(player_payload)),
                    row_id,
                ),
            )

    def _setting_value(self, cursor: sqlite3.Cursor, key: str) -> Optional[str]:
        cursor.execute("SELECT value FROM settings WHERE key = ?", (key,))
        row = cursor.fetchone()
        return row[0] if row else None

    def _save_setting_value(self, cursor: sqlite3.Cursor, key: str, value: str) -> None:
        cursor.execute(
            "INSERT OR REPLACE INTO settings (key, value) VALUES (?, ?)", (key, value)
        )

    def _ensure_lap_bucket_schema(self, cursor: sqlite3.Cursor) -> None:
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='lap_buckets'")
        if cursor.fetchone() is None:
            self._create_lap_buckets_table(cursor)
            return

        cursor.execute("PRAGMA table_info(lap_buckets)")
        columns = {row[1] for row in cursor.fetchall()}
        if "tyre_compound" not in columns:
            self._migrate_lap_buckets(cursor)
            return
        needs_rebuild = False
        if "is_player_lap" not in columns:
            needs_rebuild = True
        if not self._lap_bucket_has_player_key(cursor):
            needs_rebuild = True
        if needs_rebuild:
            self._rebuild_lap_buckets_with_player_key(cursor, columns)
            return
        if "player_payload" not in columns:
            cursor.execute("ALTER TABLE lap_buckets ADD COLUMN player_payload BLOB")

        self._create_lap_buckets_indexes(cursor)

    def _lap_bucket_has_player_key(self, cursor: sqlite3.Cursor) -> bool:
        expected_columns = {
            "simulator",
            "track",
            "layout_length",
            "car",
            "wetness",
            "temperature",
            "tyre_compound",
            "is_player_lap",
        }
        cursor.execute("PRAGMA index_list(lap_buckets)")
        for row in cursor.fetchall():
            unique = bool(row[2])
            if not unique:
                continue
            index_name = row[1]
            cursor.execute(f"PRAGMA index_info('{index_name}')")
            index_columns = {info[2] for info in cursor.fetchall()}
            if index_columns == expected_columns:
                return True
        return False

    def _create_lap_buckets_table(self, cursor: sqlite3.Cursor) -> None:
        cursor.execute(
            '''
                CREATE TABLE IF NOT EXISTS lap_buckets (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    simulator TEXT NOT NULL,
                    track TEXT NOT NULL,
                    layout_length REAL NOT NULL,
                    car TEXT NOT NULL,
                    wetness INTEGER NOT NULL,
                    temperature INTEGER NOT NULL,
                    tyre_compound TEXT NOT NULL,
                    is_player_lap INTEGER NOT NULL,
                    payload BLOB NOT NULL,
                    player_payload BLOB,
                    updated_at REAL NOT NULL,
                    UNIQUE(simulator, track, layout_length, car, wetness, temperature, tyre_compound, is_player_lap)
                )
            '''
        )
        self._create_lap_buckets_indexes(cursor)

    def _create_lap_buckets_indexes(self, cursor: sqlite3.Cursor) -> None:
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_lap_buckets_lookup "
            "ON lap_buckets(simulator, track, car, wetness, temperature, tyre_compound, is_player_lap)"
        )

    def _archive_lap_buckets(self, cursor: sqlite3.Cursor, reason: str) -> str:
        legacy_name = f"lap_buckets_legacy_{int(datetime.datetime.utcnow().timestamp())}"
        cursor.execute(f"ALTER TABLE lap_buckets RENAME TO {legacy_name}")
        logger.warning(
            "Lap bucket schema %s; renamed existing table to %s and created a new schema.",
            reason,
            legacy_name,
        )
        self._create_lap_buckets_table(cursor)
        return legacy_name

    def _migrate_lap_buckets(self, cursor: sqlite3.Cursor) -> None:
        self._archive_lap_buckets(cursor, "missing tyre_compound")

    def _rebuild_lap_buckets_with_player_key(self, cursor: sqlite3.Cursor, columns: set[str]) -> None:
        legacy_name = self._archive_lap_buckets(cursor, "missing player key")
        if "tyre_compound" not in columns:
            logger.warning("Lap bucket legacy table missing tyre_compound; skipping data migration.")
            return

        select_columns = [
            "simulator",
            "track",
            "layout_length",
            "car",
            "wetness",
            "temperature",
            "tyre_compound",
            "payload",
            "updated_at",
        ]
        if "player_payload" in columns:
            select_columns.append("player_payload")
        if "is_player_lap" in columns:
            select_columns.append("is_player_lap")

        cursor.execute(
            f"SELECT {', '.join(select_columns)} FROM {legacy_name}"
        )
        rows = cursor.fetchall()
        if not rows:
            return

        for row in rows:
            values = dict(zip(select_columns, row))
            is_player_value = values.get("is_player_lap")
            is_player_value = 1 if is_player_value == 1 else 0
            cursor.execute(
                '''
                INSERT INTO lap_buckets (
                    simulator, track, layout_length, car, wetness, temperature, tyre_compound,
                    is_player_lap, payload, player_payload, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''',
                (
                    values["simulator"],
                    values["track"],
                    values["layout_length"],
                    values["car"],
                    values["wetness"],
                    values["temperature"],
                    values["tyre_compound"],
                    is_player_value,
                    values["payload"],
                    values.get("player_payload"),
                    values["updated_at"],
                ),
            )


    def store_lap_bucket(
        self,
        simulator: str,
        track: str,
        layout_length: float,
        car: str,
        wetness: int,
        temperature: int,
        tyre_compound: str,
        payload: bytes,
        updated_at: float,
        player_payload: Optional[bytes] = None,
        is_player_lap: Optional[bool] = None,
    ) -> None:
        if not tyre_compound:
            raise ValueError("tyre_compound is required to store lap bucket")
        if is_player_lap is None:
            raise ValueError("is_player_lap is required to store lap bucket")
        with self._db_context() as conn:
            c = conn.cursor()
            is_player_value = int(is_player_lap)
            c.execute(
                '''
                INSERT INTO lap_buckets
                (simulator, track, layout_length, car, wetness, temperature, tyre_compound, is_player_lap, payload, player_payload, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(simulator, track, layout_length, car, wetness, temperature, tyre_compound, is_player_lap)
                DO UPDATE SET
                    payload=excluded.payload,
                    updated_at=excluded.updated_at,
                    player_payload=COALESCE(excluded.player_payload, lap_buckets.player_payload)
                ''',
                (
                    simulator,
                    track,
                    layout_length,
                    car,
                    wetness,
                    temperature,
                    tyre_compound,
                    is_player_value,
                    payload,
                    player_payload,
                    updated_at,
                ),
            )

    def load_lap_bucket(
        self,
        simulator: str,
        track: str,
        layout_length: float,
        car: str,
        wetness: int,
        temperature: int,
        tyre_compound: str,
        is_player_lap: Optional[bool] = None,
    ):
        if not tyre_compound:
            raise ValueError("tyre_compound is required to load lap bucket")
        with self._db_context() as conn:
            c = conn.cursor()
            params = [simulator, track, layout_length, car, wetness, temperature, tyre_compound]
            if is_player_lap is None:
                c.execute(
                    '''
                    SELECT payload FROM lap_buckets
                    WHERE simulator = ? AND track = ? AND layout_length = ? AND car = ? AND wetness = ? AND temperature = ? AND tyre_compound = ?
                    ''',
                    params,
                )
                rows = c.fetchall()
                if not rows:
                    return None
                snapshots = []
                for (payload,) in rows:
                    snapshot = pickle.loads(payload)
                    if not getattr(snapshot, "top_laps", None):
                        raise ValueError("Lap bucket payload missing top_laps for combined load")
                    snapshots.append(snapshot)
                return min(snapshots, key=lambda s: s.top_laps[0].lap_time_seconds)
            is_player_value = int(is_player_lap)
            params.append(is_player_value)
            c.execute(
                '''
                SELECT payload FROM lap_buckets
                WHERE simulator = ? AND track = ? AND layout_length = ? AND car = ? AND wetness = ? AND temperature = ? AND tyre_compound = ? AND is_player_lap = ?
                ''',
                params,
            )
            row = c.fetchone()
            if not row:
                return None
            return pickle.loads(row[0])

    def load_best_player_lap(
        self,
        simulator: str,
        track: str,
        car: str,
        wetness: int,
    ):
        """The player's FASTEST stored lap for this car and track, frames included.

        Keyed by car, track and wetness, deliberately not compound or
        temperature: used to fit fuel flow against speed. Wetness stays in the key.
        """
        with self._db_context() as conn:
            c = conn.cursor()
            c.execute(
                '''
                SELECT player_payload FROM lap_buckets
                WHERE simulator = ? AND track = ? AND car = ? AND wetness = ?
                  AND player_payload IS NOT NULL
                ''',
                (simulator, track, car, wetness),
            )
            best = None
            for (payload,) in c.fetchall():
                lap = pickle.loads(payload)
                if not getattr(lap, "is_valid", False) or not getattr(lap, "frames", None):
                    continue
                if best is None or lap.lap_time_seconds < best.lap_time_seconds:
                    best = lap
            return best

    def get_lap_bucket_best_times(
        self,
        simulator: str,
        track: str,
        layout_length: float,
        wetness: int,
        temperature: int,
        tyre_compound: str,
        is_player_lap: Optional[bool] = None,
    ) -> dict[str, float]:
        if not tyre_compound:
            raise ValueError("tyre_compound is required to query lap buckets")
        with self._db_context() as conn:
            c = conn.cursor()
            params = [simulator, track, layout_length, wetness, temperature, tyre_compound]
            if is_player_lap is None:
                c.execute(
                    '''
                    SELECT car, payload FROM lap_buckets
                    WHERE simulator = ? AND track = ? AND layout_length = ? AND wetness = ? AND temperature = ? AND tyre_compound = ?
                    ''',
                    params,
                )
            else:
                params.append(int(is_player_lap))
                c.execute(
                    '''
                    SELECT car, payload FROM lap_buckets
                    WHERE simulator = ? AND track = ? AND layout_length = ? AND wetness = ? AND temperature = ? AND tyre_compound = ? AND is_player_lap = ?
                    ''',
                    params,
                )
            rows = c.fetchall()
        results: dict[str, float] = {}
        for car, payload in rows:
            snapshot = pickle.loads(payload)
            if not getattr(snapshot, "top_laps", None):
                raise ValueError(f"Lap bucket payload missing top_laps for car={car}")
            best_lap = snapshot.top_laps[0]
            # A lap refused as a reference must not gate out genuine laps here.
            shortfall = best_lap.reference_shortfall(layout_length)
            if shortfall is not None:
                logger.warning("DB: skipping best time %.3fs for car=%s: %s", best_lap.lap_time_seconds, car, shortfall)
                continue
            best_time = best_lap.lap_time_seconds
            current_best = results.get(car)
            if current_best is None or best_time < current_best:
                results[car] = best_time
        return results

    @functools.lru_cache(maxsize=128)
    def get_lap_bucket_conditions(
        self,
        simulator: str,
        track: str,
    ) -> List[Dict[str, int]]:
        logger.info("DB: Getting lap bucket conditions for %s/%s", simulator, track)
        with self._db_context() as conn:
            c = conn.cursor()
            c.execute(
                '''
                SELECT DISTINCT wetness, temperature
                FROM lap_buckets
                WHERE simulator = ? AND track = ?
                ORDER BY wetness, temperature
                ''',
                (simulator, track),
            )
            rows = c.fetchall()
        return [{"wetness": wetness, "temperature": temperature} for wetness, temperature in rows]

    def _log_fuel_delta_error(
        self,
        fuel_used_liters,
        start_frame,
        end_frame,
        session_id,
        lap_number,
        lap_time_seconds,
        simulator_name,
        track_name,
        car_name,
        wetness_bucket,
        temperature_bucket,
        tyre_compound,
        tyre_age_laps,
        is_valid,
        start_in_pit,
        end_in_pit,
    ):
        logger.error(
            "=== LAP BOUNDARY FUEL DELTA ERROR ===\n"
            f"Fuel delta: {fuel_used_liters:.6f} (start_fuel={start_frame.fuel_liters:.6f}, end_fuel={end_frame.fuel_liters:.6f})\n"
            f"Session ID: {session_id}\n"
            f"Lap number: {lap_number}\n"
            f"Lap time: {lap_time_seconds:.3f}s\n"
            f"Simulator: {simulator_name}\n"
            f"Track: {track_name}\n"
            f"Car: {car_name}\n"
            f"Wetness bucket: {wetness_bucket}\n"
            f"Temperature bucket: {temperature_bucket}\n"
            f"Tyre compound: {tyre_compound}\n"
            f"Tyre age laps: {tyre_age_laps}\n"
            f"Is valid: {is_valid}\n"
            f"Start in pit: {start_in_pit}\n"
            f"End in pit: {end_in_pit}\n"
            "--- START FRAME ---\n"
            f"  driver_id: {start_frame.driver_id}\n"
            f"  is_player: {start_frame.is_player}\n"
            f"  lap_number: {start_frame.lap_number}\n"
            f"  lap_distance_meters: {start_frame.lap_distance_meters:.2f}\n"
            f"  lap_progress: {start_frame.lap_progress:.4f}\n"
            f"  speed_kph: {start_frame.speed_kph:.2f}\n"
            f"  time_from_lap_start_ms: {start_frame.time_from_lap_start_ms:.0f}\n"
            f"  session_time_s: {start_frame.session_time_s:.2f}\n"
            f"  is_valid_lap: {start_frame.is_valid_lap}\n"
            f"  is_in_pit: {start_frame.is_in_pit}\n"
            f"  is_jitter: {start_frame.is_jitter}\n"
            f"  position: ({start_frame.position_x:.2f}, {start_frame.position_y:.2f}, {start_frame.position_z:.2f})\n"
            f"  velocity: ({start_frame.velocity_x:.2f}, {start_frame.velocity_y:.2f}, {start_frame.velocity_z:.2f})\n"
            f"  throttle: {start_frame.throttle}\n"
            f"  brake: {start_frame.brake}\n"
            f"  clutch: {start_frame.clutch}\n"
            f"  rpm: {start_frame.rpm}\n"
            f"  gear: {start_frame.gear}\n"
            f"  fuel_liters: {start_frame.fuel_liters}\n"
            f"  fuel_capacity_liters: {start_frame.fuel_capacity_liters}\n"
            f"  race_position: {start_frame.race_position}\n"
            f"  current_tyre_age_laps: {start_frame.current_tyre_age_laps}\n"
            f"  out_track_limit: {start_frame.out_track_limit}\n"
            f"  wheel_compounds: {[w.tyre_compound for w in start_frame.wheel_compounds]}\n"
            f"  wheels present: {start_frame.wheels is not None}\n"
            "--- END FRAME ---\n"
            f"  driver_id: {end_frame.driver_id}\n"
            f"  is_player: {end_frame.is_player}\n"
            f"  lap_number: {end_frame.lap_number}\n"
            f"  lap_distance_meters: {end_frame.lap_distance_meters:.2f}\n"
            f"  lap_progress: {end_frame.lap_progress:.4f}\n"
            f"  speed_kph: {end_frame.speed_kph:.2f}\n"
            f"  time_from_lap_start_ms: {end_frame.time_from_lap_start_ms:.0f}\n"
            f"  session_time_s: {end_frame.session_time_s:.2f}\n"
            f"  is_valid_lap: {end_frame.is_valid_lap}\n"
            f"  is_in_pit: {end_frame.is_in_pit}\n"
            f"  is_jitter: {end_frame.is_jitter}\n"
            f"  position: ({end_frame.position_x:.2f}, {end_frame.position_y:.2f}, {end_frame.position_z:.2f})\n"
            f"  velocity: ({end_frame.velocity_x:.2f}, {end_frame.velocity_y:.2f}, {end_frame.velocity_z:.2f})\n"
            f"  throttle: {end_frame.throttle}\n"
            f"  brake: {end_frame.brake}\n"
            f"  clutch: {end_frame.clutch}\n"
            f"  rpm: {end_frame.rpm}\n"
            f"  gear: {end_frame.gear}\n"
            f"  fuel_liters: {end_frame.fuel_liters}\n"
            f"  fuel_capacity_liters: {end_frame.fuel_capacity_liters}\n"
            f"  race_position: {end_frame.race_position}\n"
            f"  current_tyre_age_laps: {end_frame.current_tyre_age_laps}\n"
            f"  out_track_limit: {end_frame.out_track_limit}\n"
            f"  wheel_compounds: {[w.tyre_compound for w in end_frame.wheel_compounds]}\n"
            f"  wheels present: {end_frame.wheels is not None}\n"
            "==================================="
        )

    def _should_replace_stint(self, existing, lap_time_seconds, is_valid) -> bool:
        if existing is None:
            return True
        existing_lap_time, existing_valid = existing
        existing_valid = bool(existing_valid)
        if existing_valid and not is_valid:
            return False
        if not existing_valid and is_valid:
            return True
        return lap_time_seconds < existing_lap_time

    def store_lap_boundary(
        self,
        simulator_name: str,
        track_name: str,
        wetness_bucket: int,
        temperature_bucket: int,
        car_name: str,
        session_id: str,
        lap_number: int,
        lap_time_seconds: float,
        tyre_compound: str,
        tyre_age_laps: float,
        is_valid: bool,
        start_in_pit: bool,
        end_in_pit: bool,
        start_frame: PlayerTelemetry,
        end_frame: PlayerTelemetry,
    ) -> bool:
        logger.info(
            "DB: Storing lap boundary for %s/%s/%s lap=%s session=%s",
            simulator_name,
            track_name,
            car_name,
            lap_number,
            session_id,
        )
        if lap_time_seconds <= 0:
            raise ValueError(
                f"lap_time_seconds must be positive (got {lap_time_seconds}, "
                f"session_id={session_id}, lap_number={lap_number}, "
                f"simulator={simulator_name}, track={track_name}, car={car_name})"
            )
        if not session_id:
            raise ValueError("session_id is required for lap boundary storage")
        if lap_number is None:
            raise ValueError(
                f"lap_number is required for lap boundary storage "
                f"(simulator={simulator_name}, track={track_name}, car={car_name})"
            )
        if not tyre_compound:
            raise ValueError(
                f"tyre_compound is required for lap boundary "
                f"(session_id={session_id}, lap_number={lap_number}, "
                f"simulator={simulator_name}, track={track_name}, car={car_name})"
            )
        if tyre_age_laps is None:
            raise ValueError(
                f"tyre_age_laps is required for lap boundary "
                f"(session_id={session_id}, lap_number={lap_number}, "
                f"simulator={simulator_name}, track={track_name}, car={car_name})"
            )
        if not isinstance(start_frame, PlayerTelemetry) or not start_frame.is_player:
            raise TypeError(
                f"start_frame must be PlayerTelemetry for lap boundary storage "
                f"(got type={type(start_frame)}, is_player={getattr(start_frame, 'is_player', None)}, "
                f"session_id={session_id}, lap_number={lap_number})"
            )
        if not isinstance(end_frame, PlayerTelemetry) or not end_frame.is_player:
            raise TypeError(
                f"end_frame must be PlayerTelemetry for lap boundary storage "
                f"(got type={type(end_frame)}, is_player={getattr(end_frame, 'is_player', None)}, "
                f"session_id={session_id}, lap_number={lap_number})"
            )
        if start_frame.fuel_liters is None or end_frame.fuel_liters is None:
            raise ValueError(
                f"Lap boundary frames missing fuel_liters "
                f"(start_fuel={start_frame.fuel_liters}, end_fuel={end_frame.fuel_liters}, "
                f"session_id={session_id}, lap_number={lap_number})"
            )
        fuel_used_liters = start_frame.fuel_liters - end_frame.fuel_liters
        if fuel_used_liters <= 0:
            self._log_fuel_delta_error(
                fuel_used_liters, start_frame, end_frame, session_id, lap_number,
                lap_time_seconds, simulator_name, track_name, car_name,
                wetness_bucket, temperature_bucket, tyre_compound, tyre_age_laps,
                is_valid, start_in_pit, end_in_pit,
            )
            return False
        if tyre_age_laps < 0:
            raise ValueError(
                f"Invalid tyre_age_laps for lap boundary storage: {tyre_age_laps} "
                f"(session_id={session_id}, lap_number={lap_number}, "
                f"simulator={simulator_name}, track={track_name}, car={car_name})"
            )
        try:
            start_payload = ormsgpack.packb(dataclasses.asdict(start_frame))
            end_payload = ormsgpack.packb(dataclasses.asdict(end_frame))
        except Exception as e:
            logger.error(f"DB: Failed to serialize lap boundary frames: {e}")
            raise

        stored = False
        with self._db_context() as conn:
            c = conn.cursor()
            c.execute(
                '''
                SELECT lap_time, is_valid
                FROM race_stints
                WHERE simulator = ? AND track = ? AND wetness = ? AND temperature = ?
                  AND car_name = ? AND tyre_compound = ? AND tyre_age_laps = ?
                ''',
                (
                    simulator_name,
                    track_name,
                    wetness_bucket,
                    temperature_bucket,
                    car_name,
                    tyre_compound,
                    tyre_age_laps,
                ),
            )
            existing = c.fetchone()
            should_store = self._should_replace_stint(existing, lap_time_seconds, is_valid)

            if should_store:
                c.execute(
                    '''
                    INSERT INTO race_stints (
                        simulator, track, wetness, temperature, car_name, tyre_compound, tyre_age_laps,
                        lap_time, fuel_used_liters, is_valid, start_in_pit, end_in_pit, start_frame, end_frame,
                        session_id, lap_number, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(simulator, track, wetness, temperature, car_name, tyre_compound, tyre_age_laps)
                    DO UPDATE SET
                        lap_time=excluded.lap_time,
                        fuel_used_liters=excluded.fuel_used_liters,
                        is_valid=excluded.is_valid,
                        start_in_pit=excluded.start_in_pit,
                        end_in_pit=excluded.end_in_pit,
                        start_frame=excluded.start_frame,
                        end_frame=excluded.end_frame,
                        session_id=excluded.session_id,
                        lap_number=excluded.lap_number,
                        updated_at=excluded.updated_at
                    ''',
                    (
                        simulator_name,
                        track_name,
                        wetness_bucket,
                        temperature_bucket,
                        car_name,
                        tyre_compound,
                        tyre_age_laps,
                        lap_time_seconds,
                        fuel_used_liters,
                        1 if is_valid else 0,
                        1 if start_in_pit else 0,
                        1 if end_in_pit else 0,
                        start_payload,
                        end_payload,
                        session_id,
                        lap_number,
                        datetime.datetime.utcnow().timestamp(),
                    ),
                )
                stored = True

        if stored:
            self.get_lap_boundaries.cache_clear()
        return stored

    @functools.lru_cache(maxsize=64)
    def get_lap_boundaries(
        self,
        simulator_name: str,
        track_name: str,
        car_name: str,
        wetness_bucket: int,
        temperature_bucket: int,
    ) -> List[dict]:
        logger.info(
            "DB: Getting lap boundaries for %s/%s/%s wet=%s temp=%s",
            simulator_name,
            track_name,
            car_name,
            wetness_bucket,
            temperature_bucket,
        )
        with self._db_context() as conn:
            c = conn.cursor()
            c.execute(
                '''
                SELECT id, session_id, lap_number, lap_time, fuel_used_liters, tyre_compound, tyre_age_laps, is_valid,
                       start_in_pit, end_in_pit, start_frame, end_frame, updated_at
                FROM race_stints
                WHERE simulator = ? AND track = ? AND car_name = ? AND wetness = ? AND temperature = ?
                ORDER BY tyre_compound, tyre_age_laps
                ''',
                (simulator_name, track_name, car_name, wetness_bucket, temperature_bucket),
            )
            results = c.fetchall()

        records: List[dict] = []
        for row in results:
            (
                row_id,
                session_id,
                lap_number,
                lap_time,
                fuel_used_liters,
                tyre_compound,
                tyre_age_laps,
                is_valid,
                start_in_pit,
                end_in_pit,
                start_payload,
                end_payload,
                updated_at,
            ) = row
            if tyre_age_laps is None:
                raise ValueError(
                    f"Lap boundary record missing tyre_age_laps "
                    f"(session_id={session_id}, lap_number={lap_number}, "
                    f"simulator={simulator_name}, track={track_name}, car={car_name})"
                )
            if fuel_used_liters is None:
                raise ValueError(
                    f"Lap boundary record missing fuel_used_liters "
                    f"(session_id={session_id}, lap_number={lap_number}, "
                    f"simulator={simulator_name}, track={track_name}, car={car_name})"
                )
            if fuel_used_liters <= 0:
                raise ValueError(
                    f"Invalid fuel_used_liters in lap boundary: {fuel_used_liters} "
                    f"(session_id={session_id}, lap_number={lap_number}, "
                    f"simulator={simulator_name}, track={track_name}, car={car_name}, "
                    f"is_valid={is_valid}, start_in_pit={start_in_pit}, end_in_pit={end_in_pit})"
                )
            if start_payload is None or end_payload is None:
                raise ValueError(
                    f"Lap boundary record missing frame payloads "
                    f"(session_id={session_id}, lap_number={lap_number}, "
                    f"simulator={simulator_name}, track={track_name}, car={car_name})"
                )
            start_frame = ormsgpack.unpackb(start_payload)
            end_frame = ormsgpack.unpackb(end_payload)
            records.append(
                {
                    "id": row_id,
                    "session_id": session_id,
                    "lap_number": lap_number,
                    "lap_time_seconds": lap_time,
                    "fuel_used_liters": fuel_used_liters,
                    "tyre_compound": tyre_compound,
                    "tyre_age_laps": tyre_age_laps,
                    "is_valid": bool(is_valid),
                    "start_in_pit": bool(start_in_pit),
                    "end_in_pit": bool(end_in_pit),
                    "start_frame": start_frame,
                    "end_frame": end_frame,
                    "updated_at": updated_at,
                }
            )
        return records

    # One row per clean lap, appended unconditionally; readers return plain
    # dicts and are lru_cached (app.py relies on __wrapped__, so keep the
    # decorators). The cache returns the same list to every caller: read-only.

    _LAP_SAMPLE_SELECT_COLUMNS = (
        "session_id, stint_index, circuit, layout, track_length_m, car_class, "
        "compound_class, compound_raw, wetness, temperature, tyre_age_laps, "
        "lap_time_seconds, fuel_start_liters, fuel_end_liters, is_valid, "
        "start_in_pit, end_in_pit, tire_multiplier, recorded_at, provenance"
    )

    @staticmethod
    def _lap_sample_row_to_dict(row: tuple) -> dict:
        """Map a _LAP_SAMPLE_SELECT_COLUMNS row to the sample-dict contract."""
        (
            session_id,
            stint_index,
            circuit,
            layout,
            track_length_m,
            car_class,
            compound_class,
            compound_raw,
            wetness,
            temperature,
            tyre_age_laps,
            lap_time_seconds,
            fuel_start_liters,
            fuel_end_liters,
            is_valid,
            start_in_pit,
            end_in_pit,
            tire_multiplier,
            recorded_at,
            provenance,
        ) = row
        return {
            "session_id": session_id,
            "stint_index": stint_index,
            "circuit": circuit,
            "layout": layout,
            "track_length_m": track_length_m,
            "car_class": car_class,
            "compound_class": compound_class,
            "compound_raw": compound_raw,
            "wetness": wetness,
            "temperature": temperature,
            "tyre_age_laps": tyre_age_laps,
            "lap_time_seconds": lap_time_seconds,
            "fuel_start_liters": fuel_start_liters,
            "fuel_end_liters": fuel_end_liters,
            "is_valid": bool(is_valid),
            "start_in_pit": bool(start_in_pit),
            "end_in_pit": bool(end_in_pit),
            "tire_multiplier": tire_multiplier,
            "recorded_at": recorded_at,
            "provenance": provenance,
        }

    @staticmethod
    def _wetness_clause(wet: bool) -> str:
        # Dry is exactly bucket 0. All wet buckets (1-3) pool together: k_track
        # is shared across dry temp buckets but wet stays separate, and wet data
        # is too scarce to split further.
        return "wetness > 0" if wet else "wetness = 0"

    def store_lap_sample(
        self,
        *,
        session_id: str,
        stint_index: int,
        simulator: str,
        track_raw: str,
        circuit: str,
        layout: str,
        track_length_m: Optional[float],
        car_raw: str,
        car_id: str,
        car_class: str,
        compound_raw: Optional[str],
        compound_class: Optional[str],
        wetness_bucket: int,
        temperature_bucket: int,
        tyre_age_laps: float,
        lap_number: Optional[int],
        lap_time_seconds: float,
        fuel_start_liters: Optional[float],
        fuel_end_liters: Optional[float],
        is_valid: bool,
        start_in_pit: bool,
        end_in_pit: bool,
        session_time_s: Optional[float],
        tire_multiplier: Optional[float],
        fuel_multiplier: Optional[float],
        provenance: str = "live",
    ) -> bool:
        """Append one clean-lap sample. Plain INSERT — never an upsert.

        Repeated stores of the "same" lap key must create new rows here. Fuel
        fields are optional so fuel-less or regen laps still carry degradation
        signal.
        """
        if lap_time_seconds is None or lap_time_seconds <= 0:
            raise ValueError(
                f"lap_time_seconds must be positive (got {lap_time_seconds}, "
                f"session_id={session_id}, lap_number={lap_number}, "
                f"simulator={simulator}, circuit={circuit}, car_id={car_id})"
            )
        if tyre_age_laps is None or tyre_age_laps < 0:
            raise ValueError(
                f"tyre_age_laps must be non-negative (got {tyre_age_laps}, "
                f"session_id={session_id}, lap_number={lap_number}, "
                f"simulator={simulator}, circuit={circuit}, car_id={car_id})"
            )
        if not session_id:
            raise ValueError("session_id is required for lap sample storage")
        if not circuit:
            raise ValueError(
                f"circuit is required for lap sample storage "
                f"(session_id={session_id}, lap_number={lap_number}, "
                f"simulator={simulator}, track_raw={track_raw})"
            )
        if not car_id:
            raise ValueError(
                f"car_id is required for lap sample storage "
                f"(session_id={session_id}, lap_number={lap_number}, "
                f"simulator={simulator}, car_raw={car_raw})"
            )

        # Timezone-aware now: utcnow() is deprecated and its naive .timestamp()
        # is skewed by the local UTC offset; this is the true epoch, comparable
        # with the floats stored in updated_at.
        recorded_at = datetime.datetime.now(datetime.UTC).timestamp()
        logger.info(
            "DB: Storing lap sample for %s/%s/%s lap=%s stint=%s session=%s",
            simulator,
            circuit,
            car_id,
            lap_number,
            stint_index,
            session_id,
        )
        with self._db_context() as conn:
            c = conn.cursor()
            c.execute(
                '''
                INSERT INTO lap_samples (
                    session_id, stint_index, simulator, track_raw, circuit, layout,
                    track_length_m, car_raw, car_id, car_class, compound_raw,
                    compound_class, wetness, temperature, tyre_age_laps, lap_number,
                    lap_time_seconds, fuel_start_liters, fuel_end_liters, is_valid,
                    start_in_pit, end_in_pit, session_time_s, tire_multiplier,
                    fuel_multiplier, provenance, recorded_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''',
                (
                    session_id,
                    stint_index,
                    simulator,
                    track_raw,
                    circuit,
                    layout,
                    track_length_m,
                    car_raw,
                    car_id,
                    car_class,
                    compound_raw,
                    compound_class,
                    wetness_bucket,
                    temperature_bucket,
                    tyre_age_laps,
                    lap_number,
                    lap_time_seconds,
                    fuel_start_liters,
                    fuel_end_liters,
                    1 if is_valid else 0,
                    1 if start_in_pit else 0,
                    1 if end_in_pit else 0,
                    session_time_s,
                    tire_multiplier,
                    fuel_multiplier,
                    provenance,
                    recorded_at,
                ),
            )
        self._clear_lap_sample_caches()
        return True

    def _clear_lap_sample_caches(self) -> None:
        # Every write path must drop all three readers; the generation bump
        # lives here so the O(1) freshness token can never drift from the caches
        # it stands in for.
        with self._lap_sample_generation_lock:
            self._lap_sample_generation += 1
        self.get_track_lap_samples.cache_clear()
        self.get_global_lap_samples.cache_clear()
        self.get_lap_sample_track_summaries.cache_clear()

    @property
    def lap_sample_generation(self) -> int:
        """Monotonic counter bumped on every lap_samples write in this process.

        An O(1) freshness token for memoizing a model derived from lap_samples;
        cross-process writes do not bump it, but all readers are process-local too.
        """
        return self._lap_sample_generation

    @functools.lru_cache(maxsize=32)
    def get_track_lap_samples(self, circuit: str, car_class: str, wet: bool) -> List[dict]:
        """All lap samples at one canonical circuit for one car class.

        Spans every compound and temp bucket for one cached read; consumers
        select one compound class per fit. Ordered for contiguous stint walks,
        with id breaking ties in recording order.
        """
        logger.info(
            "DB: Getting track lap samples for %s/%s wet=%s", circuit, car_class, wet
        )
        with self._db_context() as conn:
            c = conn.cursor()
            c.execute(
                f"SELECT {self._LAP_SAMPLE_SELECT_COLUMNS} FROM lap_samples "
                f"WHERE circuit = ? AND car_class = ? AND {self._wetness_clause(wet)} "
                "ORDER BY session_id, stint_index, tyre_age_laps, id",
                (circuit, car_class),
            )
            rows = c.fetchall()
        return [self._lap_sample_row_to_dict(row) for row in rows]

    @functools.lru_cache(maxsize=64)
    def get_global_lap_samples(
        self,
        compound_class: str,
        car_class: str,
        temperature_bucket: int,
        wet: bool,
    ) -> List[dict]:
        """Cross-track pool for the global degradation shape fit.

        Filters by compound-class x temp-bucket keys plus the wet/dry split,
        ordered by circuit then the same stint-walk order as
        get_track_lap_samples.
        """
        logger.info(
            "DB: Getting global lap samples for %s/%s temp=%s wet=%s",
            compound_class,
            car_class,
            temperature_bucket,
            wet,
        )
        with self._db_context() as conn:
            c = conn.cursor()
            c.execute(
                f"SELECT {self._LAP_SAMPLE_SELECT_COLUMNS} FROM lap_samples "
                "WHERE compound_class = ? AND car_class = ? AND temperature = ? "
                f"AND {self._wetness_clause(wet)} "
                "ORDER BY circuit, session_id, stint_index, tyre_age_laps, id",
                (compound_class, car_class, temperature_bucket),
            )
            rows = c.fetchall()
        return [self._lap_sample_row_to_dict(row) for row in rows]

    @functools.lru_cache(maxsize=8)
    def get_lap_sample_track_summaries(self, car_class: str, wet: bool) -> List[dict]:
        """Per-circuit sample counts: [{circuit, n_laps, n_stints}, ...].

        Seeded rows are excluded so confidence claims come from fully-recorded
        laps only.
        """
        logger.info(
            "DB: Getting lap sample track summaries for %s wet=%s", car_class, wet
        )
        with self._db_context() as conn:
            c = conn.cursor()
            # A stint is identified by (session_id, stint_index); SQLite's
            # COUNT(DISTINCT ...) takes a single expression, so concatenate
            # with a separator session ids (UUIDs) never contain.
            c.execute(
                "SELECT circuit, COUNT(*), "
                "COUNT(DISTINCT session_id || ':' || stint_index) "
                f"FROM lap_samples WHERE car_class = ? AND {self._wetness_clause(wet)} "
                "AND provenance != 'seeded' "
                "GROUP BY circuit ORDER BY circuit",
                (car_class,),
            )
            rows = c.fetchall()
        return [
            {"circuit": circuit, "n_laps": n_laps, "n_stints": n_stints}
            for circuit, n_laps, n_stints in rows
        ]

    def count_lap_samples(self) -> int:
        """Total lap_samples rows. Uncached: a full COUNT for status checks.

        Not for repeated freshness checks; use lap_sample_generation instead.
        """
        with self._db_context() as conn:
            c = conn.cursor()
            c.execute("SELECT COUNT(*) FROM lap_samples")
            return int(c.fetchone()[0])

    @staticmethod
    def _frame_fuel_liters(payload) -> Optional[float]:
        """Best-effort fuel_liters from an ormsgpack'd telemetry frame blob.

        Missing or corrupt payloads degrade to None; the lap still carries signal.
        """
        if payload is None:
            return None
        try:
            frame = ormsgpack.unpackb(payload)
        except Exception:
            return None
        if not isinstance(frame, dict):
            return None
        value = frame.get("fuel_liters")
        return float(value) if value is not None else None

    def seed_lap_samples_from_race_stints(
        self, canonicalize: Callable[[dict], Optional[dict]]
    ) -> int:
        """One-shot backfill of lap_samples from historical race_stints rows.

        Seeds genuine laps with provenance='seeded', stint_index=0 and
        tire_multiplier=None. ``canonicalize`` (injected from the coaching layer)
        maps a row dict to circuit/layout/car_id/car_class or None. Track length
        comes from the most common lap_buckets length; rows without one are
        skipped. No-op returning 0 when lap_samples is non-empty.
        """
        inserted = 0
        with self._db_context() as conn:
            c = conn.cursor()
            c.execute("SELECT EXISTS(SELECT 1 FROM lap_samples)")
            if c.fetchone()[0]:
                return 0
            # (simulator, track) -> layout_length with the most lap_buckets
            # rows behind it. Same-named tracks with several recorded lengths
            # (distinct layouts under one name) resolve to the most common.
            c.execute(
                """
                SELECT simulator, track, layout_length, COUNT(*) AS n
                FROM lap_buckets
                WHERE layout_length > 0
                GROUP BY simulator, track, layout_length
                ORDER BY n ASC
                """
            )
            length_by_track: Dict[tuple, float] = {}
            for sim_name, track_name, layout_length, _count in c.fetchall():
                # Ascending count order: the last write per key is the most
                # common length.
                length_by_track[(sim_name, track_name)] = float(layout_length)
            c.execute(
                '''
                SELECT id, simulator, track, wetness, temperature, car_name,
                       tyre_compound, tyre_age_laps, lap_time, fuel_used_liters,
                       is_valid, start_in_pit, end_in_pit, start_frame, end_frame,
                       session_id, lap_number, updated_at
                FROM race_stints
                '''
            )
            rows = c.fetchall()
            for row in rows:
                (
                    row_id,
                    simulator,
                    track,
                    wetness,
                    temperature,
                    car_name,
                    tyre_compound,
                    tyre_age_laps,
                    lap_time,
                    fuel_used_liters,
                    is_valid,
                    start_in_pit,
                    end_in_pit,
                    start_payload,
                    end_payload,
                    session_id,
                    lap_number,
                    updated_at,
                ) = row
                # Defensive: preserve the same invariants store_lap_sample
                # enforces rather than letting one corrupt legacy row abort
                # (and roll back) the entire migration.
                if lap_time is None or lap_time <= 0:
                    continue
                if tyre_age_laps is None or tyre_age_laps < 0:
                    continue
                canonical = canonicalize(
                    {
                        "id": row_id,
                        "simulator": simulator,
                        "track": track,
                        "wetness": wetness,
                        "temperature": temperature,
                        "car_name": car_name,
                        "tyre_compound": tyre_compound,
                        "tyre_age_laps": tyre_age_laps,
                        "lap_time": lap_time,
                        "fuel_used_liters": fuel_used_liters,
                        "is_valid": bool(is_valid),
                        "start_in_pit": bool(start_in_pit),
                        "end_in_pit": bool(end_in_pit),
                        "session_id": session_id,
                        "lap_number": lap_number,
                        "updated_at": updated_at,
                    }
                )
                if canonical is None:
                    continue
                # An empty canonical identity means the mapping failed; treat
                # it like an explicit skip instead of storing unpoolable rows.
                if not canonical.get("circuit") or not canonical.get("car_id"):
                    continue
                track_length_m = length_by_track.get((simulator, track))
                if track_length_m is None:
                    # No known length for this track: the tyre-km axis is
                    # undefined and the row could never participate in any
                    # fit - skip rather than store dead weight.
                    continue
                c.execute(
                    '''
                    INSERT INTO lap_samples (
                        session_id, stint_index, simulator, track_raw, circuit, layout,
                        track_length_m, car_raw, car_id, car_class, compound_raw,
                        compound_class, wetness, temperature, tyre_age_laps, lap_number,
                        lap_time_seconds, fuel_start_liters, fuel_end_liters, is_valid,
                        start_in_pit, end_in_pit, session_time_s, tire_multiplier,
                        fuel_multiplier, provenance, recorded_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ''',
                    (
                        session_id,
                        0,
                        simulator,
                        track,
                        canonical["circuit"],
                        canonical["layout"],
                        track_length_m,
                        car_name,
                        canonical["car_id"],
                        canonical["car_class"],
                        tyre_compound,
                        canonical.get("compound_class"),
                        wetness,
                        temperature,
                        tyre_age_laps,
                        lap_number,
                        lap_time,
                        self._frame_fuel_liters(start_payload),
                        self._frame_fuel_liters(end_payload),
                        1 if is_valid else 0,
                        1 if start_in_pit else 0,
                        1 if end_in_pit else 0,
                        None,
                        None,
                        None,
                        "seeded",
                        updated_at if updated_at is not None else 0.0,
                    ),
                )
                inserted += 1
        if inserted:
            self._clear_lap_sample_caches()
        logger.info("DB: Seeded %d lap samples from race_stints", inserted)
        return inserted

    @functools.lru_cache(maxsize=64)
    def get_available_lap_bucket_combinations(self) -> List[tuple[str, str, str]]:
        logger.info("DB: Getting all available lap bucket combinations")
        with self._db_context() as conn:
            c = conn.cursor()
            c.execute(
                '''
                SELECT DISTINCT simulator, track, car
                FROM lap_buckets
                ORDER BY simulator, track, car
                '''
            )
            combinations = c.fetchall()
        logger.info("DB: Found %d available lap bucket combinations.", len(combinations))
        return combinations

    @functools.lru_cache(maxsize=256)
    def get_lap_bucket_choices(
        self,
        simulator: str,
        track: str,
        car: str,
        wetness: int,
        temperature: int,
    ) -> List[Dict[str, object]]:
        logger.info(
            "DB: Getting lap bucket choices for %s/%s/%s wet=%s temp=%s",
            simulator,
            track,
            car,
            wetness,
            temperature,
        )
        with self._db_context() as conn:
            c = conn.cursor()
            c.execute(
                '''
                SELECT rowid, layout_length, wetness, temperature, tyre_compound, updated_at, is_player_lap, payload
                FROM lap_buckets
                WHERE simulator = ? AND track = ? AND car = ? AND wetness = ? AND temperature = ?
                ''',
                (simulator, track, car, wetness, temperature),
            )
            rows = c.fetchall()
        best_by_key: Dict[tuple[float, str], Dict[str, object]] = {}
        for rowid, layout_length, wetness_value, temperature_value, tyre_compound, updated_at, is_player_lap, payload in rows:
            snapshot = pickle.loads(payload)
            if not getattr(snapshot, "top_laps", None):
                raise ValueError(f"Lap bucket payload missing top_laps for rowid={rowid}")
            best_lap = snapshot.top_laps[0]
            lap_time = best_lap.lap_time_seconds
            if lap_time is None or lap_time <= 0:
                raise ValueError(f"Invalid lap time in lap bucket rowid={rowid}: {lap_time}")
            key = (float(layout_length), str(tyre_compound))
            entry = {
                "rowid": rowid,
                "layout_length": layout_length,
                "wetness": wetness_value,
                "temperature": temperature_value,
                "tyre_compound": tyre_compound,
                "updated_at": updated_at,
                "is_player_lap": is_player_lap,
                "lap_time_seconds": lap_time,
            }
            current = best_by_key.get(key)
            if current is None:
                best_by_key[key] = entry
                continue
            current_time = current["lap_time_seconds"]
            if lap_time < current_time:
                best_by_key[key] = entry
            elif lap_time == current_time and bool(is_player_lap) and not bool(current["is_player_lap"]):
                best_by_key[key] = entry
        return [
            {k: v for k, v in item.items() if k != "lap_time_seconds"}
            for item in sorted(
                best_by_key.values(),
                key=lambda value: (value["tyre_compound"], value["layout_length"]),
            )
        ]

    def load_lap_bucket_by_rowid(self, rowid: int):
        with self._db_context() as conn:
            c = conn.cursor()
            c.execute(
                '''
                SELECT payload FROM lap_buckets
                WHERE rowid = ?
                ''',
                (rowid,),
            )
            row = c.fetchone()
            if not row:
                return None
            try:
                return pickle.loads(row[0])
            except Exception as e:
                logger.error("DB: Failed to deserialize lap bucket rowid %s: %s", rowid, e)
                raise

    def delete_lap_bucket_by_rowid(self, rowid: int) -> None:
        if rowid <= 0:
            raise ValueError("rowid must be a positive integer")
        with self._db_context() as conn:
            c = conn.cursor()
            c.execute(
                '''
                DELETE FROM lap_buckets
                WHERE rowid = ?
                ''',
                (rowid,),
            )
        if c.rowcount == 0:
            raise ValueError(f"lap bucket rowid {rowid} was not found")
        self.get_available_lap_bucket_combinations.cache_clear()
        self.get_lap_bucket_choices.cache_clear()
        self.get_lap_bucket_conditions.cache_clear()

    def delete_lap_boundary_by_id(self, boundary_id: int) -> None:
        if boundary_id <= 0:
            raise ValueError("boundary_id must be a positive integer")
        with self._db_context() as conn:
            c = conn.cursor()
            # Capture the lap's identity before deleting so the matching
            # lap_samples rows (seeded and/or live for the same physical lap)
            # go with it.
            c.execute(
                "SELECT session_id, lap_number, simulator, track FROM race_stints WHERE id = ?",
                (boundary_id,),
            )
            identity = c.fetchone()
            c.execute(
                '''
                DELETE FROM race_stints
                WHERE id = ?
                ''',
                (boundary_id,),
            )
            if c.rowcount == 0:
                raise ValueError(f"lap boundary id {boundary_id} was not found")
            session_id, lap_number, simulator_name, track_raw = identity
            c.execute(
                '''
                DELETE FROM lap_samples
                WHERE session_id = ? AND lap_number = ? AND simulator = ? AND track_raw = ?
                ''',
                (session_id, lap_number, simulator_name, track_raw),
            )
        self.get_lap_boundaries.cache_clear()
        self._clear_lap_sample_caches()

    def save_setting(self, key: str, value: str):
        logger.info(f"DB: Saving setting '{key}' = '{value}'")
        with self._db_context() as conn:
            c = conn.cursor()
            c.execute('''
                INSERT OR REPLACE INTO settings (key, value)
                VALUES (?, ?)
            ''', (key, value))
            logger.info(f"DB: Setting '{key}' saved.")

    def load_setting(self, key: str) -> Optional[str]:
        logger.info(f"DB: Loading setting '{key}'")
        value = None
        with self._db_context() as conn:
            c = conn.cursor()
            c.execute('''
                SELECT value FROM settings WHERE key = ?
            ''', (key,))
            result = c.fetchone()
            if result:
                value = result[0]
                logger.info(f"DB: Setting '{key}' loaded with value '{value}'.")
            else:
                logger.info(f"DB: Setting '{key}' not found.")
        return value


    def clear_caches(self):
        self.get_lap_boundaries.cache_clear()
        self.get_available_lap_bucket_combinations.cache_clear()
        self.get_lap_bucket_choices.cache_clear()
        self.get_lap_bucket_conditions.cache_clear()
        # Via the shared helper so the lap-sample generation moves too,
        # invalidating memos keyed on it.
        self._clear_lap_sample_caches()
        logger.info("DB: Cleared all caches")
