# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for the lap_samples table and its DatabaseManager accessors.

lap_samples holds one row PER clean lap, appended with a plain INSERT — never
an upsert — so sample counts survive to read time. These tests pin the storage
contract: the schema, the no-upsert append semantics, the exact sample-dict
shape of the cached readers, the wet/dry partition, cache invalidation, and the
one-shot race_stints seed migration.
"""

import datetime
import os
import sqlite3
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import ormsgpack
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from storage.database import DatabaseManager

# The exact key set of the sample dicts both cached readers return — the
# contract the pooling module consumes. Any drift here breaks the estimator.
SAMPLE_DICT_KEYS = {
    "session_id",
    "stint_index",
    "circuit",
    "layout",
    "track_length_m",
    "car_class",
    "compound_class",
    "compound_raw",
    "wetness",
    "temperature",
    "tyre_age_laps",
    "lap_time_seconds",
    "fuel_start_liters",
    "fuel_end_liters",
    "is_valid",
    "start_in_pit",
    "end_in_pit",
    "tire_multiplier",
    "recorded_at",
    "provenance",
}

# Full physical column set of the table (reader dicts expose a subset).
EXPECTED_TABLE_COLUMNS = SAMPLE_DICT_KEYS | {
    "id",
    "simulator",
    "track_raw",
    "car_raw",
    "car_id",
    "lap_number",
    "session_time_s",
    "fuel_multiplier",
}

# Keys of the raw race_stints row dict handed to the injected canonicalize
# callable during seeding (frame blobs stay internal to the seeder).
RAW_STINT_ROW_KEYS = {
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
    "session_id",
    "lap_number",
    "updated_at",
}


@contextmanager
def _fresh_db():
    """Fresh DatabaseManager on a temp sqlite file.

    app.py claims the process-wide singleton at import time with the default
    records.db, so real-DB tests must reset _instance/_initialized before AND
    after.
    """
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
        db_path = tmp.name
    DatabaseManager._instance = None
    DatabaseManager._initialized = False
    try:
        db = DatabaseManager.get_instance(db_path)
        yield db, db_path
    finally:
        DatabaseManager._instance = None
        DatabaseManager._initialized = False
        for suffix in ("", "-wal", "-shm"):
            try:
                os.unlink(db_path + suffix)
            except OSError:
                pass


def _store_sample(db, **overrides):
    """store_lap_sample with realistic sim-string defaults, overridable per test."""
    params = dict(
        session_id="session-a",
        stint_index=0,
        simulator="AC",
        track_raw="jt_paul_ricard - long_chic",
        circuit="Paul Ricard",
        layout="long_chic",
        track_length_m=5842.0,
        car_raw="ks_ferrari_488_gt3",
        car_id="ferrari_488_gt3",
        car_class="GT3",
        compound_raw="Soft",
        compound_class="soft",
        wetness_bucket=0,
        temperature_bucket=1,
        tyre_age_laps=1.0,
        lap_number=5,
        lap_time_seconds=95.2,
        fuel_start_liters=50.0,
        fuel_end_liters=47.5,
        is_valid=True,
        start_in_pit=False,
        end_in_pit=False,
        session_time_s=600.0,
        tire_multiplier=1.0,
        fuel_multiplier=1.0,
    )
    params.update(overrides)
    return db.store_lap_sample(**params)


def _insert_race_stint(
    db_path,
    *,
    track="jt_paul_ricard - long_chic",
    car_name="ks_ferrari_488_gt3",
    compound="Soft",
    age=3.0,
    lap_time=96.5,
    fuel_used=2.5,
    session_id="seed-session",
    lap_number=4,
    updated_at=1_700_000_000.0,
    start_fuel=50.0,
    end_fuel=47.5,
):
    """Raw-insert a synthetic race_stints row (bypasses store_lap_boundary,
    which would demand full PlayerTelemetry frames)."""
    start_payload = ormsgpack.packb(
        {"fuel_liters": start_fuel} if start_fuel is not None else {}
    )
    end_payload = ormsgpack.packb(
        {"fuel_liters": end_fuel} if end_fuel is not None else {}
    )
    conn = sqlite3.connect(db_path)
    try:
        cur = conn.execute(
            "INSERT INTO race_stints (simulator, track, wetness, temperature,"
            " car_name, tyre_compound, tyre_age_laps, lap_time, fuel_used_liters,"
            " is_valid, start_in_pit, end_in_pit, start_frame, end_frame,"
            " session_id, lap_number, updated_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "AC",
                track,
                0,
                1,
                car_name,
                compound,
                age,
                lap_time,
                fuel_used,
                1,
                0,
                0,
                start_payload,
                end_payload,
                session_id,
                lap_number,
                updated_at,
            ),
        )
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def _insert_lap_bucket(
    db_path,
    *,
    track="jt_paul_ricard - long_chic",
    layout_length=5842.0,
    car="ks_ferrari_488_gt3",
):
    """Raw-insert a lap_buckets row: the reference-lap store whose
    layout_length the race_stints seed backfills track_length_m from."""
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            "INSERT INTO lap_buckets (simulator, track, layout_length, car,"
            " wetness, temperature, tyre_compound, is_player_lap, payload,"
            " updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ("AC", track, layout_length, car, 0, 1, "Soft", 1, b"payload", 1_700_000_000.0),
        )
        conn.commit()
    finally:
        conn.close()


def _raw_insert_sample(db_path, *, session_id="raw-session", tyre_age_laps=9.0):
    """Insert a lap_samples row behind the DatabaseManager's back — simulates
    the second process (web app vs monitor) writing the shared file, so no
    cache_clear fires."""
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            "INSERT INTO lap_samples (session_id, stint_index, simulator,"
            " track_raw, circuit, layout, track_length_m, car_raw, car_id,"
            " car_class, compound_raw, compound_class, wetness, temperature,"
            " tyre_age_laps, lap_number, lap_time_seconds, fuel_start_liters,"
            " fuel_end_liters, is_valid, start_in_pit, end_in_pit,"
            " session_time_s, tire_multiplier, fuel_multiplier, provenance,"
            " recorded_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                session_id,
                0,
                "AC",
                "jt_paul_ricard - long_chic",
                "Paul Ricard",
                "long_chic",
                5842.0,
                "ks_ferrari_488_gt3",
                "ferrari_488_gt3",
                "GT3",
                "Soft",
                "soft",
                0,
                1,
                tyre_age_laps,
                6,
                99.0,
                50.0,
                47.6,
                1,
                0,
                0,
                700.0,
                1.0,
                1.0,
                "live",
                1_700_000_100.0,
            ),
        )
        conn.commit()
    finally:
        conn.close()


def test_schema_created_on_fresh_db():
    with _fresh_db() as (_db, db_path):
        conn = sqlite3.connect(db_path)
        try:
            tables = {
                r[0]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            }
            assert "lap_samples" in tables
            columns = {r[1] for r in conn.execute("PRAGMA table_info(lap_samples)")}
            assert columns == EXPECTED_TABLE_COLUMNS
            indexes = {
                r[0]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='lap_samples'"
                )
            }
            assert "idx_lap_samples_track_lookup" in indexes
            assert "idx_lap_samples_global_lookup" in indexes
        finally:
            conn.close()


def test_schema_mismatch_raises_value_error():
    # A pre-existing lap_samples table with wrong columns must brick startup
    # loudly (the _ensure_race_stints_schema convention), not silently coexist.
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
        db_path = tmp.name
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("CREATE TABLE lap_samples (id INTEGER PRIMARY KEY, bogus TEXT)")
        conn.commit()
    finally:
        conn.close()
    DatabaseManager._instance = None
    DatabaseManager._initialized = False
    try:
        with pytest.raises(ValueError, match="lap_samples schema mismatch"):
            DatabaseManager.get_instance(db_path)
    finally:
        DatabaseManager._instance = None
        DatabaseManager._initialized = False
        for suffix in ("", "-wal", "-shm"):
            try:
                os.unlink(db_path + suffix)
            except OSError:
                pass


def test_store_keeps_one_row_per_store_no_upsert():
    with _fresh_db() as (db, _path):
        # The identical lap stored three times must yield three rows: keeping
        # N preserves the count, where race_stints would collapse these into a
        # single best-of row and discard it.
        for _ in range(3):
            assert _store_sample(db) is True
        assert db.count_lap_samples() == 3
        assert len(db.get_track_lap_samples("Paul Ricard", "GT3", False)) == 3


def test_store_validation_rejects_bad_input():
    with _fresh_db() as (db, _path):
        with pytest.raises(ValueError):
            _store_sample(db, lap_time_seconds=0)
        with pytest.raises(ValueError):
            _store_sample(db, lap_time_seconds=-1.0)
        with pytest.raises(ValueError):
            _store_sample(db, tyre_age_laps=-0.1)
        with pytest.raises(ValueError):
            _store_sample(db, session_id="")
        with pytest.raises(ValueError):
            _store_sample(db, circuit="")
        with pytest.raises(ValueError):
            _store_sample(db, car_id="")
        assert db.count_lap_samples() == 0


def test_optional_fields_none_round_trip():
    with _fresh_db() as (db, db_path):
        # Fuel (and the other optional fields) must be storable as None —
        # unlike race_stints, a fuel-less lap still carries degradation signal
        # and the estimator skips it for fuel modelling instead of rejecting.
        assert _store_sample(
            db,
            track_length_m=None,
            compound_raw=None,
            compound_class=None,
            lap_number=None,
            fuel_start_liters=None,
            fuel_end_liters=None,
            session_time_s=None,
            tire_multiplier=None,
            fuel_multiplier=None,
        ) is True
        rec = db.get_track_lap_samples("Paul Ricard", "GT3", False)[0]
        assert rec["track_length_m"] is None
        assert rec["compound_raw"] is None
        assert rec["compound_class"] is None
        assert rec["fuel_start_liters"] is None
        assert rec["fuel_end_liters"] is None
        assert rec["tire_multiplier"] is None
        conn = sqlite3.connect(db_path)
        try:
            row = conn.execute(
                "SELECT lap_number, session_time_s, fuel_multiplier FROM lap_samples"
            ).fetchone()
        finally:
            conn.close()
        assert row == (None, None, None)


def test_track_reader_dict_shape_matches_contract():
    with _fresh_db() as (db, _path):
        _store_sample(db)
        rows = db.get_track_lap_samples("Paul Ricard", "GT3", False)
        assert len(rows) == 1
        rec = rows[0]
        assert set(rec.keys()) == SAMPLE_DICT_KEYS
        assert rec["session_id"] == "session-a"
        assert rec["stint_index"] == 0
        assert rec["circuit"] == "Paul Ricard"
        assert rec["layout"] == "long_chic"
        assert rec["track_length_m"] == 5842.0
        assert rec["car_class"] == "GT3"
        assert rec["compound_class"] == "soft"
        assert rec["compound_raw"] == "Soft"
        assert rec["wetness"] == 0
        assert rec["temperature"] == 1
        assert rec["tyre_age_laps"] == 1.0
        assert rec["lap_time_seconds"] == 95.2
        assert rec["fuel_start_liters"] == 50.0
        assert rec["fuel_end_liters"] == 47.5
        # Flags come back as real bools, not sqlite ints.
        assert rec["is_valid"] is True
        assert rec["start_in_pit"] is False
        assert rec["end_in_pit"] is False
        assert rec["tire_multiplier"] == 1.0
        assert rec["provenance"] == "live"
        # recorded_at is a true (timezone-aware) epoch: closeness to now(UTC)
        # catches a naive utcnow().timestamp() skewed by the local UTC offset.
        now = datetime.datetime.now(datetime.UTC).timestamp()
        assert abs(rec["recorded_at"] - now) < 300


def test_global_reader_dict_shape_and_filters():
    with _fresh_db() as (db, _path):
        _store_sample(db, session_id="pr", circuit="Paul Ricard")
        _store_sample(db, session_id="spa", circuit="Spa")
        _store_sample(db, session_id="hot", temperature_bucket=2)  # other temp bucket
        _store_sample(db, session_id="hard", compound_class="hard")  # other compound
        _store_sample(db, session_id="rain", wetness_bucket=2)  # wet lap
        pool = db.get_global_lap_samples("soft", "GT3", 1, False)
        # Cross-track pool: both circuits, circuit-major ordering; the other
        # temp bucket, other compound class and wet lap are excluded.
        assert [r["session_id"] for r in pool] == ["pr", "spa"]
        assert set(pool[0].keys()) == SAMPLE_DICT_KEYS
        wet_pool = db.get_global_lap_samples("soft", "GT3", 1, True)
        assert [r["session_id"] for r in wet_pool] == ["rain"]


def test_wet_dry_partition():
    with _fresh_db() as (db, _path):
        _store_sample(db, session_id="dry", wetness_bucket=0)
        _store_sample(db, session_id="damp", wetness_bucket=1)
        _store_sample(db, session_id="soaked", wetness_bucket=3)
        dry = db.get_track_lap_samples("Paul Ricard", "GT3", False)
        # Dry is exactly bucket 0; every wet bucket (1-3) pools as wet.
        assert [r["session_id"] for r in dry] == ["dry"]
        wet = db.get_track_lap_samples("Paul Ricard", "GT3", True)
        assert sorted(r["wetness"] for r in wet) == [1, 3]


def test_order_by_stability():
    with _fresh_db() as (db, _path):
        # Inserted deliberately out of order; the reader must return stints
        # contiguously: session, then stint, then age.
        _store_sample(db, session_id="s-b", stint_index=0, tyre_age_laps=1.0)
        _store_sample(db, session_id="s-a", stint_index=1, tyre_age_laps=0.0)
        _store_sample(db, session_id="s-a", stint_index=0, tyre_age_laps=2.0)
        _store_sample(db, session_id="s-a", stint_index=0, tyre_age_laps=1.0)
        rows = db.get_track_lap_samples("Paul Ricard", "GT3", False)
        assert [
            (r["session_id"], r["stint_index"], r["tyre_age_laps"]) for r in rows
        ] == [
            ("s-a", 0, 1.0),
            ("s-a", 0, 2.0),
            ("s-a", 1, 0.0),
            ("s-b", 0, 1.0),
        ]


def test_store_invalidates_reader_caches():
    with _fresh_db() as (db, _path):
        _store_sample(db, tyre_age_laps=1.0)
        assert len(db.get_track_lap_samples("Paul Ricard", "GT3", False)) == 1
        assert len(db.get_global_lap_samples("soft", "GT3", 1, False)) == 1
        assert db.get_lap_sample_track_summaries("GT3", False)[0]["n_laps"] == 1
        # A second store must punch through the lru_cache: store -> read ->
        # store -> read sees the new row.
        _store_sample(db, tyre_age_laps=2.0)
        assert len(db.get_track_lap_samples("Paul Ricard", "GT3", False)) == 2
        assert len(db.get_global_lap_samples("soft", "GT3", 1, False)) == 2
        assert db.get_lap_sample_track_summaries("GT3", False)[0]["n_laps"] == 2


def test_clear_caches_covers_lap_sample_readers():
    with _fresh_db() as (db, db_path):
        _store_sample(db)
        # Prime all three caches.
        assert len(db.get_track_lap_samples("Paul Ricard", "GT3", False)) == 1
        assert len(db.get_global_lap_samples("soft", "GT3", 1, False)) == 1
        assert db.get_lap_sample_track_summaries("GT3", False)[0]["n_laps"] == 1
        # Write behind the manager's back (second-process scenario): no
        # cache_clear fires, so the stale read below proves lru caching is on.
        _raw_insert_sample(db_path)
        assert len(db.get_track_lap_samples("Paul Ricard", "GT3", False)) == 1
        db.clear_caches()
        assert len(db.get_track_lap_samples("Paul Ricard", "GT3", False)) == 2
        assert len(db.get_global_lap_samples("soft", "GT3", 1, False)) == 2
        assert db.get_lap_sample_track_summaries("GT3", False)[0]["n_laps"] == 2


def test_cached_readers_expose_wrapped_for_db_uncached():
    with _fresh_db() as (db, _path):
        _store_sample(db)
        # app.py's _db_uncached calls method.__wrapped__(method.__self__, ...)
        # to bypass the cache — an uncached getter would AttributeError there.
        for method in (
            db.get_track_lap_samples,
            db.get_global_lap_samples,
            db.get_lap_sample_track_summaries,
        ):
            assert hasattr(method, "__wrapped__")
        method = db.get_track_lap_samples
        rows = method.__wrapped__(method.__self__, "Paul Ricard", "GT3", False)
        assert len(rows) == 1


def test_track_summaries_group_by():
    with _fresh_db() as (db, _path):
        # Circuit A: session s1 with stint 0 (2 laps) + stint 1 (1 lap);
        # circuit B: 1 lap; plus one wet lap that must not leak into dry.
        _store_sample(db, session_id="s1", stint_index=0, tyre_age_laps=1.0)
        _store_sample(db, session_id="s1", stint_index=0, tyre_age_laps=2.0)
        _store_sample(db, session_id="s1", stint_index=1, tyre_age_laps=1.0)
        _store_sample(db, circuit="Spa", session_id="s2", stint_index=0)
        _store_sample(db, wetness_bucket=2, session_id="s3", stint_index=0)
        summaries = db.get_lap_sample_track_summaries("GT3", False)
        assert [s["circuit"] for s in summaries] == ["Paul Ricard", "Spa"]
        assert set(summaries[0].keys()) == {"circuit", "n_laps", "n_stints"}
        assert summaries[0]["n_laps"] == 3
        assert summaries[0]["n_stints"] == 2
        assert summaries[1]["n_laps"] == 1
        assert summaries[1]["n_stints"] == 1
        wet = db.get_lap_sample_track_summaries("GT3", True)
        assert wet == [{"circuit": "Paul Ricard", "n_laps": 1, "n_stints": 1}]


def test_count_lap_samples():
    with _fresh_db() as (db, _path):
        assert db.count_lap_samples() == 0
        _store_sample(db)
        _store_sample(db, tyre_age_laps=2.0)
        assert db.count_lap_samples() == 2


def test_lap_sample_generation_advances_on_every_write():
    """The O(1) freshness token consumers memoize against.

    PooledDegradationSource checks it on every ask, so it may not be a
    COUNT(*); reads must leave it alone or the memo it guards degenerates into
    no memo at all.
    """
    with _fresh_db() as (db, db_path):
        start = db.lap_sample_generation

        _store_sample(db)
        after_store = db.lap_sample_generation
        assert after_store > start

        # Reads never move it - otherwise every hit would invalidate itself.
        db.get_track_lap_samples("Paul Ricard", "GT3", False)
        db.get_global_lap_samples("soft", "GT3", 1, False)
        db.get_lap_sample_track_summaries("GT3", False)
        db.count_lap_samples()
        assert db.lap_sample_generation == after_store

        # Deleting the underlying race_stints lap also drops its lap_samples
        # rows, so it must invalidate too.
        boundary_id = _insert_race_stint(
            db_path, session_id="session-a", lap_number=5
        )
        db.delete_lap_boundary_by_id(boundary_id)
        after_delete = db.lap_sample_generation
        assert after_delete > after_store

        # A blanket cache drop is a "I may be stale" gesture; the memos keyed
        # on the generation have to hear it as well as the lru_caches under it.
        db.clear_caches()
        assert db.lap_sample_generation > after_delete


def test_seed_migration_advances_lap_sample_generation():
    """The auto-seed backfills the whole pool in one transaction and runs on
    the pooled source's background thread, so any model memoized before it
    (the cold-start prior served on the first ask) must be invalidated by it."""
    with _fresh_db() as (db, db_path):
        _insert_lap_bucket(db_path, layout_length=5842.0)
        _insert_race_stint(db_path, age=3.0, lap_number=4)
        before = db.lap_sample_generation

        def canonicalize(_row):
            return {
                "circuit": "Paul Ricard",
                "layout": "long_chic",
                "car_id": "ferrari_488_gt3",
                "car_class": "GT3",
                "compound_class": "soft",
            }

        assert db.seed_lap_samples_from_race_stints(canonicalize) == 1
        seeded = db.lap_sample_generation
        assert seeded > before

        # The second, no-op seed inserts nothing and so must NOT invalidate:
        # a needless bump costs a full refit (reads + up to 9 bootstraps).
        assert db.seed_lap_samples_from_race_stints(canonicalize) == 0
        assert db.lap_sample_generation == seeded


def test_seed_from_race_stints():
    with _fresh_db() as (db, db_path):
        # The track's real lap length lives in lap_buckets; the seed must
        # backfill it, or every seeded row is discarded by clean_pooled_laps
        # (tyre-km axis undefined) and the whole migration is inert.
        _insert_lap_bucket(db_path, layout_length=5842.0)
        _insert_race_stint(
            db_path,
            age=3.0,
            lap_time=96.5,
            lap_number=4,
            updated_at=1_700_000_000.0,
            start_fuel=50.0,
            end_fuel=47.5,
        )
        # Legacy pre-timestamp row (updated_at=0) whose frames carry no fuel.
        _insert_race_stint(
            db_path,
            age=4.0,
            lap_time=97.1,
            lap_number=5,
            updated_at=0.0,
            start_fuel=None,
            end_fuel=None,
        )
        _insert_race_stint(db_path, track="skip_me", age=1.0, lap_number=1)
        # Canonicalizable, but no lap_buckets row ever recorded this track's
        # length: unpoolable forever, so the seed must skip it.
        _insert_race_stint(db_path, track="lengthless_track", age=2.0, lap_number=2)

        seen = []

        def canonicalize(row):
            seen.append(row)
            if row["track"] == "skip_me":
                return None  # unmappable alias -> skip the row
            return {
                "circuit": "Paul Ricard",
                "layout": "long_chic",
                "car_id": "ferrari_488_gt3",
                "car_class": "GT3",
                "compound_class": "soft",
            }

        inserted = db.seed_lap_samples_from_race_stints(canonicalize)
        assert inserted == 2
        assert db.count_lap_samples() == 2
        # canonicalize saw every race_stints row, as the documented raw dict.
        assert len(seen) == 4
        assert set(seen[0].keys()) == RAW_STINT_ROW_KEYS

        rows = db.get_track_lap_samples("Paul Ricard", "GT3", False)
        assert [r["provenance"] for r in rows] == ["seeded", "seeded"]
        # race_stints ages are multiplier-scaled and unrecoverable: seeded
        # rows carry tire_multiplier=None (multiplier-1 approximations).
        assert all(r["tire_multiplier"] is None for r in rows)
        # track_length_m backfilled from lap_buckets.layout_length.
        assert all(r["track_length_m"] == 5842.0 for r in rows)
        by_age = {r["tyre_age_laps"]: r for r in rows}
        assert by_age[3.0]["fuel_start_liters"] == 50.0
        assert by_age[3.0]["fuel_end_liters"] == 47.5
        assert by_age[3.0]["recorded_at"] == 1_700_000_000.0
        assert by_age[4.0]["fuel_start_liters"] is None
        assert by_age[4.0]["fuel_end_liters"] is None
        assert by_age[4.0]["recorded_at"] == 0.0  # legacy timestamp kept as-is

        # The seed's entire purpose: seeded rows must survive the estimator's
        # single cleaning funnel (they carry a track length), so the migration
        # actually softens the cold start instead of being silently inert.
        from coaching.degradation_pooling import clean_pooled_laps

        pooled = clean_pooled_laps(rows, compound_class="soft")
        assert pooled.n_laps == 1  # the fuel-carrying row participates
        # ... but they are NOT fully-recorded laps: confidence paths exclude
        # them, and the per-circuit summaries (which rank circuits for the
        # cross-track prior) must not count seeded-only circuits.
        assert clean_pooled_laps(rows, compound_class="soft", exclude_seeded=True).n_laps == 0
        assert db.get_lap_sample_track_summaries("GT3", False) == []

        conn = sqlite3.connect(db_path)
        try:
            raw_rows = conn.execute(
                "SELECT stint_index, track_raw, car_raw, compound_raw,"
                " session_time_s, fuel_multiplier, lap_number"
                " FROM lap_samples ORDER BY id"
            ).fetchall()
        finally:
            conn.close()
        # Stint boundaries were never recorded for race_stints -> stint 0.
        assert all(r[0] == 0 for r in raw_rows)
        assert raw_rows[0][1] == "jt_paul_ricard - long_chic"
        assert raw_rows[0][2] == "ks_ferrari_488_gt3"
        assert raw_rows[0][3] == "Soft"
        assert raw_rows[0][4] is None  # no sim clock for seeded rows
        assert raw_rows[0][5] is None
        assert raw_rows[0][6] == 4

        # Idempotence: the pool is non-empty now, so a second seed no-ops.
        assert db.seed_lap_samples_from_race_stints(canonicalize) == 0
        assert db.count_lap_samples() == 2


def test_seed_noop_when_pool_already_has_live_rows():
    with _fresh_db() as (db, db_path):
        _store_sample(db)
        _insert_race_stint(db_path)
        calls = []

        def canonicalize(row):
            calls.append(row)
            return None

        # Live collection already started: seeding would double-count laps.
        assert db.seed_lap_samples_from_race_stints(canonicalize) == 0
        assert calls == []
        assert db.count_lap_samples() == 1


def test_delete_lap_boundary_also_deletes_matching_samples():
    with _fresh_db() as (db, db_path):
        stint_id = _insert_race_stint(db_path, session_id="sess-del", lap_number=7)
        # Same physical lap as the race_stints row (session/lap/sim/track
        # match) plus an unrelated lap that must survive.
        _store_sample(db, session_id="sess-del", lap_number=7)
        _store_sample(db, session_id="sess-del", lap_number=8, tyre_age_laps=2.0)
        # Prime the reader cache so the delete's cache_clear is observable.
        assert len(db.get_track_lap_samples("Paul Ricard", "GT3", False)) == 2
        db.delete_lap_boundary_by_id(stint_id)
        rows = db.get_track_lap_samples("Paul Ricard", "GT3", False)
        assert len(rows) == 1
        assert db.count_lap_samples() == 1
        conn = sqlite3.connect(db_path)
        try:
            remaining = conn.execute("SELECT lap_number FROM lap_samples").fetchone()
        finally:
            conn.close()
        assert remaining == (8,)


def _backfill(db_path):
    """Re-run the one-shot stint backfill against an existing file.

    A fresh DatabaseManager marks the migration done on an empty table, so the
    marker is cleared first to exercise it against rows already on disk.
    """
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            "DELETE FROM settings WHERE key = 'lap_samples_stint_backfill_v1'"
        )
        cursor = conn.cursor()
        DatabaseManager._instance._backfill_lap_sample_stints(cursor)
        conn.commit()
        return conn.execute(
            "SELECT lap_number, compound_class, stint_index, tyre_age_laps "
            "FROM lap_samples WHERE provenance = 'live' ORDER BY lap_number"
        ).fetchall()
    finally:
        conn.close()


def test_stint_backfill_resegments_legacy_rows():
    """Rows with stint_index stuck at 0 through a compound change and a refuel:
    the compound change re-ages the rubber, and the refuel opens a group but
    leaves tyre life running, because a splash does not fit new tyres."""
    with _fresh_db() as (db, db_path):
        legacy = [
            # lap, compound, broken age, fuel start, fuel end
            (1, "soft", 0.0, 60.0, 57.0),
            (2, "soft", 1.0, 57.0, 54.0),
            (3, "soft", 2.0, 54.0, 51.0),
            (5, "medium", 4.0, 48.0, 45.0),   # tyre change in the box at lap 4
            (6, "medium", 5.0, 45.0, 42.0),
            (7, "medium", 6.0, 42.0, 39.0),
            (9, "medium", 8.0, 70.0, 67.0),   # refuel in the box at lap 8
            (10, "medium", 9.0, 67.0, 64.0),
        ]
        for lap, compound, age, fuel_start, fuel_end in legacy:
            assert _store_sample(
                db,
                stint_index=0,
                lap_number=lap,
                compound_class=compound,
                compound_raw=compound.capitalize(),
                tyre_age_laps=age,
                fuel_start_liters=fuel_start,
                fuel_end_liters=fuel_end,
            ) is True

        rows = _backfill(db_path)

        assert [(lap, stint) for lap, _c, stint, _a in rows] == [
            (1, 0), (2, 0), (3, 0),
            (5, 1), (6, 1), (7, 1),
            (9, 2), (10, 2),
        ]
        # Tyre life restarts at the compound change and RUNS ON through the
        # refuel: laps 9 and 10 are that set's fourth and fifth laps.
        assert [age for _l, _c, _s, age in rows] == [
            0.0, 1.0, 2.0,
            0.0, 1.0, 2.0,
            4.0, 5.0,
        ]


def test_stint_backfill_leaves_seeded_rows_and_is_idempotent():
    """Seeded rows carry no recoverable boundaries, and the marker holds:
    race_stints never recorded stint boundaries, so stint_index 0 is the honest
    answer."""
    with _fresh_db() as (db, db_path):
        assert _store_sample(db, lap_number=1, compound_class="soft") is True
        assert _store_sample(
            db, lap_number=2, compound_class="medium", provenance="seeded"
        ) is True

        _backfill(db_path)
        conn = sqlite3.connect(db_path)
        try:
            seeded = conn.execute(
                "SELECT stint_index, tyre_age_laps FROM lap_samples "
                "WHERE provenance = 'seeded'"
            ).fetchall()
            assert seeded == [(0, 1.0)]
            before = conn.execute(
                "SELECT id, stint_index, tyre_age_laps FROM lap_samples ORDER BY id"
            ).fetchall()
            # Marker written: a second init must not touch the rows again.
            cursor = conn.cursor()
            DatabaseManager._instance._backfill_lap_sample_stints(cursor)
            conn.commit()
            after = conn.execute(
                "SELECT id, stint_index, tyre_age_laps FROM lap_samples ORDER BY id"
            ).fetchall()
            assert before == after
        finally:
            conn.close()
