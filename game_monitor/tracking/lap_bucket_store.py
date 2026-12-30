# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

import logging
import math
import pickle
import threading
import time
import sqlite3
import argparse
import json
from typing import Dict, List, Optional, Tuple, Union

from storage.database import DatabaseManager
from models.telemetry import PlayerTelemetryLap, TelemetryLap
from models.tracking import LapBucketKey, LapBucketSnapshot

LapTelemetry = Union[TelemetryLap, PlayerTelemetryLap]

logger = logging.getLogger(__name__)


__all__ = ["LapBucketStore", "LapBucketKey", "LapBucketSnapshot", "format_lap_time"]


class LapBucketStore:
    """
    Maintains the N fastest valid laps per condition bucket.
    """

    def __init__(self, top_n: int = 1, persist: bool = True):
        self.top_n = top_n
        # Only buckets a reader has asked for are kept in memory; laps for other
        # buckets are persisted only.
        self._buckets: Dict[tuple[LapBucketKey, bool], LapBucketSnapshot] = {}
        # Each car's best stored lap time per (conditions, player-or-not), read
        # from the DB on first use; gates every store.
        self._stored_best_times: Dict[Tuple[tuple, bool], Dict[str, float]] = {}
        self._db = DatabaseManager.get_instance() if persist else None
        # Guards the cache dicts; DB reads run outside it so the connector
        # never waits behind one.
        self._lock = threading.RLock()

    def store_completed_lap(self, key: LapBucketKey, lap: LapTelemetry) -> LapTelemetry:
        if not isinstance(lap, (TelemetryLap, PlayerTelemetryLap)):
            raise TypeError("lap must be a TelemetryLap or PlayerTelemetryLap")
        stored_best = self._stored_best_time(key, is_player=bool(lap.is_player))
        with self._lock:
            self._store_lap_if_valid(key, lap, stored_best)
        return lap

    def get_snapshot(self, key: LapBucketKey) -> Optional[LapBucketSnapshot]:
        """The bucket's fastest usable lap, read from the DB on first use."""
        with self._lock:
            unread = [
                is_player
                for is_player in (True, False)
                if self._bucket_cache_key(key, is_player) not in self._buckets
            ]
        read = {is_player: self._read_usable_snapshot(key, is_player) for is_player in unread}
        with self._lock:
            for is_player, snapshot in read.items():
                if snapshot is not None:
                    self._buckets.setdefault(self._bucket_cache_key(key, is_player), snapshot)
            return self._select_snapshot(key)

    def clear_cache(self) -> None:
        with self._lock:
            self._buckets.clear()
            self._stored_best_times.clear()

    def _extract_tyre_compound(self, lap: LapTelemetry) -> str:
        if not lap.frames:
            raise ValueError(f"Lap {lap.lap_number} has no frames for tyre compound extraction")
        first_frame = lap.frames[0]
        wheel_compounds = getattr(first_frame, "wheel_compounds", None)
        if not wheel_compounds:
            raise ValueError(f"Lap {lap.lap_number} has no wheel compound data")
        if len(wheel_compounds) != 4:
            raise ValueError(
                f"Lap {lap.lap_number} wheel compound data expected 4 entries, got {len(wheel_compounds)}"
            )

        compounds = []
        for wheel in wheel_compounds:
            compound = getattr(wheel, "tyre_compound", None)
            if not compound:
                raise ValueError(f"Lap {lap.lap_number} has wheel compound without tyre_compound")
            compounds.append(compound)

        compound_map = {
            "fl": compounds[0],
            "fr": compounds[1],
            "rl": compounds[2],
            "rr": compounds[3],
        }
        return json.dumps(compound_map, sort_keys=True)

    def _store_lap_if_valid(self, key: LapBucketKey, lap: LapTelemetry, stored_best: Optional[float]):
        if key.car == "Unknown":
            logger.warning(
                "LapBucketStore: Skipping lap %s for %s: unknown car mapping",
                lap.lap_number,
                key,
            )
            return
        if lap.lap_time_seconds < 30.0:
            logger.warning(
                "LapBucketStore: Discarding impossibly fast lap %s for %s | time=%.3fs (likely glitch)",
                lap.lap_number,
                key.car,
                lap.lap_time_seconds,
            )
            return

        if not lap.is_valid:
            logger.info(
                "Discarding invalid lap %s for %s | time=%.3fs | frames=%s",
                lap.lap_number,
                key,
                lap.lap_time_seconds,
                len(lap.frames),
            )
            return
        bucket_is_player = bool(lap.is_player)
        if stored_best is not None and stored_best <= lap.lap_time_seconds:
            logger.info(
                "LapBucketStore: Skipping lap %s for %s: stored best %.3fs is faster/equal to %.3fs.",
                lap.lap_number,
                key.car,
                stored_best,
                lap.lap_time_seconds,
            )
            return
        player_payload = None
        if bucket_is_player:
            try:
                player_payload = pickle.dumps(lap)
            except Exception as e:
                logger.error("Failed to serialize player lap payload: %s", e)
                raise
        compound = self._extract_tyre_compound(lap)
        if compound != key.tyre_compound:
            raise ValueError(
                "Lap tyre compound mismatch for bucket "
                f"(key={key.tyre_compound}, lap={compound}, lap_number={lap.lap_number})"
            )

        lap_to_store = lap

        logger.info(
            "LapBucketStore: Accepting lap %s for %s | time=%.3fs | frames=%s. Persisting to DB...",
            lap_to_store.lap_number,
            key.car,
            lap_to_store.lap_time_seconds,
            len(lap_to_store.frames),
        )
        snapshot = self._buckets.get(self._bucket_cache_key(key, bucket_is_player)) or LapBucketSnapshot(
            key=key, tyre_compound=compound
        )
        if snapshot.tyre_compound != compound:
            raise ValueError(
                "Lap bucket snapshot compound mismatch "
                f"(snapshot={snapshot.tyre_compound}, lap={compound})"
            )
        snapshot.top_laps = self._insert_and_trim(snapshot.top_laps, lap_to_store)
        snapshot.updated_at = time.time()
        if self._db:
            self._persist_bucket(snapshot, player_payload, bucket_is_player)
        self._record_best_time(key, lap.lap_time_seconds, is_player=bucket_is_player)

    def _insert_and_trim(self, laps: List[LapTelemetry], lap: LapTelemetry) -> List[LapTelemetry]:
        laps = laps + [lap]
        laps.sort(key=lambda l: l.lap_time_seconds)
        return laps[: self.top_n]

    def _persist_bucket(
        self,
        snapshot: LapBucketSnapshot,
        player_payload: Optional[bytes],
        is_player_lap: bool,
    ):
        self._db.store_lap_bucket(
            simulator=snapshot.key.simulator,
            track=snapshot.key.track,
            layout_length=snapshot.key.layout_length_m,
            car=snapshot.key.car,
            wetness=snapshot.key.wetness_bucket,
            temperature=snapshot.key.temperature_bucket,
            tyre_compound=snapshot.key.tyre_compound,
            payload=pickle.dumps(snapshot),
            updated_at=snapshot.updated_at,
            player_payload=player_payload,
            is_player_lap=is_player_lap,
        )
        logger.info(
            "LapBucketStore: Successfully persisted bucket for %s (lap time %.3fs)",
            snapshot.key.car,
            snapshot.top_laps[0].lap_time_seconds,
        )

    def _is_snapshot_usable(self, key: LapBucketKey, snapshot: LapBucketSnapshot) -> bool:
        if not snapshot.top_laps:
            logger.info("LapBucketStore: ignoring empty bucket %s", key)
            return False
        if snapshot.key != key:
            raise ValueError(f"LapBucketStore: snapshot key mismatch (snapshot={snapshot.key}, expected={key})")
        if snapshot.tyre_compound != key.tyre_compound:
            raise ValueError(
                "LapBucketStore: snapshot tyre_compound mismatch "
                f"(snapshot={snapshot.tyre_compound}, expected={key.tyre_compound})"
            )
        lap = snapshot.top_laps[0]
        if not hasattr(lap, "frames") or not lap.frames:
            logger.info("LapBucketStore: ignoring bucket %s due to missing lap frames", key)
            return False

        # Same predicate the best-time gate uses, so a non-reference lap cannot
        # gate out good laps via the cached best.
        shortfall = lap.reference_shortfall(key.layout_length_m)
        if shortfall is not None:
            logger.warning("LapBucketStore: ignoring bucket %s: %s", key, shortfall)
            return False

        expected_segments = max(1, int(math.ceil(key.layout_length_m / 10.0)))
        min_samples = max(10, int(expected_segments * 0.8))
        if len(lap.frames) < min_samples:
            logger.info(
                "LapBucketStore: ignoring bucket %s due to too few frames (%s/%s)",
                key,
                len(lap.frames),
                min_samples,
            )
            return False
        return True

    def _bucket_cache_key(self, key: LapBucketKey, is_player: bool) -> tuple[LapBucketKey, bool]:
        return (key, bool(is_player))

    def _read_usable_snapshot(self, key: LapBucketKey, is_player: bool) -> Optional[LapBucketSnapshot]:
        if not self._db:
            return None
        snapshot = self._db.load_lap_bucket(
            simulator=key.simulator,
            track=key.track,
            layout_length=key.layout_length_m,
            car=key.car,
            wetness=key.wetness_bucket,
            temperature=key.temperature_bucket,
            tyre_compound=key.tyre_compound,
            is_player_lap=is_player,
        )
        if not snapshot:
            return None
        snapshot.top_laps = snapshot.top_laps[:self.top_n]
        return snapshot if self._is_snapshot_usable(key, snapshot) else None

    def _select_snapshot(self, key: LapBucketKey) -> Optional[LapBucketSnapshot]:
        player_snapshot = self._buckets.get(self._bucket_cache_key(key, True))
        non_player_snapshot = self._buckets.get(self._bucket_cache_key(key, False))
        return self._pick_fastest_snapshot(key, player_snapshot, non_player_snapshot)

    def _pick_fastest_snapshot(
        self,
        key: LapBucketKey,
        *snapshots: Optional[LapBucketSnapshot],
    ) -> Optional[LapBucketSnapshot]:
        candidates = [s for s in snapshots if s is not None]
        if not candidates:
            return None
        for snapshot in candidates:
            if not snapshot.top_laps:
                raise ValueError(f"LapBucketStore: snapshot missing top_laps for {key}")
        return min(candidates, key=lambda s: s.top_laps[0].lap_time_seconds)

    @staticmethod
    def _conditions(key: LapBucketKey) -> tuple:
        return (
            key.simulator,
            key.track,
            key.layout_length_m,
            key.wetness_bucket,
            key.temperature_bucket,
            key.tyre_compound,
        )

    def _stored_best_time(self, key: LapBucketKey, *, is_player: bool) -> Optional[float]:
        """The car's best stored lap time in the key's conditions, read from the DB on first use."""
        times_key = (self._conditions(key), is_player)
        with self._lock:
            times = self._stored_best_times.get(times_key)
        if times is None:
            times = self._read_best_times(key, is_player)
            with self._lock:
                times = self._stored_best_times.setdefault(times_key, times)
        return times.get(key.car)

    def _read_best_times(self, key: LapBucketKey, is_player: bool) -> Dict[str, float]:
        if not self._db:
            return {}
        return self._db.get_lap_bucket_best_times(
            simulator=key.simulator,
            track=key.track,
            layout_length=key.layout_length_m,
            wetness=key.wetness_bucket,
            temperature=key.temperature_bucket,
            tyre_compound=key.tyre_compound,
            is_player_lap=is_player,
        )

    def _record_best_time(self, key: LapBucketKey, lap_time_seconds: float, *, is_player: bool) -> None:
        car_times = self._stored_best_times.setdefault((self._conditions(key), is_player), {})
        current = car_times.get(key.car)
        if current is None or lap_time_seconds < current:
            car_times[key.car] = lap_time_seconds


def format_lap_time(seconds: float) -> str:
    minutes = int(seconds // 60)
    rem_seconds = seconds % 60
    return f"{minutes}:{rem_seconds:06.3f}"


if __name__ == "__main__":
    import os

    parser = argparse.ArgumentParser(description="Manage lap buckets in the database.")
    parser.add_argument("--delete", help="Delete the bucket with the specified ID (rowid)", type=int)
    args = parser.parse_args()

    db_path = "records.db"
    if not os.path.exists(db_path):
        print(f"Database {db_path} not found.")
        exit(1)

    print(f"Reading from {db_path}...")
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    
    c.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='lap_buckets'")
    if not c.fetchone():
        raise RuntimeError("Table 'lap_buckets' does not exist in the database.")

    c.execute(
        "SELECT rowid, simulator, track, layout_length, car, wetness, temperature, tyre_compound, is_player_lap, payload, updated_at "
        "FROM lap_buckets"
    )
    rows = c.fetchall()

    if not rows:
        print("No buckets found in 'lap_buckets' table.")
        conn.close()
        exit(0)

    if args.delete:
        target_id = args.delete

        id_exists = False
        for row in rows:
            if row[0] == target_id:
                id_exists = True
                print(f"Deleting bucket with ID: {target_id} ({row[1]} | {row[2]} | {row[4]})")
                break

        if not id_exists:
            print(f"No bucket found with ID: {target_id}")
            conn.close()
            exit(1)

        try:
            c.execute("DELETE FROM lap_buckets WHERE rowid = ?", (target_id,))
            conn.commit()
            print(f"Successfully deleted bucket {target_id}.")
        except sqlite3.Error as e:
            print(f"Error deleting bucket: {e}")

        conn.close()
        exit(0)

    print(f"Found {len(rows)} buckets.")
    print("-" * 125)
    header = (
        f"{'ID':<4} | {'Simulator':<20} | {'Track':<25} | {'Car':<25} | {'Wet':<3} | "
        f"{'Tmp':<3} | {'Compound':<10} | {'Player':<6} | {'Laps':<4} | {'Best Time':<10} | {'Frames'}"
    )
    print(header)
    print("-" * 125)

    for row in rows:
        rowid, sim, track, length, car, wetness, temp, compound, is_player_lap, payload, updated_at = row

        snapshot: LapBucketSnapshot = pickle.loads(payload)
        num_laps = len(snapshot.top_laps)
        best_time = "-"
        frames = "-"

        if num_laps > 0:
            best_lap: LapTelemetry = snapshot.top_laps[0]
            best_time = format_lap_time(best_lap.lap_time_seconds)
            if not hasattr(best_lap, "frames"):
                raise AttributeError("TelemetryLap missing frames for lap bucket display")
            frames = str(len(best_lap.frames))

        print(
            f"{rowid:<4} | {sim:<20} | {track:<25} | {car:<25} | {wetness:<3} | {temp:<3} | "
            f"{str(compound):<10} | {str(is_player_lap):<6} | {num_laps:<4} | {best_time:<10} | {frames}"
        )

    conn.close()
