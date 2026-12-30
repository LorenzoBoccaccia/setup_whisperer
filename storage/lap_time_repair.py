# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""One-shot repair of stored laps: every stored best is one whole lap, and LMU
laps carry their own time.

Pre-fix LMU laps are re-timed from their own frames where possible; samples
whose time cannot be established, and laps not line to line, are removed.
"""

import pickle
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Dict, Optional, Set, Tuple

import ormsgpack

from models.telemetry import TelemetryLap
from models.telemetry.lap_trace import OPENING_TOLERANCE_S

LMU_SIMULATOR = "Le Mans Ultimate"
# From when the LMU connector timed a completed lap by its telemetry lap starts.
LMU_OWN_LAP_TIME_SINCE = datetime(2026, 9, 27, 0, 24, 31, tzinfo=timezone(timedelta(hours=2))).timestamp()
# A stored time closer than this to the established one is left as it is: the
# estimates read off a lap's last frames are good to a few hundredths.
STALE_TOLERANCE_S = 0.1
# How closely the gap between two stint laps' starts must agree with the time
# the first lap's own frames ran for the gap to be trusted as its time.
LAP_START_AGREEMENT_S = 0.5

LapKey = Tuple[str, int]
LapKeys = Set[LapKey]


@dataclass
class RepairTally:
    bucket_laps_dropped: int = 0
    bucket_laps_retimed: int = 0
    buckets_deleted: int = 0
    stint_laps_deleted: int = 0
    stint_laps_retimed: int = 0
    samples_retimed: int = 0
    samples_deleted: int = 0

    @property
    def samples_changed(self) -> bool:
        return self.samples_retimed > 0 or self.samples_deleted > 0


def repair_stored_laps(cursor: sqlite3.Cursor) -> RepairTally:
    tally = RepairTally()
    _repair_lap_buckets(cursor, tally)
    partial = _remove_partial_stint_laps(cursor, tally)
    stint_times = _retime_lmu_stint_laps(cursor, tally)
    _repair_lap_samples(cursor, partial, stint_times, tally)
    return tally


def _recorded_before_fix(simulator: str, recorded_at: Optional[float]) -> bool:
    return simulator == LMU_SIMULATOR and (recorded_at or 0.0) < LMU_OWN_LAP_TIME_SINCE


def _stored_best_time(lap: TelemetryLap, layout_length_m: float, retime: bool) -> Optional[float]:
    """The time a stored best should carry, or None when it is not one whole lap."""
    trace = lap.trace(layout_length_m)
    if trace.line_to_line_shortfall() is not None:
        return None
    if retime and abs(trace.line_time_s - lap.lap_time_seconds) > STALE_TOLERANCE_S:
        return trace.line_time_s
    return lap.lap_time_seconds


def _repair_lap_buckets(cursor: sqlite3.Cursor, tally: RepairTally) -> None:
    rows = cursor.execute(
        "SELECT rowid, simulator, layout_length, payload, player_payload, updated_at FROM lap_buckets"
    ).fetchall()
    for row_id, simulator, layout_length, payload, player_payload, updated_at in rows:
        retime = _recorded_before_fix(simulator, updated_at)
        snapshot = pickle.loads(payload)
        verdicts = [(lap, _stored_best_time(lap, layout_length, retime)) for lap in snapshot.top_laps]
        player_lap = None if player_payload is None else pickle.loads(player_payload)
        player_time = None if player_lap is None else _stored_best_time(player_lap, layout_length, retime)
        if all(time == lap.lap_time_seconds for lap, time in verdicts) and (
            player_lap is None or player_time == player_lap.lap_time_seconds
        ):
            continue
        tally.bucket_laps_dropped += sum(1 for _, time in verdicts if time is None)
        tally.bucket_laps_retimed += sum(1 for lap, time in verdicts if time is not None and time != lap.lap_time_seconds)
        for lap, time in verdicts:
            if time is not None:
                lap.lap_time_seconds = time
        snapshot.top_laps = sorted((lap for lap, time in verdicts if time is not None), key=lambda lap: lap.lap_time_seconds)
        if not snapshot.top_laps:
            cursor.execute("DELETE FROM lap_buckets WHERE rowid = ?", (row_id,))
            tally.buckets_deleted += 1
            continue
        if player_time is not None:
            player_lap.lap_time_seconds = player_time
        cursor.execute(
            "UPDATE lap_buckets SET payload = ?, player_payload = ? WHERE rowid = ?",
            (pickle.dumps(snapshot), None if player_time is None else pickle.dumps(player_lap), row_id),
        )


def _remove_partial_stint_laps(cursor: sqlite3.Cursor, tally: RepairTally) -> LapKeys:
    """Remove stint laps whose first frame came well after the lap began; return them by lap."""
    partial: LapKeys = set()
    for row_id, session_id, lap_number, start_frame in cursor.execute(
        "SELECT id, session_id, lap_number, start_frame FROM race_stints"
    ).fetchall():
        if ormsgpack.unpackb(start_frame)["time_from_lap_start_ms"] / 1000.0 > OPENING_TOLERANCE_S:
            cursor.execute("DELETE FROM race_stints WHERE id = ?", (row_id,))
            partial.add((session_id, lap_number))
            tally.stint_laps_deleted += 1
    return partial


def _retime_lmu_stint_laps(cursor: sqlite3.Cursor, tally: RepairTally) -> Dict[LapKey, float]:
    """Give every pre-fix LMU stint lap its own time; return those times by lap.

    Uses the gap to the next lap's start when it agrees with the lap's own
    frames, otherwise the last frame's time.
    """
    rows = cursor.execute(
        "SELECT id, session_id, lap_number, lap_time, start_frame, end_frame, updated_at "
        "FROM race_stints WHERE simulator = ?",
        (LMU_SIMULATOR,),
    ).fetchall()
    starts: Dict[LapKey, float] = {}
    last_frame_times: Dict[LapKey, float] = {}
    for _, session_id, lap_number, _, start_frame, end_frame, _ in rows:
        start = ormsgpack.unpackb(start_frame)
        starts[(session_id, lap_number)] = start["session_time_s"] - start["time_from_lap_start_ms"] / 1000.0
        last_frame_times[(session_id, lap_number)] = ormsgpack.unpackb(end_frame)["time_from_lap_start_ms"] / 1000.0

    times: Dict[LapKey, float] = {}
    for row_id, session_id, lap_number, lap_time, _, _, updated_at in rows:
        if not _recorded_before_fix(LMU_SIMULATOR, updated_at):
            continue
        key = (session_id, lap_number)
        own_time = last_frame_times[key]
        next_start = starts.get((session_id, lap_number + 1))
        start_gap = None if next_start is None else next_start - starts[key]
        time = start_gap if start_gap is not None and abs(start_gap - own_time) <= LAP_START_AGREEMENT_S else own_time
        times[key] = time
        if abs(time - lap_time) > STALE_TOLERANCE_S:
            cursor.execute("UPDATE race_stints SET lap_time = ? WHERE id = ?", (time, row_id))
            tally.stint_laps_retimed += 1
    return times


def _repair_lap_samples(
    cursor: sqlite3.Cursor, partial: LapKeys, stint_times: Dict[LapKey, float], tally: RepairTally
) -> None:
    """Remove samples of partial stint laps, and retime or remove pre-fix LMU samples.

    A sample's time comes from its stint lap, or from the session clock gap to
    the next lap when that agrees with either stored time.
    """
    for row_id, session_id, lap_number in cursor.execute("SELECT id, session_id, lap_number FROM lap_samples").fetchall():
        if (session_id, lap_number) in partial:
            cursor.execute("DELETE FROM lap_samples WHERE id = ?", (row_id,))
            tally.samples_deleted += 1

    rows = cursor.execute(
        "SELECT id, session_id, lap_number, lap_time_seconds, session_time_s, recorded_at "
        "FROM lap_samples WHERE simulator = ?",
        (LMU_SIMULATOR,),
    ).fetchall()
    by_lap = {(session_id, lap_number): (lap_time, session_time) for _, session_id, lap_number, lap_time, session_time, _ in rows}

    for row_id, session_id, lap_number, lap_time, session_time, recorded_at in rows:
        if not _recorded_before_fix(LMU_SIMULATOR, recorded_at):
            continue
        time = stint_times.get((session_id, lap_number))
        following = by_lap.get((session_id, lap_number + 1))
        if time is None and following is not None and session_time is not None and following[1] is not None:
            clock_gap = following[1] - session_time
            if abs(clock_gap - lap_time) <= STALE_TOLERANCE_S or abs(clock_gap - following[0]) <= STALE_TOLERANCE_S:
                time = clock_gap
        if time is None:
            cursor.execute("DELETE FROM lap_samples WHERE id = ?", (row_id,))
            tally.samples_deleted += 1
        elif abs(time - lap_time) > STALE_TOLERANCE_S:
            cursor.execute("UPDATE lap_samples SET lap_time_seconds = ? WHERE id = ?", (time, row_id))
            tally.samples_retimed += 1
