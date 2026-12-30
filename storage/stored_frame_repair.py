# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""One-shot rewrites of values stored in lap frames that a connector published wrong.

Each rewrite names the simulators and per-field transforms from stored values
to the current connector output, reaching laps in `lap_buckets` and race_stints
frames.
"""

import dataclasses
import operator
import pickle
import sqlite3
from typing import Any, Callable, Dict, List, Mapping, Tuple

import ormsgpack

from models.telemetry import LapFrames, TelemetryLap
from models.telemetry.kunos import clutch_from_kunos, gear_from_kunos

FieldRewrites = Mapping[str, Callable[[Any], Any]]


@dataclasses.dataclass(frozen=True)
class FrameRewrite:
    """A rewrite that runs once per database, recorded under `setting`."""

    setting: str
    simulators: Tuple[str, ...]
    fields: FieldRewrites


FRAME_REWRITES = (
    # BeamNG's world is right-handed with z up; the shared frame is y-up, so
    # the mirroring swap is undone by negating z on position, velocity and
    # heading.
    FrameRewrite(
        setting="beamng_laps_unmirrored_v1",
        simulators=("BeamNG.drive",),
        fields={"position_z": operator.neg, "velocity_z": operator.neg, "heading_z": operator.neg},
    ),
    # AC and ACC pages count reverse as 0 and neutral as 1; the model uses -1 and 0.
    FrameRewrite(
        setting="kunos_gears_renumbered_v1",
        simulators=("Assetto Corsa", "Assetto Corsa Competizione"),
        fields={"gear": gear_from_kunos},
    ),
    # Kunos clutch reads 1 with the pedal up; the model stores pedal travel.
    FrameRewrite(
        setting="kunos_clutch_as_pedal_v1",
        simulators=("Assetto Corsa", "Assetto Corsa Competizione"),
        fields={"clutch": clutch_from_kunos},
    ),
)


def rewrite_stored_frames(cursor: sqlite3.Cursor, rewrite: FrameRewrite) -> int:
    """Apply one rewrite to every stored frame of its simulators; return how many rows changed."""
    placeholders = ", ".join("?" for _ in rewrite.simulators)
    rows = 0
    for row_id, payload, player_payload in cursor.execute(
        f"SELECT rowid, payload, player_payload FROM lap_buckets WHERE simulator IN ({placeholders})",
        rewrite.simulators,
    ).fetchall():
        snapshot = pickle.loads(payload)
        snapshot_changed = _rewrite_laps(snapshot.top_laps, rewrite.fields)
        player_laps = [] if player_payload is None else [pickle.loads(player_payload)]
        player_changed = _rewrite_laps(player_laps, rewrite.fields)
        if not (snapshot_changed or player_changed):
            continue
        cursor.execute(
            "UPDATE lap_buckets SET payload = ?, player_payload = ? WHERE rowid = ?",
            (
                pickle.dumps(snapshot) if snapshot_changed else payload,
                pickle.dumps(player_laps[0]) if player_changed else player_payload,
                row_id,
            ),
        )
        rows += 1
    for row_id, start_frame, end_frame in cursor.execute(
        f"SELECT id, start_frame, end_frame FROM race_stints WHERE simulator IN ({placeholders})",
        rewrite.simulators,
    ).fetchall():
        cursor.execute(
            "UPDATE race_stints SET start_frame = ?, end_frame = ? WHERE id = ?",
            (_rewritten_blob(start_frame, rewrite.fields), _rewritten_blob(end_frame, rewrite.fields), row_id),
        )
        rows += 1
    return rows


def _rewritten(read: Callable[[str], Any], fields: FieldRewrites) -> Dict[str, Any]:
    """The new value of every field the frame holds a value for."""
    values = {name: read(name) for name in fields}
    return {name: fields[name](value) for name, value in values.items() if value is not None}


def _rewrite_laps(laps: List[TelemetryLap], fields: FieldRewrites) -> bool:
    """Rewrite the laps whose frames have any of the fields; say whether there were any."""
    touched = [
        lap for lap in laps if any(field.name in fields for field in dataclasses.fields(lap.frame_type))
    ]
    for lap in touched:
        _rewrite_lap(lap, fields)
    return bool(touched)


def _rewrite_lap(lap: TelemetryLap, fields: FieldRewrites) -> None:
    lap.frames = LapFrames.of(
        lap.frame_type,
        (
            dataclasses.replace(frame, **_rewritten(lambda name: getattr(frame, name, None), fields))
            for frame in lap.frames
        ),
    )


def _rewritten_blob(blob: bytes, fields: FieldRewrites) -> bytes:
    frame = ormsgpack.unpackb(blob)
    return ormsgpack.packb({**frame, **_rewritten(frame.get, fields)})
