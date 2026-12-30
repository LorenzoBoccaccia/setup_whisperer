# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""The player's laps, written out whole for analysis away from the sim.

A recording keeps every numeric channel the frames carry, at every frame.
Always kept per conditions are the last lap and the fastest, replacing files
rather than adding; `keep_every_lap` keeps every lap besides.
"""

from __future__ import annotations

import json
import logging
import math
import re
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from models.core.game_quirks import GameContext
from models.session import TelemetrySession
from models.telemetry import PlayerTelemetryLap
from utils.background_worker import BackgroundWorker

logger = logging.getLogger(__name__)

LAST_LAP_FILE = "last.parquet"
FASTEST_LAP_FILE = "fastest.parquet"

# How long the laps still queued at shutdown are given to be written.
_STOP_TIMEOUT_S = 10.0

# The Parquet schema metadata key the recording's metadata is stored under.
_METADATA = "metadata"
# A per-wheel channel is a column per wheel in the file: `wheels.<channel>.<wheel>`.
_PER_WHEEL = re.compile(r"^(wheels\.[^.]+)\.(\d+)$")
_UNSAFE_IN_A_FILE_NAME = re.compile(r"[^A-Za-z0-9._-]+")

# Channels written as float64: the clocks and the car's place on the track,
# whose magnitudes would lose the millisecond and the centimetre at float32.
# Every other channel sits well within float32's 7 digits.
_FLOAT64_CHANNELS = frozenset(
    {
        "time_from_lap_start_ms",
        "session_time_s",
        "session_time_remaining_s",
        "lap_progress",
        "lap_distance_meters",
        "position_x",
        "position_y",
        "position_z",
    }
)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _file_name_part(value: str) -> str:
    return _UNSAFE_IN_A_FILE_NAME.sub("_", value).strip("._") or "unknown"


@dataclass(frozen=True)
class LapRecording:
    """One recorded lap: what it was driven in, and a column per numeric channel.

    A column holds the channel's value at every frame, NaN where the frame had
    none; a per-wheel channel is `wheels.<channel>` with a column per wheel.
    """

    metadata: Mapping[str, Any]
    columns: Mapping[str, np.ndarray]

    def write(self, path: Path) -> None:
        """Write to `path` as Parquet, which holds the whole lap or does not exist."""
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".part")
        table = pa.table(
            {
                name: pa.array(values if name in _FLOAT64_CHANNELS else values.astype(np.float32))
                for name, values in _flat_columns(self.columns).items()
            }
        ).replace_schema_metadata({_METADATA: json.dumps(self.metadata)})
        pq.write_table(
            table,
            partial,
            compression="zstd",
            use_dictionary=False,
            use_byte_stream_split=[field.name for field in table.schema if pa.types.is_floating(field.type)],
        )
        partial.replace(path)

    @classmethod
    def read(cls, path: Path) -> "LapRecording":
        if path.suffix == ".npz":
            return cls._read_npz(path)
        table = pq.read_table(path)
        flat = {name: table.column(name).to_numpy() for name in table.column_names}
        return cls(metadata=_parquet_metadata(table.schema), columns=_nested_columns(flat))

    @staticmethod
    def read_metadata(path: Path) -> Mapping[str, Any]:
        """The metadata of a Parquet recording, without reading its frames."""
        return _parquet_metadata(pq.read_schema(path))

    @classmethod
    def _read_npz(cls, path: Path) -> "LapRecording":
        """Read a legacy .npz recording."""
        with np.load(path) as stored:
            columns = {name: stored[name] for name in stored.files if name != _METADATA}
            metadata = json.loads(stored[_METADATA].item())
        return cls(metadata=metadata, columns=columns)


def _flat_columns(columns: Mapping[str, np.ndarray]) -> Dict[str, np.ndarray]:
    flat: Dict[str, np.ndarray] = {}
    for name, values in columns.items():
        if values.ndim == 2:
            for wheel in range(values.shape[1]):
                flat[f"{name}.{wheel}"] = values[:, wheel]
        else:
            flat[name] = values
    return flat


def _nested_columns(flat: Mapping[str, np.ndarray]) -> Dict[str, np.ndarray]:
    columns: Dict[str, np.ndarray] = {}
    wheels: Dict[str, Dict[int, np.ndarray]] = {}
    for name, values in flat.items():
        per_wheel = _PER_WHEEL.match(name)
        if per_wheel is None:
            columns[name] = values
        else:
            wheels.setdefault(per_wheel.group(1), {})[int(per_wheel.group(2))] = values
    for name, by_wheel in wheels.items():
        columns[name] = np.column_stack([by_wheel[wheel] for wheel in sorted(by_wheel)])
    return columns


def _parquet_metadata(schema: pa.Schema) -> Mapping[str, Any]:
    return json.loads(schema.metadata[_METADATA.encode()])


def _metadata(
    lap: PlayerTelemetryLap, session: TelemetrySession, game: GameContext, recorded_at: datetime
) -> Dict[str, Any]:
    return {
        "format": "setup_whisperer.lap_recording",
        "version": 2,
        "recorded_at": recorded_at.isoformat(),
        "game": {
            "name": game.game_name,
            "connector": game.connector,
            "quirks": {quirk.code: quirk.description for quirk in game.quirks},
        },
        "session": {
            "id": str(session.session_id),
            "status": session.status.name,
            "track": session.track_name,
            "track_length_m": session.track_length_meters,
            "wetness_bucket": session.track_wetness_bucket,
            "wetness_percent": session.track_wetness_percent,
            "temperature_bucket": session.track_temp_bucket,
        },
        "car": {
            "name": lap.car_name,
            "class": session.player_car_class,
            "compound": session.player_compound,
        },
        "lap": {
            "id": str(lap.lap_uuid),
            "number": lap.lap_number,
            "time_s": lap.lap_time_seconds,
            "is_valid": lap.is_valid,
            "is_racing_valid": lap.is_racing_valid,
            "is_complete": lap.is_complete,
            "is_full_coverage": lap.is_full_coverage,
            "validation_cause": lap.validation_cause,
            "frame_count": len(lap.frames),
            "pit_stop_count": lap.pit_stop_count,
            "segment_count": lap.segment_count,
            "missing_segment_count": len(lap.missing_segments),
            "flags": {
                "game_invalid": lap.has_game_invalid_flag,
                "flag": lap.has_flag,
                "pit": lap.has_pit,
                "jitter": lap.has_jitter,
                "teleport": lap.has_teleport,
                "out_of_track": lap.has_out_of_track,
                "impossible_avg_speed": lap.has_impossible_avg_speed,
                "time_frame_mismatch": lap.has_time_frame_mismatch,
                "frame_gap": lap.has_frame_gap,
            },
        },
    }


def conditions_directory(directory: Path, game: GameContext, session: TelemetrySession, car_name: str) -> Path:
    """Where the laps of one game, track layout, car and weather bucket are kept.

    The track name already carries the layout in every connector; its length
    tells apart the layouts a sim reports under one name, as the lap buckets do.
    """
    return (
        directory
        / _file_name_part(game.game_name)
        / f"{_file_name_part(session.track_name)}-{round(session.track_length_meters)}m"
        / _file_name_part(car_name)
        / f"wet{session.track_wetness_bucket}-temp{session.track_temp_bucket}"
    )


@dataclass(frozen=True)
class _CompletedLap:
    lap: PlayerTelemetryLap
    metadata: Dict[str, Any]
    directory: Path
    # Where the lap goes whatever came before it: its own file, and the last.
    paths: List[Path]
    # The lap's time when it may replace the fastest, None when it may not.
    fastest_candidate_s: Optional[float]


class LapRecordings:
    """Writes the laps it is handed, on a thread of its own.

    Files land in `<directory>/<game>/<track>-<length>m/<car>/wet<bucket>-temp<bucket>/`:
    `last.parquet` (last timed line-to-line lap, valid or not), `fastest.parquet`
    (quickest valid), and with `keep_every_lap` every lap besides, named by time.
    """

    def __init__(
        self, directory: Path, *, keep_every_lap: bool = False, clock: Callable[[], datetime] = _utc_now
    ) -> None:
        self._directory = directory
        self._keep_every_lap = keep_every_lap
        self._clock = clock
        # Owned by the writer thread: the fastest time kept in each conditions
        # directory, read off its file the first time a lap there may beat it.
        self._fastest_s: Dict[Path, float] = {}
        self._writer: BackgroundWorker[_CompletedLap, None] = BackgroundWorker(self._write, name="lap-recordings")
        self._writer.start()

    def record(self, lap: PlayerTelemetryLap, session: TelemetrySession, game: GameContext) -> None:
        """Queue a completed lap. The session, game and judgement are read now; the frames when the lap is written."""
        recorded_at = self._clock()
        directory = conditions_directory(self._directory, game, session, lap.car_name)
        paths = []
        if self._keep_every_lap:
            paths.append(directory / f"{recorded_at:%Y%m%d-%H%M%S}-lap{lap.lap_number:03d}-{lap.lap_uuid.hex[:8]}.parquet")
        is_whole = lap.is_complete and lap.is_full_coverage
        if is_whole:
            paths.append(directory / LAST_LAP_FILE)
        if not paths:
            return
        is_candidate = (
            is_whole and lap.is_valid and math.isfinite(lap.lap_time_seconds) and lap.lap_time_seconds > 0
        )
        self._writer.submit(
            _CompletedLap(
                lap=lap,
                metadata=_metadata(lap, session, game, recorded_at),
                directory=directory,
                paths=paths,
                fastest_candidate_s=lap.lap_time_seconds if is_candidate else None,
            )
        )

    def stop(self) -> None:
        """Take no more laps, and wait for the queued ones to be written."""
        self._writer.stop(timeout=_STOP_TIMEOUT_S)

    def _write(self, completed: _CompletedLap) -> None:
        lap = completed.lap
        paths = list(completed.paths)
        lap_time_s = completed.fastest_candidate_s
        if lap_time_s is not None and lap_time_s < self._fastest_time_s(completed.directory):
            paths.append(completed.directory / FASTEST_LAP_FILE)
            self._fastest_s[completed.directory] = lap_time_s

        first, *copies = paths
        LapRecording(metadata=completed.metadata, columns=lap.frame_columns()).write(first)
        # The same lap, already encoded: copy the bytes rather than encode it again.
        for path in copies:
            partial = path.with_name(path.name + ".part")
            shutil.copyfile(first, partial)
            partial.replace(path)
        logger.info(
            "Recorded lap %s of %s to %s",
            lap.lap_number,
            lap.car_name,
            ", ".join(str(path) for path in paths),
        )

    def _fastest_time_s(self, directory: Path) -> float:
        if directory not in self._fastest_s:
            self._fastest_s[directory] = _stored_lap_time_s(directory / FASTEST_LAP_FILE)
        return self._fastest_s[directory]


def _stored_lap_time_s(path: Path) -> float:
    """The time of the lap kept at `path`; infinite when there is none to beat."""
    if not path.exists():
        return math.inf
    try:
        return float(LapRecording.read_metadata(path)["lap"]["time_s"])
    except (OSError, pa.ArrowException, KeyError, TypeError, ValueError):
        # A file this version cannot read cannot be compared against either;
        # the next fastest lap takes its place rather than never landing.
        logger.warning("Fastest lap at %s is unreadable; the next valid lap replaces it", path, exc_info=True)
        return math.inf
