# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations
from typing import Any, Dict, Optional, TYPE_CHECKING
import dataclasses
import logging

from storage.database import DatabaseManager
from models.session import TelemetrySession
from models.telemetry import (
    PlayerTelemetry,
    PlayerTelemetryLap,
    REFUEL_DETECTION_LITERS,
)
from models.track import SegmentedTrack, SectorBenchmark
from coaching.coach_base import ICoachBase, CoachLapSnapshot
from coaching.canonical import canonical_car, canonical_track, compound_class
from models.events import TyreChangeInfo
from utils.background_worker import BackgroundWorker

if TYPE_CHECKING:
    from game_monitor.tracking.driver_registry import DriverRegistry

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class _LapSample:
    """What one lap's lap_samples row is made of, as it stood when the lap completed."""

    session_info: TelemetrySession
    session_id: str
    stint_index: int
    lap_telemetry: PlayerTelemetryLap
    start_frame: PlayerTelemetry
    end_frame: PlayerTelemetry
    tyre_compound: str
    stint_age_laps: float
    wetness_bucket: int
    temperature_bucket: int
    car_raw: str
    tire_multiplier: float
    fuel_multiplier: float


@dataclasses.dataclass(frozen=True)
class _StoredLap:
    """One completed lap's two rows: the pooled-model sample, then the race_stints boundary.

    lap_samples records more than race_stints (invalid laps and fuel-less laps
    still keep the estimator's N alive). The sample is written first and swallows
    its own failures, so neither row's failure can cost the other.
    """

    sample: _LapSample
    boundary: Dict[str, Any]


def _store_lap_sample(sample: _LapSample) -> None:
    """Append the lap to lap_samples, the pooled degradation store.

    Differs deliberately from the race_stints row: tyre_age_laps is unscaled
    (multiplier in its own column), fuel is the original frame values, and
    identity fields are canonicalized with raw strings kept for auditing.
    A failure here is logged and the race_stints row is still written.
    """
    session_info = sample.session_info
    lap_telemetry = sample.lap_telemetry
    try:
        track_key = canonical_track(session_info.simulator_name, session_info.track_name)
        car_key = canonical_car(
            session_info.simulator_name,
            sample.car_raw,
            car_class_hint=session_info.player_car_class,
        )
        compound_cls = compound_class(session_info.simulator_name, sample.tyre_compound)
        DatabaseManager.get_instance().store_lap_sample(
            session_id=sample.session_id,
            stint_index=sample.stint_index,
            simulator=session_info.simulator_name,
            track_raw=session_info.track_name,
            circuit=track_key.circuit,
            layout=track_key.layout,
            track_length_m=session_info.track_length_meters,
            car_raw=sample.car_raw,
            car_id=car_key.car_id,
            car_class=car_key.car_class,
            compound_raw=sample.tyre_compound,
            compound_class=compound_cls,
            wetness_bucket=sample.wetness_bucket,
            temperature_bucket=sample.temperature_bucket,
            tyre_age_laps=sample.stint_age_laps,
            lap_number=lap_telemetry.lap_number,
            lap_time_seconds=lap_telemetry.lap_time_seconds,
            fuel_start_liters=sample.start_frame.fuel_liters,
            fuel_end_liters=sample.end_frame.fuel_liters,
            is_valid=lap_telemetry.is_valid,
            start_in_pit=sample.start_frame.is_in_pit,
            end_in_pit=sample.end_frame.is_in_pit,
            session_time_s=sample.start_frame.session_time_s,
            tire_multiplier=sample.tire_multiplier,
            fuel_multiplier=sample.fuel_multiplier,
        )
        logger.info(
            "Lap sample stored: lap=%s stint_index=%s age=%.1f circuit=%s car=%s compound=%s",
            lap_telemetry.lap_number,
            sample.stint_index,
            sample.stint_age_laps,
            track_key.circuit,
            car_key.car_id,
            compound_cls,
        )
    except Exception:
        logger.exception(
            "Failed to store lap sample (race_stints write unaffected): session=%s lap=%s",
            sample.session_id,
            lap_telemetry.lap_number,
        )


def _store(lap: _StoredLap) -> None:
    _store_lap_sample(lap.sample)
    DatabaseManager.get_instance().store_lap_boundary(**lap.boundary)


class PlayerStintLogger(ICoachBase):
    """Tracks race stints and logs telemetry at lap boundaries.

    Stint bookkeeping happens on the connector thread; each lap's two database
    rows are written in order on the logger's own storage thread.
    """

    def __init__(self):
        self._current_session_info: Optional[TelemetrySession] = None
        self._track_info: Optional[SegmentedTrack] = None
        # Tyre life and stint identity are separate clocks:
        # - _tyre_fitted_lap anchors tyre_age_laps and moves only on a tyre change.
        # - _current_stint_index groups laps for per-stint intercepts and also
        #   breaks on a refuel (fuel stepping up reads as wear going backwards).
        # stint_index is -1 until first detection bumps it to 0.
        self._tyre_fitted_lap: Optional[int] = None
        self._current_stint_index: int = -1
        # Raised by on_tyre_changed, consumed by the next STORED lap. The event
        # fires inside the pit box, on an out-lap that is itself discarded for
        # starting in the pits, so the fact has to outlive that lap.
        self._tyre_changed_pending: bool = False
        self._last_boundary_session_id: Optional[str] = None
        self._last_boundary_fuel_liters: Optional[float] = None
        self.fuel_multiplier: float = 1.0
        self.tire_multiplier: float = 1.0
        self._storage: BackgroundWorker[_StoredLap, None] = BackgroundWorker(_store, name="stint-storage")
        self._storage.start()

    def flush(self, *, timeout: float) -> bool:
        """Block until every completed lap's rows are written; False if they were not within `timeout`."""
        return self._storage.wait_until_idle(timeout=timeout)

    def close(self) -> None:
        """Take no more laps. Never blocks: the rows already handed over are still written."""
        self._storage.close()

    def set_multipliers(self, fuel_multiplier: float, tire_multiplier: float) -> None:
        self.fuel_multiplier = max(0.0, fuel_multiplier)
        self.tire_multiplier = max(0.0, tire_multiplier)
        logger.info(f"PlayerStintLogger multipliers updated: fuel={self.fuel_multiplier}, tire={self.tire_multiplier}")

    def on_session_change(
        self,
        session_info: TelemetrySession,
        track_info: SegmentedTrack,
        reason: str,
        previous_session_info: Optional[TelemetrySession] = None,
    ) -> None:
        self._current_session_info = session_info
        self._reset_stint_state()
        if previous_session_info is not None:
            logger.info(f"Session change: previous session {previous_session_info.session_id}")

    def on_weather_change(self, temperature_bucket: int, wetness_bucket: int, current_session: TelemetrySession) -> None:
        pass

    def on_tyre_changed(self, change: TyreChangeInfo, current_session: TelemetrySession) -> None:
        """The authoritative tyre-change signal and the only thing that resets tyre age.

        Fires inside the pit box on an unstored out-lap, so it is latched until
        the next stored lap consumes it.
        """
        if not change.compound:
            raise ValueError("PlayerStintLogger: tyre change event missing compound")
        self._tyre_changed_pending = True
        logger.info(
            "Tyre change registered: %s -> %s (stint boundary pending)",
            change.previous_compound or "unknown",
            change.compound,
        )

    def _reset_stint_state(self) -> None:
        self._tyre_fitted_lap = None
        self._current_stint_index = -1
        self._tyre_changed_pending = False
        self._last_boundary_session_id = None
        self._last_boundary_fuel_liters = None

    def _validate_lap_boundary(
        self,
        track_info: SegmentedTrack,
        lap_telemetry: PlayerTelemetryLap,
        start_frame: PlayerTelemetry,
        end_frame: PlayerTelemetry,
    ) -> None:
        if track_info is None:
            raise RuntimeError("Track info missing while validating lap boundary")
        track_length = track_info.layoutLength
        if track_length is None or track_length <= 0:
            raise ValueError(f"Invalid track length for lap boundary validation: {track_length}")

        def _frame_summary(frame: PlayerTelemetry) -> str:
            return (
                f"lap={frame.lap_number} dist={frame.lap_distance_meters:.3f}m "
                f"progress={frame.lap_progress:.6f} time={frame.time_from_lap_start_ms:.1f}ms "
                f"session={frame.session_time_s:.3f}s speed={frame.speed_kph:.1f}kph "
                f"pos=({frame.position_x:.2f},{frame.position_y:.2f},{frame.position_z:.2f}) "
                f"valid={frame.is_valid_lap} pit={frame.is_in_pit} jitter={frame.is_jitter}"
            )

        def _lap_summary() -> str:
            return (
                f"lap={lap_telemetry.lap_number} time={lap_telemetry.lap_time_seconds:.3f}s "
                f"valid={lap_telemetry.is_valid} pit={lap_telemetry.has_pit} "
                f"teleport={lap_telemetry.has_teleport} jitter={lap_telemetry.has_jitter} "
                f"flags={lap_telemetry.has_flag} out={lap_telemetry.has_out_of_track} "
                f"full={lap_telemetry.is_full_coverage}"
            )

        def _context() -> str:
            return (
                f"track_length={track_length:.3f}m segment_length={SegmentedTrack.SEGMENT_LENGTH:.3f}m "
                f"{_lap_summary()} "
                f"start=({_frame_summary(start_frame)}) "
                f"end=({_frame_summary(end_frame)})"
            )

        if start_frame.lap_number != lap_telemetry.lap_number:
            raise ValueError(
                "Lap boundary start frame lap mismatch: "
                f"frame={start_frame.lap_number} lap={lap_telemetry.lap_number} {_context()}"
            )
        if end_frame.lap_number != lap_telemetry.lap_number:
            raise ValueError(
                "Lap boundary end frame lap mismatch: "
                f"frame={end_frame.lap_number} lap={lap_telemetry.lap_number} {_context()}"
            )
        if end_frame.time_from_lap_start_ms < start_frame.time_from_lap_start_ms:
            raise ValueError(
                "Lap boundary time regressed: "
                f"start={start_frame.time_from_lap_start_ms:.1f}ms end={end_frame.time_from_lap_start_ms:.1f}ms "
                f"{_context()}"
            )

    def _detect_stint_start(
        self,
        session_id: str,
        lap_number: int,
        start_frame: PlayerTelemetry,
    ) -> None:
        """Open a stint group, resetting tyre life only when the tyres changed.

        Refuelling breaks the group without touching _tyre_fitted_lap.
        """
        reasons = []
        tyres_are_new = False

        if self._tyre_fitted_lap is None:
            reasons.append("first_stint")
            tyres_are_new = True
        if self._last_boundary_session_id is not None and self._last_boundary_session_id != session_id:
            reasons.append("session_change")
            tyres_are_new = True
        if self._tyre_changed_pending:
            reasons.append("tyre_change")
            tyres_are_new = True
        if self._refuelled(start_frame):
            reasons.append("refuel_detected")

        self._tyre_changed_pending = False
        if not reasons:
            return

        self._current_stint_index += 1
        if tyres_are_new:
            self._tyre_fitted_lap = lap_number
        logger.info(
            "Stint start detected: lap=%s stint_index=%s tyre_fitted_lap=%s reasons=%s",
            lap_number,
            self._current_stint_index,
            self._tyre_fitted_lap,
            ", ".join(reasons),
        )

    def _refuelled(self, start_frame: PlayerTelemetry) -> bool:
        """Fuel above where the last stored lap left it.

        Compared across laps: the stop happens between the in-lap's last frame
        and the out-lap's first.
        """
        previous = self._last_boundary_fuel_liters
        current = start_frame.fuel_liters
        if previous is None or current is None:
            return False
        return current > previous + REFUEL_DETECTION_LITERS

    def _update_last_boundary_state(
        self,
        session_id: str,
        end_frame: PlayerTelemetry,
    ) -> None:
        self._last_boundary_session_id = session_id
        self._last_boundary_fuel_liters = end_frame.fuel_liters

    def before_graphic_update(
        self,
        track_info: SegmentedTrack,
        laps: CoachLapSnapshot,
        drivers: DriverRegistry,
        player: PlayerTelemetry,
        player_current_lap: PlayerTelemetryLap,
        player_previous_lap: Optional[PlayerTelemetryLap],
        current_session: TelemetrySession,
    ) -> None:
        pass

    def on_player_telemetry_update(
        self,
        track_info: SegmentedTrack,
        player: PlayerTelemetry,
        drivers: DriverRegistry,
        current_session: TelemetrySession,
    ) -> None:
        pass

    def on_sector_change(
        self,
        track_info: SegmentedTrack,
        benchmark: SectorBenchmark,
        player: PlayerTelemetry,
        drivers: DriverRegistry,
        current_session: TelemetrySession,
    ) -> None:
        pass

    def on_player_lap_completed(
        self,
        track_info: SegmentedTrack,
        last_lap,
        player: PlayerTelemetry,
        drivers: DriverRegistry,
        last_lap_telemetry: PlayerTelemetryLap,
        current_session: TelemetrySession,
    ) -> None:
        if not self._current_session_info:
            raise RuntimeError("Session info missing while updating stint on lap completion")
        
        if self.fuel_multiplier < 0.01 or self.tire_multiplier < 0.01:
            logger.info("Skipping lap boundary storage: Multipliers set to ~0 (fuel=%.2f, tire=%.2f)", self.fuel_multiplier, self.tire_multiplier)
            return

        frames = last_lap_telemetry.frames
        if not frames:
            raise ValueError("Player lap telemetry missing frames for boundary storage")

        if not last_lap_telemetry.is_full_coverage:
            logger.info(
                "Lap boundary not stored (incomplete coverage): lap=%s valid=%s pit=%s teleport=%s jitter=%s flags=%s out=%s",
                last_lap_telemetry.lap_number,
                last_lap_telemetry.is_valid,
                last_lap_telemetry.has_pit,
                last_lap_telemetry.has_teleport,
                last_lap_telemetry.has_jitter,
                last_lap_telemetry.has_flag,
                last_lap_telemetry.has_out_of_track,
            )
            return

        start_frame = frames[0]
        if start_frame.is_in_pit:
            logger.info(
                "Lap boundary not stored (pit exit lap - stint boundary): lap=%s",
                last_lap_telemetry.lap_number,
            )
            return

        session_info = self._current_session_info
        wetness_bucket = session_info.track_wetness_bucket
        temperature_bucket = session_info.track_temp_bucket
        if wetness_bucket is None:
            raise ValueError("track_wetness_bucket missing for lap boundary storage")
        if temperature_bucket is None:
            raise ValueError("track_temp_bucket missing for lap boundary storage")

        end_frame = last_lap_telemetry.latest_frame
        self._validate_lap_boundary(track_info, last_lap_telemetry, start_frame, end_frame)
        wheel_compounds = start_frame.wheel_compounds
        if not wheel_compounds:
            raise ValueError("Player lap missing wheel_compounds for lap boundary storage")
        tyre_compound = wheel_compounds[0].tyre_compound
        if not tyre_compound:
            raise ValueError("Player lap missing tyre_compound for lap boundary storage")
        telemetry_tyre_age_laps = start_frame.current_tyre_age_laps
        if telemetry_tyre_age_laps is None:
            raise ValueError("Player lap missing current_tyre_age_laps for lap boundary storage")
        if telemetry_tyre_age_laps < 0:
            raise ValueError(f"Invalid current_tyre_age_laps for lap boundary storage: {telemetry_tyre_age_laps}")

        lap_time = last_lap_telemetry.lap_time_seconds
        if lap_time <= 0:
            raise ValueError("Invalid lap_time_seconds for lap boundary storage")

        session_id = str(session_info.session_id)
        self._detect_stint_start(session_id, last_lap_telemetry.lap_number, start_frame)
        if self._tyre_fitted_lap is None:
            raise RuntimeError("Stint state missing while storing lap boundary")

        # Age from the fitting lap, not the stint group (a refuel opens one).
        stint_age_laps = float(last_lap_telemetry.lap_number - self._tyre_fitted_lap)
        if stint_age_laps < 0:
            raise ValueError(
                "Invalid stint age for lap boundary storage: "
                f"lap={last_lap_telemetry.lap_number} tyre_fitted_lap={self._tyre_fitted_lap}"
            )

        sample = _LapSample(
            session_info=session_info,
            session_id=session_id,
            stint_index=self._current_stint_index,
            lap_telemetry=last_lap_telemetry,
            start_frame=start_frame,
            end_frame=end_frame,
            tyre_compound=tyre_compound,
            stint_age_laps=stint_age_laps,
            wetness_bucket=wetness_bucket,
            temperature_bucket=temperature_bucket,
            car_raw=player.car_name,
            tire_multiplier=self.tire_multiplier,
            fuel_multiplier=self.fuel_multiplier,
        )

        normalized_end_frame = end_frame
        if self.fuel_multiplier != 1.0 and start_frame.fuel_liters is not None and end_frame.fuel_liters is not None:
             actual_used = start_frame.fuel_liters - end_frame.fuel_liters
             normalized_used = actual_used / self.fuel_multiplier
             normalized_end_frame = dataclasses.replace(
                 end_frame, fuel_liters=start_frame.fuel_liters - normalized_used
             )
             logger.info(
                 f"Normalized fuel for storage: actual_used={actual_used:.3f} "
                 f"normalized_used={normalized_used:.3f} (mult={self.fuel_multiplier})"
             )

        boundary = dict(
            simulator_name=session_info.simulator_name,
            track_name=session_info.track_name,
            wetness_bucket=wetness_bucket,
            temperature_bucket=temperature_bucket,
            car_name=player.car_name,
            session_id=session_id,
            lap_number=last_lap_telemetry.lap_number,
            lap_time_seconds=lap_time,
            tyre_compound=tyre_compound,
            tyre_age_laps=stint_age_laps * self.tire_multiplier,
            is_valid=last_lap_telemetry.is_valid,
            start_in_pit=start_frame.is_in_pit,
            end_in_pit=end_frame.is_in_pit,
            start_frame=start_frame,
            end_frame=normalized_end_frame,
        )
        self._storage.submit(_StoredLap(sample=sample, boundary=boundary))
        self._update_last_boundary_state(session_id, end_frame)
        logger.info(
            "Lap boundary queued for storage: lap=%s valid=%s time=%.3fs tyre_fitted_lap=%s wet=%s temp=%s compound=%s",
            last_lap_telemetry.lap_number,
            last_lap_telemetry.is_valid,
            lap_time,
            self._tyre_fitted_lap,
            wetness_bucket,
            temperature_bucket,
            tyre_compound,
        )

    def on_pit_entry(
        self,
        session_info: TelemetrySession,
        track_info: SegmentedTrack,
        player: PlayerTelemetry,
        is_teleport: bool,
    ) -> None:
        pass

    def on_pit_exit(self, session_info: TelemetrySession, track_info: SegmentedTrack, player: PlayerTelemetry) -> None:
        pass
    
    def on_session_end(self, session_info: TelemetrySession, track_info: SegmentedTrack, previous_session_info: Optional[TelemetrySession] = None) -> None:
        if previous_session_info is not None:
            logger.info(f"Session end: previous session {previous_session_info.session_id}")
