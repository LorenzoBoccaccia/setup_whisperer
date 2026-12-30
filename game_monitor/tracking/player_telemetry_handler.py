# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import dataclasses
import logging
import math
from typing import TYPE_CHECKING, Optional
from uuid import uuid4

from models.events import (
    PlayerCarChangedEvent,
    PlayerFrameUpdateEvent,
    PitEntryEvent,
    PitExitEvent,
)

if TYPE_CHECKING:
    from game_monitor.tracking.session_state_manager import SessionStateManager
    from game_monitor.connectors.tracking_connector import TrackingConnector

from models.core import GameState

from models.session import TelemetrySession
from models.telemetry import (
    DriverTelemetry,
    LapFrames,
    PlayerTelemetry,
    PlayerTelemetryLap,
)
from game_monitor.events.driver_performance import DriverLapStats
from game_monitor.tracking.lap_validator import LapValidator, assess_completed_lap, log_rejected_lap
from game_monitor.tracking.segment_tracker import SegmentTracker

logger = logging.getLogger(__name__)


class PlayerTelemetryHandler:
    """Handles player-specific telemetry: pit detection, tyre tracking, and lap transitions."""


    def __init__(
        self,
        lap_validator: LapValidator,
        driver_index: "DriverIndex",
        segment_tracker: SegmentTracker,
        tracking_connector: Optional["TrackingConnector"] = None,
        segment_length_m: float = 10.0,
    ):
        self._lap_validator = lap_validator
        self._driver_index = driver_index
        self._segment_tracker = segment_tracker
        self._tracking_connector = tracking_connector
        
        self._player_id: Optional[str] = None
        self._player_car: Optional[str] = None
        self._player_tyre_compound: Optional[str] = None
        self._player_tyre_age_laps: Optional[float] = None
        self._player_current_lap_obj: Optional[PlayerTelemetryLap] = None
        self.player_previous_lap: Optional[PlayerTelemetryLap] = None
        self._segment_length_m: float = segment_length_m
    
    def get_player_id(self) -> Optional[str]:
        return self._player_id

    @property
    def current_lap(self) -> Optional[PlayerTelemetryLap]:
        """The lap the player's frames are being added to."""
        return self._player_current_lap_obj

    def _create_lap_buffer(
        self,
        telemetry: PlayerTelemetry,
        session: TelemetrySession,
    ) -> PlayerTelemetryLap:
        return PlayerTelemetryLap(
            session_id=session.session_id,
            driver_id=telemetry.driver_id,
            lap_number=telemetry.lap_number,
            lap_time_seconds=0.0,
            is_valid=True,
            is_full_coverage=False,
            car_name=telemetry.car_name,
            is_player=True,
            lap_uuid=uuid4(),
            frames=LapFrames(PlayerTelemetry),
            pit_stop_count=0,
            segment_count=max(1, math.ceil(session.track_length_meters / self._segment_length_m)),
        )
    
    def ingest_frame(
        self,
        telemetry: PlayerTelemetry,
        reset_segment: bool,
        flag_yellow: bool,
        flag_other: bool,
        lap_time_seconds: Optional[float],
        session: Optional[TelemetrySession],
        session_state_manager: "SessionStateManager",
        game_state: "GameState",
        tracking_connector: "TrackingConnector",
    ) -> Optional[PlayerTelemetryLap]:
        from models.events import PitEntryData, PitExitData
        
        if not isinstance(telemetry, PlayerTelemetry):
            raise TypeError(f"Player telemetry must be PlayerTelemetry, got {type(telemetry).__name__}")
        
        if not session:
            raise RuntimeError("No active session while ingesting player frame")
        
        current_lap_obj = self._player_current_lap_obj
        lap_buffer_reset = False
        prev_frame = current_lap_obj.latest_frame if current_lap_obj else None

        if prev_frame is not None and not prev_frame.is_in_pit and telemetry.is_in_pit:
            jitter_detected, jitter_details = self._lap_validator.detect_jitter(prev_frame, telemetry)
            is_teleport = jitter_detected and jitter_details.get("reason") == "teleport"

            if is_teleport:
                logger.info(
                    "Teleport to pit detected: clearing lap buffer driver=%s lap=%s",
                    telemetry.driver_id,
                    telemetry.lap_number,
                )

                self._driver_index.record_lap(
                    current_lap_obj.driver_id, DriverLapStats.teleported_to_pit(current_lap_obj)
                )

                current_lap_obj = None
                reset_segment = True

            if game_state == GameState.ACTIVE:
                session = session_state_manager.get_current_session()
                if session is None:
                    raise RuntimeError("TelemetrySession not available while emitting pit entry")
                tracking_connector._append_pit_entry(
                    PitEntryEvent(
                        data=PitEntryData(
                            player=telemetry,
                            session_id=session.session_id,
                            lap_number=telemetry.lap_number,
                            is_teleport=is_teleport
                        ),
                        session=session,
                    )
                )

        if prev_frame is not None and prev_frame.is_in_pit and not telemetry.is_in_pit:
            if game_state == GameState.ACTIVE:
                session = session_state_manager.get_current_session()
                if session is None:
                    raise RuntimeError("TelemetrySession not available while emitting pit exit")
                tracking_connector._append_pit_exit(
                    PitExitEvent(
                        data=PitExitData(
                            player=telemetry,
                            session_id=session.session_id,
                            lap_number=telemetry.lap_number,
                        ),
                        session=session,
                    )
                )

        completed_lap = None
        if current_lap_obj is not None and current_lap_obj.lap_number != telemetry.lap_number:
            # Closed whether or not the lap is recorded: a dropped lap left in
            # the buffer would be handed the next lap's frames.
            completed_lap = self._close_lap(
                telemetry=telemetry,
                closed_lap=current_lap_obj,
                lap_time_seconds=lap_time_seconds,
                session=session,
                session_state_manager=session_state_manager,
            )
            current_lap_obj = None
        
        if reset_segment:
            self._segment_tracker.reset_tracking(telemetry.driver_id)
        
        self._player_id = telemetry.driver_id
        
        new_lap_buffer = False
        if current_lap_obj is None:
            current_lap_obj = self._create_lap_buffer(telemetry, session)
            new_lap_buffer = True
        
        # Detect setup-change fuel increase at race start; only reset the lap
        # buffer if the lap started within the first 10 seconds of the session.
        prev_frame = current_lap_obj.latest_frame
        if (
            prev_frame is not None
            and prev_frame.fuel_liters is not None
            and telemetry.fuel_liters is not None
        ):
            fuel_delta = telemetry.fuel_liters - prev_frame.fuel_liters
            if fuel_delta > 0.2:
                lap_start_time = current_lap_obj.frames[0].session_time_s
                reset_eligible = lap_start_time < 10.0 and fuel_delta > 0.5
                if reset_eligible:
                    logger.info(
                        "Race start fuel increase detected: discarding %d frames and restarting lap buffer. "
                        "driver=%s lap=%s fuel_delta=%.2fL (%.2fL -> %.2fL) session_time=%.2fs lap_start_time=%.2fs",
                        len(current_lap_obj.frames),
                        telemetry.driver_id,
                        telemetry.lap_number,
                        fuel_delta,
                        prev_frame.fuel_liters,
                        telemetry.fuel_liters,
                        telemetry.session_time_s,
                        lap_start_time,
                    )
                    current_lap_obj = self._create_lap_buffer(telemetry, session)
                    lap_buffer_reset = True
                logger.info(
                    "Fuel increase observed: driver=%s lap=%s fuel_delta=%.2fL (%.2fL -> %.2fL) "
                    "session_time=%.2fs lap_time_ms=%.0f lap_progress=%.6f lap_distance=%.3fm "
                    "lap_start_time=%.2fs reset_eligible=%s reset_applied=%s",
                    telemetry.driver_id,
                    telemetry.lap_number,
                    fuel_delta,
                    prev_frame.fuel_liters,
                    telemetry.fuel_liters,
                    telemetry.session_time_s,
                    telemetry.time_from_lap_start_ms,
                    telemetry.lap_progress,
                    telemetry.lap_distance_meters,
                    lap_start_time,
                    reset_eligible,
                    lap_buffer_reset,
                )

        current_lap_obj.add_frame(
            telemetry,
            self._segment_length_m,
            session.track_length_meters,
            flag_yellow,
            flag_other,
        )
        if new_lap_buffer:
            logger.info(
                "Lap buffer started: driver=%s lap=%s fuel=%s session_time=%.2fs lap_time_ms=%.0f "
                "lap_progress=%.6f lap_distance=%.3fm speed_kph=%.2f in_pit=%s",
                telemetry.driver_id,
                telemetry.lap_number,
                telemetry.fuel_liters,
                telemetry.session_time_s,
                telemetry.time_from_lap_start_ms,
                telemetry.lap_progress,
                telemetry.lap_distance_meters,
                telemetry.speed_kph,
                telemetry.is_in_pit,
            )
        
        self._player_current_lap_obj = current_lap_obj
        
        self._driver_index.update(telemetry, session=session)
        self._maybe_emit_player_car(telemetry, session_state_manager, tracking_connector)
        self._maybe_emit_tyre_change(telemetry, session_state_manager, tracking_connector)
        self._maybe_emit_player_frame(telemetry, session_state_manager, game_state, tracking_connector)
        
        return completed_lap

    def _close_lap(
        self,
        *,
        telemetry: PlayerTelemetry,
        closed_lap: PlayerTelemetryLap,
        lap_time_seconds: Optional[float],
        session: Optional[TelemetrySession],
        session_state_manager: "SessionStateManager",
    ) -> Optional[PlayerTelemetryLap]:
        """Finalize the lap the incoming frame moved on from: the recorded lap, or None if it was dropped."""
        prev_last_frame = closed_lap.latest_frame
        start_frame = closed_lap.frames[0]

        logger.info(
            "Player lap transition: prev_lap=%s new_lap=%s prev_frame=%s new_frame=%s",
            prev_last_frame.lap_number,
            telemetry.lap_number,
            self._serialize_telemetry(prev_last_frame),
            self._serialize_telemetry(telemetry)
        )
        logger.info(
            "Lap transition fuel snapshot: prev_lap=%s new_lap=%s start_fuel=%s end_fuel=%s new_fuel=%s "
            "start_time_ms=%.0f end_time_ms=%.0f new_time_ms=%.0f "
            "start_progress=%.6f end_progress=%.6f new_progress=%.6f "
            "start_distance=%.3fm end_distance=%.3fm new_distance=%.3fm "
            "start_session_time=%.3f end_session_time=%.3f new_session_time=%.3f",
            start_frame.lap_number,
            telemetry.lap_number,
            start_frame.fuel_liters,
            prev_last_frame.fuel_liters,
            telemetry.fuel_liters,
            start_frame.time_from_lap_start_ms,
            prev_last_frame.time_from_lap_start_ms,
            telemetry.time_from_lap_start_ms,
            start_frame.lap_progress,
            prev_last_frame.lap_progress,
            telemetry.lap_progress,
            start_frame.lap_distance_meters,
            prev_last_frame.lap_distance_meters,
            telemetry.lap_distance_meters,
            start_frame.session_time_s,
            prev_last_frame.session_time_s,
            telemetry.session_time_s,
        )
        
        return self._finalize_lap(
            telemetry.driver_id,
            closed_lap,
            lap_time_seconds,
            session,
            session_state_manager,
        )
    
    def _finalize_lap(
        self,
        driver_id: str,
        lap_obj: PlayerTelemetryLap,
        lap_time_hint: Optional[float],
        session: Optional[TelemetrySession],
        session_state_manager: "SessionStateManager",
    ) -> Optional[PlayerTelemetryLap]:
        last_frame = lap_obj.latest_frame
        if last_frame is None:
            return None
        if not session:
            raise RuntimeError("No active session while finalizing lap")
        lap_number = lap_obj.lap_number

        track_length = session.track_length_meters
        final_lap_dist = last_frame.lap_distance_meters
        overdrive_ratio = final_lap_dist / track_length if track_length > 0 else 0.0
        logger.info(
            "Lap finalized: lap=%d final_mLapDist=%.2fm track_length=%.2fm overdrive_ratio=%.4f",
            lap_number,
            final_lap_dist,
            track_length,
            overdrive_ratio,
        )

        if not assess_completed_lap(lap_obj, lap_time_hint, track_length):
            return None
        lap_time_seconds = lap_obj.lap_time_seconds
        is_valid = lap_obj.is_valid

        stats = DriverLapStats(
             lap_number=lap_number,
             lap_time_seconds=lap_time_seconds,
             is_valid=lap_obj.is_racing_valid,
             pit_entry=last_frame.is_in_pit,
             pit_exit=lap_obj.frames[0].is_in_pit,
             teleport_to_pit=False
        )
        self._driver_index.record_lap(driver_id, stats)

        self.player_previous_lap = lap_obj
        
        if not is_valid:
            log_rejected_lap(lap_obj)

        return self.player_previous_lap
    
    def _maybe_emit_player_car(
        self,
        telemetry: DriverTelemetry,
        session_state_manager: "SessionStateManager",
        tracking_connector: "TrackingConnector",
    ) -> None:
        from models.events import PlayerCarInfo
        
        if not telemetry.is_player:
            return
        if not telemetry.car_name:
            raise ValueError("Player telemetry missing car_name")
        if self._player_car == telemetry.car_name:
            return
        self._player_car = telemetry.car_name
        session = session_state_manager.get_current_session()
        if session is None:
            raise RuntimeError("TelemetrySession not available while emitting player car changed")
        tracking_connector._append_player_car_changed(
            PlayerCarChangedEvent(
                player_car=PlayerCarInfo(car_name=telemetry.car_name),
                session=session,
            )
        )
    
    def _maybe_emit_tyre_change(
        self,
        telemetry: DriverTelemetry,
        session_state_manager: "SessionStateManager",
        tracking_connector: "TrackingConnector",
    ) -> None:
        if not telemetry.is_player:
            return
        compound = session_state_manager._extract_tyre_compound_from_wheel_compounds(telemetry.wheel_compounds)
        current_age = telemetry.current_tyre_age_laps
        if current_age is None:
            raise ValueError("Player telemetry missing current_tyre_age_laps")
        previous_compound = self._player_tyre_compound
        previous_age = self._player_tyre_age_laps
        compound_changed = previous_compound != compound
        tyre_reset = previous_age is not None and current_age < previous_age
        self._player_tyre_compound = compound
        self._player_tyre_age_laps = current_age
        if compound_changed or tyre_reset:
            session_state_manager.emit_tyre_change(compound, current_age, previous_compound, previous_age, tracking_connector)
    
    def _maybe_emit_player_frame(
        self,
        telemetry: PlayerTelemetry,
        session_state_manager: "SessionStateManager",
        game_state: GameState,
        tracking_connector: "TrackingConnector",
    ) -> None:
        if not telemetry.is_player:
            return
        if self._player_id is None:
            return
        if telemetry.time_from_lap_start_ms is None:
            raise ValueError("Player telemetry missing time_from_lap_start_ms")
        if game_state == GameState.ACTIVE:
            session = session_state_manager.get_current_session()
            if session is None:
                raise RuntimeError("TelemetrySession not available while emitting player frame update")
            tracking_connector._append_player_frame_update(
                PlayerFrameUpdateEvent(
                    player=telemetry,
                    player_current_lap=self._player_current_lap_obj,
                    player_previous_lap=self.player_previous_lap,
                    session=session,
                )
            )
    
    def clear(self) -> None:
        self._player_current_lap_obj = None
        self.player_previous_lap = None
        self._player_id = None
        self._player_car = None
        self._player_tyre_compound = None
        self._player_tyre_age_laps = None
    
    @staticmethod
    def _serialize_telemetry(telemetry: Optional[DriverTelemetry]) -> object:
        if telemetry is None:
            return None
        return dataclasses.asdict(telemetry)
