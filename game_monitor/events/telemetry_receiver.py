# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import logging
import math
from typing import Callable, Dict, List, Optional, TYPE_CHECKING
from uuid import uuid4

from models.core.game_quirks import GameContext
from models.session import TelemetrySession
from models.telemetry import DriverTelemetry, LapFrames, PlayerTelemetry, PlayerTelemetryLap, TelemetryLap
from game_monitor.events.driver_performance import DriverLapStats
from game_monitor.tracking.lap_validator import LapValidator
from game_monitor.tracking.segment_tracker import SegmentTracker
from game_monitor.tracking.player_telemetry_handler import PlayerTelemetryHandler
from game_monitor.tracking.driver_lap_recorder import DriverLapRecorder
from storage.lap_recordings import LapRecordings
from voice.voice_client import VoiceClient
from models.core.controller_data_access import LapDataSnapshot
from models.core import GameState 

from game_monitor.tracking.driver_registry import DriverRegistry
from models.events import (
    SegmentData,
    WeatherInfo,
    PitEntryEvent,
    PitExitEvent,
    SessionChangeEvent,
    SessionEndEvent,
    TyreChangedEvent,
    PlayerCarChangedEvent,
    WeatherChangedEvent,
    PlayerFrameUpdateEvent,
)
from game_monitor.race_engineer import RaceEngineer

if TYPE_CHECKING:
    from game_monitor.connectors.tracking_connector import TrackingConnector
    from game_monitor.tracking.session_state_manager import SessionStateManager

from utils.constants import SEGMENT_LENGTH_M

logger = logging.getLogger(__name__)

class TelemetryReceiver:
    """Ingests raw telemetry frames, updates DriverRegistry, and emits semantic events."""

    def __init__(
        self,
        *,
        track_length_m: float,
        voice_client: VoiceClient,
        session_manager: "SessionStateManager",
        game_context: Callable[[], GameContext],
        lap_recordings: Optional[LapRecordings] = None,
    ) -> None:
        self._voice_client = voice_client
        self._session_manager = session_manager
        self._segment_length_m = SEGMENT_LENGTH_M

        self.registry = DriverRegistry(track_length_m)

        self.race_engineer = RaceEngineer(
            connector_manager=None,
            voice_client=voice_client,
            data_access=self.registry,
            game_context_provider=game_context,
            lap_recordings=lap_recordings,
        )
        self.registry.add_listener(self.race_engineer)

        from game_monitor.live_data_delegate import LiveDataDelegate
        self.data_delegate = LiveDataDelegate(self.registry, self.race_engineer)

        self._lap_validator = LapValidator()
        self._segment_tracker = SegmentTracker()

        self._player_handler = PlayerTelemetryHandler(
            lap_validator=self._lap_validator,
            driver_index=self.registry,
            segment_tracker=self._segment_tracker,
            tracking_connector=None,
            segment_length_m=self._segment_length_m,
        )

        self._lap_recorder = DriverLapRecorder(
            lap_validator=self._lap_validator,
            driver_index=self.registry,
            tracking_connector=None,
        )

        self._ongoing_laps: Dict[str, TelemetryLap] = {}
        
    def get_driver_snapshot(self) -> DriverRegistry:
        return self.registry

    def get_session_info(self) -> Optional[TelemetrySession]:
        return self.registry.get_session_info()


    def get_track_info(self) -> Optional[object]:
        return self.registry.get_track_info()

    def on_player_frame_update(self, event: "PlayerFrameUpdateEvent") -> None:
        self.registry.emit_player_frame_update(
            self.registry,
            event.player,
            event.player_current_lap,
            event.player_previous_lap,
            event.session
        )
        self.registry.set_last_lap_data(LapDataSnapshot(event.player_current_lap, event.player_previous_lap))

    def on_pit_entry(self, event: "PitEntryEvent") -> None:
        self.registry.emit_pit_entry(event.data, event.session)

    def on_pit_exit(self, event: "PitExitEvent") -> None:
        self.registry.emit_pit_exit(event.data, event.session)

    def on_session_change(self, event: "SessionChangeEvent") -> None:
        self.registry.set_session_info(event.current_session)
        self.registry.emit_session_change(
            event.current_session,
            event.reason,
            event.previous_session
        )
    
    def on_weather_changed(self, event: "WeatherChangedEvent") -> None:
        self.registry.emit_weather_changed(event.session_change)

    def on_session_end(self, event: "SessionEndEvent") -> None:
        self.registry.emit_session_end(event.current_session, event.previous_session)

    def on_tyre_changed(self, event: "TyreChangedEvent") -> None:
        self.registry.emit_tyre_changed(event.session_change)

    def on_player_car_changed(self, event: "PlayerCarChangedEvent") -> None:
        self.registry.emit_player_car_changed(event.player_car, event.session)

    def ingest_player_frame(
        self,
        *,
        telemetry: PlayerTelemetry,
        flag_yellow: bool,
        flag_other: bool,
        lap_time_seconds: Optional[float],
        session: Optional[TelemetrySession],
        session_state_manager: "SessionStateManager" = None,
        game_state: GameState,
        tracking_connector: "TrackingConnector",
    ) -> Optional[PlayerTelemetryLap]:
        
        current_segment = -1
        try:
             current_segment = self.registry.get_driver_segment(telemetry.driver_id)
        except (ValueError, KeyError):
             pass

        reset_segment = current_segment == -1 or telemetry.driver_id not in self._segment_tracker._last_segment_index
        
        completed_lap = self._player_handler.ingest_frame(
            telemetry=telemetry,
            reset_segment=reset_segment,
            flag_yellow=flag_yellow,
            flag_other=flag_other,
            lap_time_seconds=lap_time_seconds,
            session=session,
            session_state_manager=session_state_manager,
            game_state=game_state,
            tracking_connector=tracking_connector,
        )
        if completed_lap is not None:
            self._emit_player_lap_recorded(telemetry, completed_lap, session, game_state, tracking_connector)
        return completed_lap

    def ingest_driver_frame(
        self,
        *,
        telemetry: DriverTelemetry,
        flag_yellow: bool,
        flag_other: bool,
        lap_time_seconds: Optional[float],
        session: Optional[TelemetrySession],
        weather: WeatherInfo,
        session_info: TelemetrySession,
        game_state: GameState,
        tracking_connector: "TrackingConnector",
    ) -> None:
        if not session:
            raise RuntimeError("No active session while ingesting driver frame")

        reset_segment = telemetry.driver_id not in self._segment_tracker._last_segment_index

        current_lap_obj = self._ongoing_laps.get(telemetry.driver_id)

        if (
            current_lap_obj
            and current_lap_obj.frames
            and telemetry.is_valid_lap
            and not current_lap_obj.has_been_invalidated()
        ):
            prev_frame = current_lap_obj.latest_frame
            jitter_detected, jitter_details = self._lap_validator.detect_jitter(prev_frame, telemetry)
            if jitter_detected:
                telemetry.is_jitter = True
                if not prev_frame.is_in_pit and telemetry.is_in_pit and jitter_details["reason"] == "teleport":
                    logger.info(
                        "Teleport to pit detected: clearing lap buffer driver=%s lap=%s",
                        telemetry.driver_id,
                        telemetry.lap_number,
                    )
                    self.registry.record_lap(
                        current_lap_obj.driver_id, DriverLapStats.teleported_to_pit(current_lap_obj)
                    )
                    current_lap_obj = None
                    reset_segment = True

        lap_changed = (
            current_lap_obj
            and current_lap_obj.frames
            and current_lap_obj.lap_number != telemetry.lap_number
        )
        if lap_changed:
            self._finalize_driver_lap(
                telemetry.driver_id,
                current_lap_obj,
                lap_time_seconds,
                session,
                weather,
                session_info,
                tracking_connector,
            )
            current_lap_obj = None
            reset_segment = True

        if reset_segment:
            self._segment_tracker.reset_tracking(telemetry.driver_id)

        if current_lap_obj is None:
            current_lap_obj = TelemetryLap(
                session_id=session.session_id,
                driver_id=telemetry.driver_id,
                lap_number=telemetry.lap_number,
                lap_time_seconds=0.0,
                is_valid=True,
                is_full_coverage=False,
                car_name=telemetry.car_name,
                is_player=telemetry.is_player,
                lap_uuid=uuid4(),
                frames=LapFrames(DriverTelemetry),
                pit_stop_count=0,
                segment_count=max(1, math.ceil(session.track_length_meters / self._segment_length_m)),
            )

        current_lap_obj.add_frame(
            telemetry,
            self._segment_length_m,
            session.track_length_meters,
            flag_yellow,
            flag_other,
        )
        self._ongoing_laps[telemetry.driver_id] = current_lap_obj

        self.registry.update(telemetry, session=session)

    def _finalize_driver_lap(
        self,
        driver_id: str,
        lap_obj: TelemetryLap,
        lap_time_hint: Optional[float],
        session: TelemetrySession,
        weather: WeatherInfo,
        session_info: TelemetrySession,
        tracking_connector: "TrackingConnector",
    ) -> None:
        self._lap_recorder.finalize_lap(
            driver_id,
            lap_obj,
            lap_time_hint,
            session,
            weather,
            session_info,
            tracking_connector,
        )

    def maybe_emit_segment(
        self,
        telemetry: DriverTelemetry,
        session: TelemetrySession,
        tracking_connector: "TrackingConnector",
    ) -> None:
        segment = self._segment_tracker.maybe_emit_segment(telemetry, session)
        if segment is not None:
            self.registry.emit_segment_completed(SegmentData(
                segment_index=segment.segment_index,
                elapsed_seconds=segment.elapsed_seconds,
                player_driver_id=telemetry.driver_id,
                player=telemetry,
                drivers=self.registry,
            ), session)

    def flush_deferred_logs(self) -> None:
        self._lap_recorder.flush_deferred_logs()

    def _emit_player_lap_recorded(
        self,
        telemetry: PlayerTelemetry,
        completed_lap: PlayerTelemetryLap,
        session: Optional[TelemetrySession],
        game_state: GameState,
        tracking_connector: "TrackingConnector",
    ) -> None:
        if game_state != GameState.ACTIVE:
            logger.debug(
                "Skipping player lap recorded emission: not in ACTIVE state (current=%s)",
                game_state.value,
            )
            return
        if not completed_lap:
            raise ValueError("Cannot emit player lap recorded with None lap")
        if not isinstance(completed_lap, PlayerTelemetryLap):
            raise TypeError(
                f"Player lap must be PlayerTelemetryLap, got {type(completed_lap).__name__}"
            )
        if not telemetry.is_player:
            raise ValueError("Cannot emit player lap recorded for non-player telemetry")
        if session is None:
            raise RuntimeError("No active session while emitting player lap recorded")
        
        self.registry.emit_lap_recorded(
            telemetry,
            self.registry,
            completed_lap,
            session
        )

    def close(self) -> None:
        """Release the threads behind this receiver's engineer."""
        self.race_engineer.close()

    def clear_tracking(self) -> None:
        self._ongoing_laps.clear()
        self._lap_recorder.clear()
        self._player_handler.clear()
        self._segment_tracker.clear()
        # Registry (driver state) intentionally persists per session and is not cleared here.
        
    def clear_player_state(self) -> None:
        self._player_handler.clear()

    def reset_segment_tracking(self, driver_id: str) -> None:
        self._segment_tracker.reset_tracking(driver_id)

    def get_player_id(self) -> Optional[str]:
        return self._player_handler.get_player_id()

    def get_player_current_lap(self, driver_id: str) -> Optional[TelemetryLap | PlayerTelemetryLap]:
        if self._player_handler.get_player_id() == driver_id:
            return self._player_handler.current_lap
        return self._ongoing_laps.get(driver_id, None)

    def get_player_previous_lap(self) -> Optional[PlayerTelemetryLap]:
        return self._player_handler.player_previous_lap

    def drop_ongoing_lap(self, driver_id: str) -> None:
        self._ongoing_laps.pop(driver_id, None)

    def get_ongoing_lap(self, driver_id: str) -> Optional[TelemetryLap | PlayerTelemetryLap]:
        return self.get_player_current_lap(driver_id)



    def cleanup_stale_drivers(
        self,
        current_session_time_s: float,
        player_id: Optional[str],
        stale_threshold_s: float = 10.0
    ) -> List[str]:
        """Remove stale drivers from registry and buffers."""
        stale_driver_ids = []
        driver_ids = list(self.registry)

        for driver_id in driver_ids:
            telemetry = self.registry[driver_id]

            if telemetry.is_player or driver_id == player_id:
                continue
            
            time_delta = current_session_time_s - telemetry.session_time_s
            if time_delta > stale_threshold_s:
                stale_driver_ids.append(driver_id)
        
        for driver_id in stale_driver_ids:
            telemetry = self.registry[driver_id]
            logger.info(
                "Removing stale driver: driver_id=%s delta=%.3f",
                driver_id,
                current_session_time_s - telemetry.session_time_s,
            )

            self.registry.remove_driver(driver_id)
            self.drop_ongoing_lap(driver_id)
        
        return stale_driver_ids
