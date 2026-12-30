# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations
from models.session import TelemetrySession
import logging
import time
from typing import Optional, TYPE_CHECKING

from models.session import TelemetrySession as SessionState
from models.telemetry import DriverTelemetry, PlayerTelemetry, PlayerTelemetryLap
from models.events import TyreChangeInfo
from voice.voice_client import VoiceClient
from models.track import SectorBenchmark, SegmentedLap, SegmentedTrack
from coaching.coach_base import ICoachBase, CoachLapSnapshot

if TYPE_CHECKING:
    from game_monitor.tracking.driver_registry import DriverRegistry

logger = logging.getLogger(__name__)


class TrackLimitCoach(ICoachBase):
    def __init__(self, voice: VoiceClient) -> None:
        self._voice = voice
        self._last_validity = False
        self._has_last_validity = False
        self._last_alert_time = 0.0
        self._current_compound: Optional[str] = None

    def on_session_change(
        self,
        session_info: SessionState,
        track_info: SegmentedTrack,
        reason: str,
        previous_session_info: Optional[SessionState] = None,
    ) -> None:
        self.reset()
        self._current_compound = None
        if previous_session_info:
            logger.debug(f"Session changed from {previous_session_info.session_type} to {session_info.session_type}")

    def on_weather_change(self, temperature_bucket: int, wetness_bucket: int, current_session: TelemetrySession) -> None:
        return

    def on_tyre_changed(self, change: TyreChangeInfo, current_session: TelemetrySession) -> None:
        if not change.compound:
            raise ValueError("TrackLimitCoach: tyre compound missing")
        self._current_compound = change.compound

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
        return

    def on_player_telemetry_update(
        self,
        track_info: SegmentedTrack,
        player: PlayerTelemetry,
        drivers: DriverRegistry,
        current_session: TelemetrySession,
    ) -> None:
        self.analyze(player)

    def on_sector_change(
        self,
        track_info: SegmentedTrack,
        benchmark: SectorBenchmark,
        player: PlayerTelemetry,
        drivers: DriverRegistry,
        current_session: TelemetrySession,
    ) -> None:
        return

    def on_player_lap_completed(
        self,
        track_info: SegmentedTrack,
        last_lap: SegmentedLap,
        player: PlayerTelemetry,
        drivers: DriverRegistry,
        last_lap_telemetry: PlayerTelemetryLap,
        current_session: TelemetrySession,
    ) -> None:
        if not last_lap_telemetry.is_valid:
            return
        return

    def reset(self) -> None:
        self._last_validity = False
        self._has_last_validity = False
        self._last_alert_time = 0.0

    def _should_alert(self, debounce_seconds: float = 2.0) -> bool:
        now = time.time()
        if now - self._last_alert_time < debounce_seconds:
            return False
        self._last_alert_time = now
        return True

    def analyze(self, player_driver: DriverTelemetry) -> None:
        is_in_pit = player_driver.is_in_pit

        current_validity = player_driver.is_valid_lap

        if not self._has_last_validity:
            self._last_validity = current_validity
            self._has_last_validity = True
            return

        if self._last_validity and not current_validity and not is_in_pit:
            if self._should_alert():
                self._voice.alert("Track Limit")
                logger.info("Track limit violation detected.")

        self._last_validity = current_validity
    def on_pit_entry(self, session_info: TelemetrySession, track_info: SegmentedTrack, player: PlayerTelemetry, is_teleport: bool) -> None:
        pass

    def on_pit_exit(self, session_info: TelemetrySession, track_info: SegmentedTrack, player: PlayerTelemetry) -> None:
        pass
    
    def on_session_end(self, session_info: SessionState, track_info: SegmentedTrack, previous_session_info: Optional[SessionState] = None) -> None:
        if previous_session_info:
            logger.debug(f"Session ended: {previous_session_info.session_type}")
