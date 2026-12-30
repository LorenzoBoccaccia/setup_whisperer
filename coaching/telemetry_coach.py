# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations
import logging
from dataclasses import dataclass
from typing import Callable, List, Optional, TYPE_CHECKING
from models.core.game_quirks import GameContext
from models.session import TelemetrySession
from models.telemetry import PlayerTelemetry, PlayerTelemetryLap
from models.events import TyreChangeInfo
from coaching.telemetry_report import build_telemetry_report
from models.track import (
    SectorBenchmark,
    SegmentedLap,
    SegmentedTrack,
)
from coaching.coach_base import ICoachBase, CoachLapSnapshot
from utils.constants import CAR_WIDTH_METERS

if TYPE_CHECKING:
    from game_monitor.tracking.driver_registry import DriverRegistry

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RetainedLap:
    """A completed lap frozen with the context needed to report on it later.

    The report is rendered on copy, long after the lap, when session state and the
    track's reference lap may have been replaced.
    """

    telemetry: PlayerTelemetryLap
    reference_lap: SegmentedLap
    track_info: SegmentedTrack
    session_info: TelemetrySession
    wetness_bucket: int
    temp_bucket: int
    # Quirks describe the moment the lap ran; freeze them with the lap.
    game_context: Optional[GameContext] = None

    def to_report(self, car_width_m: float) -> List[str]:
        # Compare against the bucket reference lap, not the lap's own segmentation.
        return build_telemetry_report(
            segmented_lap=self.reference_lap,
            telemetry_lap=self.telemetry,
            track_info=self.track_info,
            session_info=self.session_info,
            wetness_bucket=self.wetness_bucket,
            temp_bucket=self.temp_bucket,
            car_width_m=car_width_m,
            game_context=self.game_context,
        )


class TelemetryCoach(ICoachBase):

    def __init__(self, game_context_provider: Optional[Callable[[], Optional[GameContext]]] = None):
        """``game_context_provider`` is called at lap completion for the active game context."""
        self._game_context_provider = game_context_provider
        self._last_lap: Optional[RetainedLap] = None
        self._fastest_lap: Optional[RetainedLap] = None
        self._fastest_lap_time: float = float("inf")
        self._current_wetness: int = -1
        self._current_temp: int = -1

    def _game_context(self) -> Optional[GameContext]:
        if self._game_context_provider is None:
            return None
        return self._game_context_provider()

    def _restart_fastest_lap_search(self) -> None:
        """Reset the fastest-lap threshold; retained laps still survive for copying."""
        self._fastest_lap_time = float("inf")

    def on_session_change(
        self,
        session_info: TelemetrySession,
        track_info: SegmentedTrack,
        reason: str,
        previous_session_info: Optional[TelemetrySession] = None,
    ) -> None:
        self._current_wetness = session_info.track_wetness_bucket
        self._current_temp = session_info.track_temp_bucket
        self._restart_fastest_lap_search()

        if previous_session_info is not None:
            logger.debug(f"Session changed from {previous_session_info.session_type} to {session_info.session_type}")

    def on_weather_change(self, temperature_bucket: int, wetness_bucket: int, current_session: TelemetrySession) -> None:
        if self._current_wetness == wetness_bucket and self._current_temp == temperature_bucket:
            return
        self._current_wetness = wetness_bucket
        self._current_temp = temperature_bucket
        self._restart_fastest_lap_search()

    def on_tyre_changed(self, change: TyreChangeInfo, current_session: TelemetrySession) -> None:
        pass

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
        last_lap: SegmentedLap,
        player: PlayerTelemetry,
        drivers: DriverRegistry,
        last_lap_telemetry: PlayerTelemetryLap,
        current_session: TelemetrySession,
    ) -> None:
        if not last_lap_telemetry.is_complete:
            return

        reference_lap = track_info.reference_lap
        if reference_lap is None:
            # No reference lap means no report can be built; keep what we hold.
            return

        retained = RetainedLap(
            telemetry=last_lap_telemetry,
            reference_lap=reference_lap,
            track_info=track_info,
            session_info=current_session,
            wetness_bucket=self._current_wetness,
            temp_bucket=self._current_temp,
            game_context=self._game_context(),
        )

        if last_lap_telemetry.is_full_coverage:
            self._last_lap = retained

        if last_lap_telemetry.is_valid and last_lap_telemetry.lap_time_seconds < self._fastest_lap_time:
            self._fastest_lap_time = last_lap_telemetry.lap_time_seconds
            self._fastest_lap = retained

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

    def on_session_end(
        self,
        session_info: TelemetrySession,
        track_info: SegmentedTrack,
        previous_session_info: Optional[TelemetrySession] = None,
    ) -> None:
        if previous_session_info is not None:
            logger.debug(f"Session ended: {session_info.session_type}, previous: {previous_session_info.session_type}")

    @property
    def has_last_lap_recommendation(self) -> bool:
        return self._last_lap is not None

    @property
    def has_fastest_lap_recommendation(self) -> bool:
        return self._fastest_lap is not None

    @property
    def last_lap_recommendation(self) -> List[str]:
        if self._last_lap is None:
            return []
        return self._last_lap.to_report(CAR_WIDTH_METERS)

    @property
    def fastest_lap_recommendation(self) -> List[str]:
        if self._fastest_lap is None:
            return []
        return self._fastest_lap.to_report(CAR_WIDTH_METERS)
