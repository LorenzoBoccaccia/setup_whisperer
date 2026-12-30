# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations
from typing import List, Optional, TYPE_CHECKING
from coaching.coach_base import ICoachBase, CoachLapSnapshot
from models.track import SectorBenchmark, SegmentedTrack, SegmentedLap
from models.session import TelemetrySession
from models.telemetry import PlayerTelemetry, PlayerTelemetryLap
from models.events import TyreChangeInfo

if TYPE_CHECKING:
    from game_monitor.tracking.driver_registry import DriverRegistry


class CoachGroup(ICoachBase):
    """Several coaches presented as one; a subclass may override hooks to filter them."""

    def __init__(self, members: List[ICoachBase]):
        self.members = members

    def on_sector_change(
        self,
        track_info: SegmentedTrack,
        benchmark: SectorBenchmark,
        player: PlayerTelemetry,
        drivers: DriverRegistry,
        current_session: TelemetrySession,
    ) -> None:
        for coach in self.members:
            coach.on_sector_change(track_info, benchmark, player, drivers, current_session)

    def on_session_change(
        self,
        session_info: TelemetrySession,
        track_info: SegmentedTrack,
        reason: str,
        previous_session_info: Optional[TelemetrySession] = None,
    ) -> None:
        for coach in self.members:
            coach.on_session_change(session_info, track_info, reason, previous_session_info)

    def on_session_update(
        self,
        session_info: TelemetrySession,
        track_info: SegmentedTrack,
        reason: str,
    ) -> None:
        for coach in self.members:
            coach.on_session_update(session_info, track_info, reason)

    def on_weather_change(self, temperature_bucket: int, wetness_bucket: int, current_session: TelemetrySession) -> None:
        for coach in self.members:
            coach.on_weather_change(temperature_bucket, wetness_bucket, current_session)

    def on_tyre_changed(self, change: TyreChangeInfo, current_session: TelemetrySession) -> None:
        for coach in self.members:
            coach.on_tyre_changed(change, current_session)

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
        for coach in self.members:
            coach.before_graphic_update(track_info, laps, drivers, player, player_current_lap, player_previous_lap, current_session)

    def on_player_telemetry_update(
        self,
        track_info: SegmentedTrack,
        player: PlayerTelemetry,
        drivers: DriverRegistry,
        current_session: TelemetrySession,
    ) -> None:
        for coach in self.members:
            coach.on_player_telemetry_update(track_info, player, drivers, current_session)

    def on_player_lap_completed(
        self,
        track_info: SegmentedTrack,
        last_lap: SegmentedLap,
        player: PlayerTelemetry,
        drivers: DriverRegistry,
        last_lap_telemetry: PlayerTelemetryLap,
        current_session: TelemetrySession,
    ) -> None:
        for coach in self.members:
            coach.on_player_lap_completed(track_info, last_lap, player, drivers, last_lap_telemetry, current_session)

    def on_pit_entry(self, session_info, track_info: SegmentedTrack, player: PlayerTelemetry, is_teleport: bool) -> None:
        for coach in self.members:
            coach.on_pit_entry(session_info, track_info, player, is_teleport)

    def on_pit_exit(self, session_info, track_info: SegmentedTrack, player: PlayerTelemetry) -> None:
        for coach in self.members:
            coach.on_pit_exit(session_info, track_info, player)

    def on_session_end(self, session_info: TelemetrySession, track_info: SegmentedTrack, previous_session_info: Optional[TelemetrySession] = None) -> None:
        for coach in self.members:
            coach.on_session_end(session_info, track_info, previous_session_info)
