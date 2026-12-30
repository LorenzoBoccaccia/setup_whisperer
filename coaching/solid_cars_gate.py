# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations
from typing import Optional, TYPE_CHECKING
from coaching.coach_base import CoachLapSnapshot
from coaching.coach_group import CoachGroup
from models.track import SectorBenchmark, SegmentedTrack, SegmentedLap
from models.session import TelemetrySession
from models.telemetry import PlayerTelemetry, PlayerTelemetryLap

if TYPE_CHECKING:
    from game_monitor.tracking.driver_registry import DriverRegistry


class SolidCarsGate(CoachGroup):
    """Coaches about other cars, silent in ghost sessions where cars cannot collide.

    Only car-on-track hooks are gated on ``TelemetrySession.cars_collide``; session
    and tyre hooks still reach members.
    """

    def on_sector_change(
        self,
        track_info: SegmentedTrack,
        benchmark: SectorBenchmark,
        player: PlayerTelemetry,
        drivers: DriverRegistry,
        current_session: TelemetrySession,
    ) -> None:
        if current_session.cars_collide:
            super().on_sector_change(track_info, benchmark, player, drivers, current_session)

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
        if current_session.cars_collide:
            super().before_graphic_update(
                track_info, laps, drivers, player, player_current_lap, player_previous_lap, current_session
            )

    def on_player_telemetry_update(
        self,
        track_info: SegmentedTrack,
        player: PlayerTelemetry,
        drivers: DriverRegistry,
        current_session: TelemetrySession,
    ) -> None:
        if current_session.cars_collide:
            super().on_player_telemetry_update(track_info, player, drivers, current_session)

    def on_player_lap_completed(
        self,
        track_info: SegmentedTrack,
        last_lap: SegmentedLap,
        player: PlayerTelemetry,
        drivers: DriverRegistry,
        last_lap_telemetry: PlayerTelemetryLap,
        current_session: TelemetrySession,
    ) -> None:
        if current_session.cars_collide:
            super().on_player_lap_completed(track_info, last_lap, player, drivers, last_lap_telemetry, current_session)
