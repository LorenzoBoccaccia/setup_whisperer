# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations
from models.session import TelemetrySession

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from models.coaching import CoachLapSnapshot
from models.events import TyreChangeInfo
from models.session import TelemetrySession as SessionState
from models.telemetry import PlayerTelemetry, PlayerTelemetryLap
from models.track import SectorBenchmark, SegmentedLap, SegmentedTrack

if TYPE_CHECKING:
    from game_monitor.tracking.driver_registry import DriverRegistry


__all__ = ["ICoachBase", "CoachLapSnapshot"]


class ICoachBase(ABC):
    """Coach interface; implementations should not cache external data."""

    @abstractmethod
    def on_session_change(
        self,
        session_info: SessionState,
        track_info: SegmentedTrack,
        reason: str,
        previous_session_info: SessionState | None = None,
    ) -> None:
        raise NotImplementedError

    def on_session_update(
        self,
        session_info: SessionState,
        track_info: SegmentedTrack,
        reason: str,
    ) -> None:
        """Called when the same session changes (lifecycle status or a watched field arrives).

        Separate from ``on_session_change`` so the expensive new-session path runs once.
        Default no-op for coaches without lifecycle gating.
        """
        return

    @abstractmethod
    def on_weather_change(self, temperature_bucket: int, wetness_bucket: int, current_session: TelemetrySession) -> None:
        raise NotImplementedError

    @abstractmethod
    def on_tyre_changed(self, change: TyreChangeInfo, current_session: TelemetrySession) -> None:
        raise NotImplementedError

    @abstractmethod
    def before_graphic_update(
        self,
        track_info: SegmentedTrack,
        laps: CoachLapSnapshot,
        drivers: DriverRegistry,
        player: PlayerTelemetry,
        player_current_lap: PlayerTelemetryLap,
        player_previous_lap: PlayerTelemetryLap | None,
        current_session: TelemetrySession,
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    def on_player_telemetry_update(
        self,
        track_info: SegmentedTrack,
        player: PlayerTelemetry,
        drivers: DriverRegistry,
        current_session: TelemetrySession,
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    def on_sector_change(
        self,
        track_info: SegmentedTrack,
        benchmark: SectorBenchmark,
        player: PlayerTelemetry,
        drivers: DriverRegistry,
        current_session: TelemetrySession,
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    def on_player_lap_completed(
        self,
        track_info: SegmentedTrack,
        last_lap: SegmentedLap,
        player: PlayerTelemetry,
        drivers: DriverRegistry,
        last_lap_telemetry: PlayerTelemetryLap,
        current_session: TelemetrySession,
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    def on_pit_entry(
        self,
        session_info: TelemetrySession,
        track_info: SegmentedTrack,
        player: PlayerTelemetry,
        is_teleport: bool,
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    def on_pit_exit(
        self,
        session_info: TelemetrySession,
        track_info: SegmentedTrack,
        player: PlayerTelemetry,
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    def on_session_end(self, session_info: SessionState, track_info: SegmentedTrack, previous_session_info: SessionState | None = None) -> None:
        """Called when session ends (disconnect, race end, game crash, or session change)."""
        raise NotImplementedError
