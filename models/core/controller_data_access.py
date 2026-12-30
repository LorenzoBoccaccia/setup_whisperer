# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from threading import RLock

from models.session import TelemetrySession
from models.telemetry import DriverTelemetry, PlayerTelemetryLap
from models.track import SegmentedTrack
from models.session import SessionStatus


@dataclass(frozen=True)
class LapDataSnapshot:
    player_current_lap: PlayerTelemetryLap | None = None
    player_previous_lap: PlayerTelemetryLap | None = None


@dataclass(frozen=True)
class ControllerSnapshot:
    """Unified immutable snapshot of controller state for UI consumption."""
    drivers: Mapping[str, DriverTelemetry] = field(default_factory=dict)
    session: TelemetrySession | None = None
    track: SegmentedTrack | None = None
    laps: LapDataSnapshot = field(default_factory=LapDataSnapshot)
    session_status: SessionStatus = SessionStatus.NO_SESSION


@dataclass(frozen=True)
class UISnapshot:
    """Snapshot for UI read access."""
    drivers: Mapping[str, DriverTelemetry] = field(default_factory=dict)
    session: TelemetrySession | None = None
    track: SegmentedTrack | None = None
    laps: LapDataSnapshot = field(default_factory=LapDataSnapshot)
    session_status: SessionStatus = SessionStatus.NO_SESSION


class ControllerDataAccess:
    """Thread-safe read-only data surface for UI consumers.

    Stores snapshots populated by the controller polling loop, guarded by
    per-domain locks for drivers/laps, session, track and session status.
    """

    def __init__(self) -> None:
        self._drivers_lock = RLock()
        self._session_lock = RLock()
        self._track_lock = RLock()
        self._session_status_lock = RLock()

        self._drivers: Mapping[str, DriverTelemetry] = {}
        self._session_info: TelemetrySession | None = None
        self._track_info: SegmentedTrack | None = None
        self._lap_data: LapDataSnapshot = LapDataSnapshot()
        self._session_status: SessionStatus = SessionStatus.NO_SESSION

    def set_driver_snapshot(self, driver_index: Mapping[str, DriverTelemetry] | None) -> None:
        """Store the DriverRegistry index by reference (no dict copy)."""
        with self._drivers_lock:
            self._drivers = driver_index if driver_index is not None else {}

    def set_session_info(self, session_info: TelemetrySession | None) -> None:
        with self._session_lock:
            self._session_info = session_info

    def set_track_info(self, track_info: SegmentedTrack | None) -> None:
        with self._track_lock:
            self._track_info = track_info

    def set_last_lap_data(
        self,
        player_current_lap: PlayerTelemetryLap | None,
        player_previous_lap: PlayerTelemetryLap | None,
    ) -> None:
        with self._drivers_lock:
            self._lap_data = LapDataSnapshot(
                player_current_lap=player_current_lap,
                player_previous_lap=player_previous_lap,
            )

    def set_session_status(self, session_status: SessionStatus) -> None:
        if not isinstance(session_status, SessionStatus):
            raise ValueError("session_status must be a SessionStatus")
        with self._session_status_lock:
            self._session_status = session_status

    def get_driver_snapshot(self) -> Mapping[str, DriverTelemetry]:
        """Return the live DriverRegistry index by reference (no dict copy)."""
        with self._drivers_lock:
            return self._drivers

    def get_session_info(self) -> TelemetrySession | None:
        with self._session_lock:
            return self._session_info

    def get_track_info(self) -> SegmentedTrack | None:
        with self._track_lock:
            return self._track_info

    def get_last_lap_data(self) -> LapDataSnapshot:
        with self._drivers_lock:
            return self._lap_data

    def get_session_status(self) -> SessionStatus:
        with self._session_status_lock:
            return self._session_status

    def get_snapshot(self) -> ControllerSnapshot:
        """Get unified immutable snapshot of all controller state.

        Acquires all domain locks for consistency across data surfaces.
        """
        with self._drivers_lock:
            with self._session_lock:
                with self._track_lock:
                    with self._session_status_lock:
                        return ControllerSnapshot(
                            drivers=self._drivers,
                            session=self._session_info,
                            track=self._track_info,
                            laps=self._lap_data,
                            session_status=self._session_status,
                        )

    def get_ui_data(self) -> UISnapshot:
        """Get unified immutable snapshot of all controller state, typed for UI consumers."""
        with self._drivers_lock:
            with self._session_lock:
                with self._track_lock:
                    with self._session_status_lock:
                        return UISnapshot(
                            drivers=self._drivers,
                            session=self._session_info,
                            track=self._track_info,
                            laps=self._lap_data,
                            session_status=self._session_status,
                        )


