# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Iterable, Optional

from models.session import TelemetrySession
from models.telemetry import DriverTelemetry, PlayerTelemetry, PlayerTelemetryLap


@dataclass(frozen=True)
class SegmentData:
    segment_index: int
    elapsed_seconds: float
    player_driver_id: str
    player: DriverTelemetry
    drivers: Mapping[str, DriverTelemetry]
    average_speed: Optional[float] = None
    warning_flags: Optional[Iterable[str]] = None


@dataclass(frozen=True)
class SessionStateChange:
    current: TelemetrySession
    previous: Optional[TelemetrySession] = None


@dataclass(frozen=True)
class WeatherInfo:
    track_wetness: int  # 0-100
    air_temp_celsius: Optional[float] = None
    track_temp_celsius: Optional[float] = None
    wetness_bucket: Optional[int] = None
    temperature_bucket: Optional[int] = None


@dataclass(frozen=True)
class PlayerCarInfo:
    car_name: str


@dataclass(frozen=True)
class TyreChangeInfo:
    compound: str
    previous_compound: Optional[str] = None


@dataclass(frozen=True)
class PitEntryData:
    player: PlayerTelemetry
    session_id: str
    lap_number: int
    is_teleport: bool = False


@dataclass(frozen=True)
class PitExitData:
    player: PlayerTelemetry
    session_id: str
    lap_number: int


@dataclass
class PlayerFrameUpdateEvent:
    player: PlayerTelemetry
    player_current_lap: PlayerTelemetryLap
    player_previous_lap: PlayerTelemetryLap | None
    session: TelemetrySession


@dataclass
class PlayerCarChangedEvent:
    player_car: PlayerCarInfo
    session: TelemetrySession


@dataclass
class TyreChangedEvent:
    session_change: SessionStateChange


@dataclass
class WeatherChangedEvent:
    session_change: SessionStateChange


@dataclass
class SessionChangeEvent:
    current_session: TelemetrySession
    previous_session: TelemetrySession | None
    reason: str


@dataclass
class SessionEndEvent:
    current_session: TelemetrySession
    previous_session: TelemetrySession | None


@dataclass
class PitEntryEvent:
    data: PitEntryData
    session: TelemetrySession


@dataclass
class PitExitEvent:
    data: PitExitData
    session: TelemetrySession
