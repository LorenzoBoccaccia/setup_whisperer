# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations
from typing import TYPE_CHECKING, List, Dict, Optional
from models.session import SessionStatus

if TYPE_CHECKING:
    from game_monitor.tracking.driver_registry import DriverRegistry
    from game_monitor.race_engineer import RaceEngineer
    from models.session import TelemetrySession
    from models.track import SegmentedTrack
    from coaching.pit_planner import RaceStrategy

class LiveDataDelegate:
    """Bridge between UI/Controller and the domain (DriverRegistry/RaceEngineer)."""

    def __init__(self, registry: DriverRegistry, engineer: RaceEngineer):
        self._registry = registry
        self._engineer = engineer

    def get_session(self) -> Optional[TelemetrySession]:
        return self._registry.get_session_info()

    def get_track_info(self) -> Optional[SegmentedTrack]:
        return self._registry.get_track_info()

    def get_session_status(self) -> SessionStatus:
        return self._registry.get_session_status()

    def get_pit_strategy(self) -> Optional[RaceStrategy]:
        return self._engineer.pit_strategy

    def get_fuel_multiplier(self) -> float:
        return self._engineer.fuel_multiplier

    def get_tire_multiplier(self) -> float:
        return self._engineer.tire_multiplier

    def set_fuel_multiplier(self, value: float) -> None:
        self._engineer.set_fuel_multiplier(value)

    def set_tire_multiplier(self, value: float) -> None:
        self._engineer.set_tire_multiplier(value)

    def recalculate_pit_strategy(self) -> None:
        session = self._registry.get_session_info()
        if session is None:
            raise RuntimeError("Cannot recalculate strategy: no active session")
        self._engineer.recalculate_pit_strategy_from_ui(session)

    def has_last_lap_recommendation(self) -> bool:
        return self._engineer.telemetry_coach.has_last_lap_recommendation

    def has_fast_lap_recommendation(self) -> bool:
        return self._engineer.telemetry_coach.has_fastest_lap_recommendation

    def get_last_lap_recommendation(self) -> List[str]:
        return self._engineer.telemetry_coach.last_lap_recommendation or []

    def get_fast_lap_recommendation(self) -> List[str]:
        return self._engineer.telemetry_coach.fastest_lap_recommendation or []

    def get_available_voices(self) -> Dict[str, Dict]:
        return self._engineer.available_voices

    def get_current_voice_key(self) -> Optional[str]:
        return self._engineer.current_voice_key

    def set_voice(self, voice_key: str, announce: bool = False) -> None:
        self._engineer.set_voice(voice_key, announce=announce)

    def speak(self, text: str) -> None:
        self._engineer.speak(text)

    def switch_support_mode(self) -> None:
        self._engineer.switch_support_mode()
