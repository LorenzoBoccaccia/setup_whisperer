# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations
from typing import Protocol, Optional, List, Dict, TYPE_CHECKING
from models.session import SessionStatus

if TYPE_CHECKING:
    from models.session import TelemetrySession
    from models.track import SegmentedTrack
    from coaching.pit_planner import RaceStrategy

class IDataDelegate(Protocol):
    """Single access point for UI-driven data access between Controller and data sources."""

    def get_session(self) -> Optional[TelemetrySession]:
        ...

    def get_track_info(self) -> Optional[SegmentedTrack]:
        ...

    def get_session_status(self) -> SessionStatus:
        ...

    def get_pit_strategy(self) -> Optional[RaceStrategy]:
        ...

    def get_fuel_multiplier(self) -> float:
        ...

    def get_tire_multiplier(self) -> float:
        ...

    def set_fuel_multiplier(self, value: float) -> None:
        ...

    def set_tire_multiplier(self, value: float) -> None:
        ...

    def recalculate_pit_strategy(self) -> None:
        ...

    def has_last_lap_recommendation(self) -> bool:
        ...

    def has_fast_lap_recommendation(self) -> bool:
        ...

    def get_last_lap_recommendation(self) -> List[str]:
        ...

    def get_fast_lap_recommendation(self) -> List[str]:
        ...

    def get_available_voices(self) -> Dict[str, Dict]:
        ...

    def get_current_voice_key(self) -> Optional[str]:
        ...

    def set_voice(self, voice_key: str, announce: bool = False) -> None:
        ...

    def speak(self, text: str) -> None:
        ...

    def switch_support_mode(self) -> None:
        ...


class NullDataDelegate:
    """Null IDataDelegate for when no session is active.

    Returns safe defaults for reads and raises for writes.
    """

    def get_session(self) -> Optional[TelemetrySession]:
        return None

    def get_track_info(self) -> Optional[SegmentedTrack]:
        return None

    def get_session_status(self) -> SessionStatus:
        return SessionStatus.NO_SESSION

    def get_pit_strategy(self) -> Optional[RaceStrategy]:
        return None

    def get_fuel_multiplier(self) -> float:
        return 1.0

    def get_tire_multiplier(self) -> float:
        return 1.0

    def set_fuel_multiplier(self, value: float) -> None:
        raise RuntimeError("Cannot set fuel multiplier: no active session")

    def set_tire_multiplier(self, value: float) -> None:
        raise RuntimeError("Cannot set tire multiplier: no active session")

    def recalculate_pit_strategy(self) -> None:
        raise RuntimeError("Cannot recalculate strategy: no active session")

    def has_last_lap_recommendation(self) -> bool:
        return False

    def has_fast_lap_recommendation(self) -> bool:
        return False

    def get_last_lap_recommendation(self) -> List[str]:
        return []

    def get_fast_lap_recommendation(self) -> List[str]:
        return []

    def get_available_voices(self) -> Dict[str, Dict]:
        return {}

    def get_current_voice_key(self) -> Optional[str]:
        return None

    def set_voice(self, voice_key: str, announce: bool = False) -> None:
        raise RuntimeError("Cannot set voice: no active session")

    def speak(self, text: str) -> None:
        pass

    def switch_support_mode(self) -> None:
        raise RuntimeError("Cannot switch mode: no active session")
