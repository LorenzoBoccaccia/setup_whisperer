# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, List, Optional
from uuid import UUID

if TYPE_CHECKING:
    from .session_status import SessionFlag, SessionStatus


class SessionType(str, Enum):
    """The discipline a session belongs to.

    Hot-lap / time-attack / drift / drag variants fold into PRACTICE.
    """

    PRACTICE = "Practice"
    QUALIFYING = "Qualifying"
    RACE = "Race"


class RaceType(str, Enum):
    """Type of race format: lap-based or time-based."""

    LAP = "Lap"
    TIME = "Time"


@dataclass
class TelemetrySession:
    """Standardized session data from any simulator.

    Deliberately not frozen: the pit planner writes weather buckets in place and
    PooledDegradationSource re-reads them live. Change detection compares against
    a snapshot taken at store time instead (SessionStateManager.emit_session).
    """

    session_id: UUID
    simulator_name: str
    track_name: str
    track_length_meters: float
    status: SessionStatus
    flag: SessionFlag
    session_time_seconds: float
    track_wetness_bucket: int
    track_temp_bucket: int
    player_car_name: str
    player_car_class: str
    player_name: str
    driver_roster: Optional[List["SessionDriverEntry"]] = None
    total_laps: Optional[int] = None
    time_remaining_seconds: Optional[float] = None
    leader_lap: Optional[int] = None
    player_compound: Optional[str] = None
    race_type: Optional[RaceType] = None
    session_progress: Optional[float] = None
    session_total: Optional[float] = None
    overloaded_session_total: Optional[float] = None
    # Raw 0-100 track wetness the bucket above was derived from. The bucket
    # stays the coarse pooling/storage key; consumers fall back to it when this
    # is None (not every producer has a raw reading).
    track_wetness_percent: Optional[float] = None
    # The connector's answer to "should the on-track overlay be up right now?".
    # A per-sim presentation verdict, not a reading; distinct from
    # `player_in_pit`. Refreshed on every rebuild; defaults to hidden.
    show_overlay: bool = False
    # The connector's answer to "can the other cars on this session touch the
    # player's car?". False in a ghost session; True by default so silence does
    # not suppress collision warnings. Refreshed on every rebuild.
    cars_collide: bool = True

    @property
    def session_type(self) -> SessionType:
        """The discipline, derived from the status.

        Derived so a type/stage disagreement is not representable; NO_SESSION
        cannot land on a TelemetrySession.
        """
        return self.status.session_type


@dataclass
class SessionDriverEntry:
    """Pre-telemetry driver roster entry for pre-session visualization."""

    driver_id: str
    driver_name: str
    car_name: str
    class_uuid: UUID
    class_label: str
    race_position: Optional[int]
    is_player: bool

    @property
    def grid_order(self) -> tuple[int, str]:
        """Sort key placing entries with no assigned position last.

        An unassigned race_position is absence, not contradictory data; ties
        fall back to driver name for a stable order frame to frame.
        """
        if self.race_position is None:
            return (1, self.driver_name)
        return (0, f"{self.race_position:09d}")
