# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from models.telemetry import TelemetryLap


@dataclass
class DriverLapStats:
    """Lightweight lap data for performance tracking."""
    lap_number: int
    lap_time_seconds: float
    is_valid: bool
    pit_entry: bool
    pit_exit: bool
    teleport_to_pit: bool

    @classmethod
    def teleported_to_pit(cls, lap: TelemetryLap) -> DriverLapStats:
        """The lap a car left by teleporting to the pits: an in-lap that never counts."""
        first_frame = lap.frames[0]
        return cls(
            lap_number=lap.lap_number,
            lap_time_seconds=(lap.latest_frame.time_from_lap_start_ms - first_frame.time_from_lap_start_ms) / 1000.0,
            is_valid=False,
            pit_entry=True,
            pit_exit=first_frame.is_in_pit,
            teleport_to_pit=True,
        )

    @property
    def is_counted_race_lap(self) -> bool:
        """True when this lap counts as race pace in the timing tower.

        Excludes in/out and teleport laps plus pre-green laps (non-positive
        lap_number, e.g. LMU's grid-slot-to-line launch). Validity is
        deliberately not checked here.
        """
        return (
            self.lap_number > 0
            and not self.pit_entry
            and not self.pit_exit
            and not self.teleport_to_pit
        )