# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

from models.driver import DriverLapStats

__all__ = ["DriverLapStats", "DriverPerformance"]


class DriverPerformance:

    def __init__(self) -> None:
        self.laps: list[DriverLapStats] = []

    def record_lap(self, lap: DriverLapStats) -> None:
        self.laps.append(lap)

    def best_valid_lap(self) -> float | None:
        valid_laps = [
            lap.lap_time_seconds
            for lap in self.laps
            if lap.is_valid
        ]
        return min(valid_laps) if valid_laps else None

    def best_race_lap(self) -> float | None:
        """Get the fastest lap time for race sessions, ignoring validity but excluding pit/teleport/launch laps."""
        race_laps = [
            lap.lap_time_seconds
            for lap in self.laps
            if lap.is_counted_race_lap
        ]
        return min(race_laps) if race_laps else None
