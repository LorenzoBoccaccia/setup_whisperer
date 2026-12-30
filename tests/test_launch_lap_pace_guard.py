# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Launch-procedure (lap 0) laps must not pollute race pace in the timing tower.

LMU races start with a launch procedure: cars drive from their grid slot to the
start/finish line before the green flag. The sim stamps that partial as
``lap_number == 0`` with a grid-slot-to-line time (0.4s for a car on the line,
up to ~20s for one at the back). That is not real pace, so it must be excluded
from the LAST/BEST columns even though the tower otherwise shows unvalidated
full racing laps at face value.
"""
from types import SimpleNamespace

from game_monitor.events.driver_performance import DriverPerformance
from game_monitor.tracking.driver_registry import DriverRegistry
from models.driver import DriverLapStats
from models.session import SessionType


def _lap(lap_number, lap_time_seconds, *, is_valid=True,
         pit_entry=False, pit_exit=False, teleport_to_pit=False):
    return DriverLapStats(
        lap_number=lap_number,
        lap_time_seconds=lap_time_seconds,
        is_valid=is_valid,
        pit_entry=pit_entry,
        pit_exit=pit_exit,
        teleport_to_pit=teleport_to_pit,
    )


def test_launch_lap_is_not_a_counted_race_lap():
    # The launch partial: lap 0, absurdly fast, not a pit/teleport lap.
    launch = _lap(0, 0.437)
    assert launch.is_counted_race_lap is False
    # A real flying lap counts.
    assert _lap(1, 92.5).is_counted_race_lap is True


def test_best_race_lap_ignores_launch_lap():
    perf = DriverPerformance()
    perf.record_lap(_lap(0, 0.437))   # launch partial
    perf.record_lap(_lap(1, 92.5))
    perf.record_lap(_lap(2, 91.8))
    # Without the guard best_race_lap() would return 0.437 (the min).
    assert perf.best_race_lap() == 91.8


def test_populate_lap_times_race_excludes_launch_lap():
    registry = DriverRegistry(track_length_m=3510.0)
    driver_id = "driver-1"
    perf = DriverPerformance()
    perf.record_lap(_lap(0, 15.717))  # launch partial, reported by the sim
    perf.record_lap(_lap(1, 92.5))    # first real racing lap
    registry._driver_performance[driver_id] = perf

    telemetry = SimpleNamespace(
        driver_id=driver_id, last_lap_time=None, best_lap_time=None,
    )
    session = SimpleNamespace(session_type=SessionType.RACE)

    registry._populate_lap_times(telemetry, session)

    # Both columns show the real lap, never the launch partial.
    assert telemetry.last_lap_time == 92.5
    assert telemetry.best_lap_time == 92.5


def test_populate_lap_times_race_blank_until_first_real_lap():
    # Only the launch lap exists so far: the tower shows nothing, not 15.7s.
    registry = DriverRegistry(track_length_m=3510.0)
    driver_id = "driver-1"
    perf = DriverPerformance()
    perf.record_lap(_lap(0, 15.717))
    registry._driver_performance[driver_id] = perf

    telemetry = SimpleNamespace(
        driver_id=driver_id, last_lap_time=None, best_lap_time=None,
    )
    session = SimpleNamespace(session_type=SessionType.RACE)

    registry._populate_lap_times(telemetry, session)

    assert telemetry.last_lap_time is None
    assert telemetry.best_lap_time is None
