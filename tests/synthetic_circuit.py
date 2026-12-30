# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""A two-corner circuit driven at the limit, recorded the way a sim records it.

A stadium: two straights joined by two hairpins whose curvature builds to an
apex and eases off again, so the car trail-brakes in and accelerates out. The
start/finish line sits on the straight inside the braking zone for the first
hairpin, so the sector that holds that corner straddles the line, as Road
Atlanta's T1 does. The lap is simulated from grip, braking and power limits and
sampled at 50 Hz into PlayerTelemetry frames; `quirks` reproduce what real sims
publish at the line.
"""

import math
from dataclasses import dataclass
from typing import List, Tuple
from uuid import uuid4

import numpy as np

from models.telemetry import LapFrames, PlayerTelemetry, PlayerTelemetryLap, WheelData
from utils.constants import STANDARD_GRAVITY_MS2

PATH_LENGTH_M = 1380.0
STRAIGHT_M = 500.0
HAIRPIN_M = (PATH_LENGTH_M - 2.0 * STRAIGHT_M) / 2.0
# Where the line sits along the path: 100 m before the first hairpin.
LINE_AT_PATH_M = STRAIGHT_M - 100.0
FRAME_INTERVAL_S = 0.02
WHEELBASE_M = 2.7
_GRID_M = 0.25
_CLASS_UUID = uuid4()


def _curvature(path_m: np.ndarray) -> np.ndarray:
    """Half a sine wave of curvature per hairpin, turning exactly 180 degrees."""
    into_lap = np.mod(path_m, PATH_LENGTH_M)
    into_straight_pair = np.mod(into_lap, STRAIGHT_M + HAIRPIN_M) - STRAIGHT_M
    peak = math.pi * math.pi / (2.0 * HAIRPIN_M)
    return np.where(into_straight_pair > 0, peak * np.sin(math.pi * into_straight_pair / HAIRPIN_M), 0.0)


_PATH_GRID = np.arange(0.0, PATH_LENGTH_M + _GRID_M, _GRID_M)
_HEADING = np.concatenate([[0.0], np.cumsum(_curvature(_PATH_GRID[1:] - _GRID_M / 2.0) * _GRID_M)])
_PATH_X = np.concatenate([[0.0], np.cumsum(np.cos(_HEADING[:-1] + np.diff(_HEADING) / 2.0) * _GRID_M)])
_PATH_Z = np.concatenate([[0.0], np.cumsum(np.sin(_HEADING[:-1] + np.diff(_HEADING) / 2.0) * _GRID_M)])


@dataclass(frozen=True)
class Driver:
    lateral_grip: float = 15.0
    braking: float = 8.0
    power: float = 300.0


@dataclass(frozen=True)
class Quirks:
    """How the sim stamps frames around the line.

    first_frame_time_s: the first frame of the lap arrives this late, with its
        distance still reset to zero (LMU AI cars).
    tail_m: the frames run on past the lap length before the lap number
        changes, stopping this far past it (negative: they stop short).
    stuck_frames: extra frames repeating the last distance (LMU AI cars).
    wrapped_frames: closing frames whose distance already wrapped to zero
        while the lap number had not yet changed (AC).
    glitch_back_m: one frame near the end reads this much further back.
    """

    first_frame_time_s: float = 0.007
    tail_m: float = -0.5
    stuck_frames: int = 0
    wrapped_frames: int = 0
    glitch_back_m: float = 0.0


def _path_point(path_m: float) -> Tuple[float, float, float]:
    """(x, z, curvature) at a distance along the path."""
    p = path_m % PATH_LENGTH_M
    return (
        float(np.interp(p, _PATH_GRID, _PATH_X)),
        float(np.interp(p, _PATH_GRID, _PATH_Z)),
        float(_curvature(np.array([p]))[0]),
    )


def _speed_profile(driver: Driver) -> Tuple[np.ndarray, np.ndarray]:
    """Lap distance grid from the line and the limit speed along it."""
    distances = np.arange(0.0, PATH_LENGTH_M + _GRID_M, _GRID_M)
    curvature = _curvature(LINE_AT_PATH_M + distances)
    limit = np.minimum(np.sqrt(driver.lateral_grip / np.maximum(curvature, 1e-9)), 120.0)
    # Three laps back to back, keeping the middle one, so the lap closes on itself.
    tiled = np.tile(limit[:-1], 3)
    speeds = tiled.copy()
    for i in range(1, speeds.size):
        v = speeds[i - 1]
        accel = min(8.0, driver.power / max(v, 1.0)) - 0.0004 * v * v
        speeds[i] = min(tiled[i], math.sqrt(max(v * v + 2.0 * accel * _GRID_M, 0.0)))
    for i in range(speeds.size - 2, -1, -1):
        speeds[i] = min(speeds[i], math.sqrt(speeds[i + 1] ** 2 + 2.0 * driver.braking * _GRID_M))
    middle = speeds[limit.size - 1 : 2 * (limit.size - 1) + 1]
    return distances, middle


def _frame(time_s: float, distance_m: float, speed_ms: float, accel_ms2: float) -> PlayerTelemetry:
    """A frame of the car on the path.

    The path turns from +x towards +z, which in the connectors' frame is a
    right-hand turn: the car is pulled to its right and the front wheels point
    right.
    """
    x, z, curvature = _path_point(LINE_AT_PATH_M + distance_m)
    lateral = speed_ms * speed_ms * curvature
    wheels = [
        WheelData(
            index=idx,
            tyre_overall_temp_celsius=80.0 + lateral * (1.0 if idx % 2 == 0 else 0.5),
            brake_temp_celsius=400.0 - 5.0 * accel_ms2,
            tyre_pressure_kpa=180.0,
            suspension_travel_mm=30.0 + (0.8 if idx % 2 == 0 else -0.8) * lateral - 0.5 * accel_ms2,
            slip_ratio=0.0,
            slip_angle_rad=0.004 * lateral,
            rps=speed_ms / 0.33,
            steer_angle_rad=-math.atan(WHEELBASE_M * curvature) if idx < 2 else 0.0,
        )
        for idx in range(4)
    ]
    return PlayerTelemetry(
        driver_id="player",
        is_player=True,
        car_name="Synthetic GT3",
        class_uuid=_CLASS_UUID,
        class_label="GT3",
        position_x=x,
        position_y=0.0,
        position_z=z,
        speed_kph=speed_ms * 3.6,
        lap_progress=min(distance_m / PATH_LENGTH_M, 1.0),
        lap_distance_meters=distance_m,
        lap_number=3,
        is_valid_lap=True,
        is_in_pit=False,
        time_from_lap_start_ms=time_s * 1000.0,
        session_time_s=100.0 + time_s,
        velocity_x=0.0,
        velocity_y=0.0,
        velocity_z=0.0,
        wheel_compounds=[],
        ride_height_front_mm=50.0 + 1.2 * accel_ms2,
        ride_height_rear_mm=60.0 - 0.8 * accel_ms2,
        wheels=wheels,
        longitudinal_g=accel_ms2 / STANDARD_GRAVITY_MS2,
        lateral_g=-lateral / STANDARD_GRAVITY_MS2,
        yaw_rate_rad_s=-speed_ms * curvature,
    )


def drive_lap(driver: Driver = Driver(), quirks: Quirks = Quirks(), lap_time_scale: float = 1.0) -> PlayerTelemetryLap:
    """One lap from the line to the line.

    `lap_time_scale` stamps the lap with a recorded time that disagrees with
    its own frames by that factor, as a stale sim lap time does.
    """
    distances, speeds = _speed_profile(driver)
    times = np.concatenate([[0.0], np.cumsum(_GRID_M / ((speeds[1:] + speeds[:-1]) / 2.0))])
    lap_time_s = float(times[-1])
    end_time_s = float(np.interp(PATH_LENGTH_M + quirks.tail_m, distances, times, right=np.nan))
    if math.isnan(end_time_s):
        end_time_s = lap_time_s + quirks.tail_m / float(speeds[-1])

    frames: List[PlayerTelemetry] = []
    time_s = quirks.first_frame_time_s
    while time_s <= end_time_s + 1e-9:
        distance = float(np.interp(time_s, times, distances, right=PATH_LENGTH_M + (time_s - lap_time_s) * speeds[-1]))
        speed = float(np.interp(time_s, times, speeds))
        accel = float(np.interp(distance % PATH_LENGTH_M, distances[1:], np.diff(speeds * speeds) / (2.0 * _GRID_M)))
        frames.append(_frame(time_s, distance, speed, accel))
        time_s += FRAME_INTERVAL_S
    frames[0].lap_distance_meters = 0.0

    last = frames[-1]
    for k in range(1, quirks.stuck_frames + 1):
        stuck = _frame(last.time_from_lap_start_ms / 1000.0 + k * FRAME_INTERVAL_S, last.lap_distance_meters, last.speed_kph / 3.6, 0.0)
        frames.append(stuck)
    for k in range(1, quirks.wrapped_frames + 1):
        t = last.time_from_lap_start_ms / 1000.0 + k * FRAME_INTERVAL_S
        wrapped = _frame(t, last.lap_distance_meters + k * FRAME_INTERVAL_S * last.speed_kph / 3.6, last.speed_kph / 3.6, 0.0)
        wrapped.lap_distance_meters -= PATH_LENGTH_M
        frames.append(wrapped)
    if quirks.glitch_back_m:
        frames[-3].lap_distance_meters -= quirks.glitch_back_m

    return PlayerTelemetryLap(
        session_id=uuid4(),
        driver_id="player",
        lap_number=3,
        lap_time_seconds=lap_time_s * lap_time_scale,
        is_valid=True,
        is_full_coverage=True,
        car_name="Synthetic GT3",
        is_player=True,
        frames=LapFrames.of(PlayerTelemetry, frames),
        is_complete=True,
    )
