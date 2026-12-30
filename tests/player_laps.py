# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Real player frames and laps, for tests that care about only a few of their fields."""

from typing import Iterable
from uuid import uuid4

from models.telemetry import LapFrames, PlayerTelemetry, PlayerTelemetryLap

CLASS_UUID = uuid4()


def player_frame(**fields) -> PlayerTelemetry:
    """A player frame: the fields given, over a car standing still on the line."""
    return PlayerTelemetry(
        **{
            "driver_id": "player",
            "is_player": True,
            "car_name": "Car",
            "class_uuid": CLASS_UUID,
            "class_label": "GT3",
            "position_x": 0.0,
            "position_y": 0.0,
            "position_z": 0.0,
            "speed_kph": 0.0,
            "lap_progress": 0.0,
            "lap_distance_meters": 0.0,
            "lap_number": 1,
            "is_valid_lap": True,
            "is_in_pit": False,
            "time_from_lap_start_ms": 0.0,
            "session_time_s": 0.0,
            "velocity_x": 0.0,
            "velocity_y": 0.0,
            "velocity_z": 0.0,
            "wheel_compounds": [],
            "ride_height_front_mm": 50.0,
            "ride_height_rear_mm": 50.0,
            **fields,
        }
    )


def player_lap(frames: Iterable[PlayerTelemetry], **fields) -> PlayerTelemetryLap:
    """A completed lap of these frames, numbered and named after the first of them."""
    lap_frames = LapFrames.of(PlayerTelemetry, frames)
    first = lap_frames[0]
    return PlayerTelemetryLap(
        **{
            "session_id": uuid4(),
            "driver_id": first.driver_id,
            "lap_number": first.lap_number,
            "lap_time_seconds": 0.0,
            "is_valid": True,
            "is_full_coverage": True,
            "car_name": first.car_name,
            "is_player": True,
            "frames": lap_frames,
            "is_complete": True,
            **fields,
        }
    )
