# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""A corrupt (sim-stamped) lap time must not gate out good laps.

A lap whose stored ``lap_time_seconds`` disagrees with its frame span (the game
stamped a different lap's short time onto these frames) is rejected as a
reference by ``_is_snapshot_usable`` and is never trusted by the best-time
gate; both gates use the same ``TelemetryLap.reference_shortfall`` predicate.
"""
from uuid import uuid4

from models.telemetry import DriverTelemetry, LapFrames, TelemetryLap, WheelCompoundData
from models.tracking import LapBucketKey, LapBucketSnapshot
from game_monitor.tracking.lap_bucket_store import LapBucketStore


TRACK_M = 4630.0


def _frame(t_ms: float, distance_m: float) -> DriverTelemetry:
    return DriverTelemetry(
        driver_id="p", is_player=True, car_name="Car", class_uuid=uuid4(), class_label="GT3",
        position_x=0.0, position_y=0.0, position_z=0.0, speed_kph=100.0, lap_progress=0.0,
        lap_distance_meters=distance_m, lap_number=1, is_valid_lap=True, is_in_pit=False,
        time_from_lap_start_ms=t_ms, session_time_s=0.0, velocity_x=0.0, velocity_y=0.0,
        velocity_z=0.0,
        wheel_compounds=[WheelCompoundData(index=i, tyre_compound="Medium") for i in range(4)],
    )


def _lap(lap_time_s: float, frames_span_s: float, *, first_m: float = 0.5) -> TelemetryLap:
    """A lap driven at constant speed from `first_m` to the line in `frames_span_s`."""
    count = 400
    distances = [first_m + (TRACK_M - first_m) * i / count for i in range(count)]
    return TelemetryLap(
        session_id=uuid4(), driver_id="p", lap_number=1, lap_time_seconds=lap_time_s,
        is_valid=True, is_full_coverage=True, car_name="Car", is_player=True,
        frames=LapFrames.of(DriverTelemetry, [_frame(frames_span_s * 1000.0 * d / TRACK_M, d) for d in distances]),
    )


def test_predicate_accepts_consistent_and_rejects_corrupt():
    assert _lap(105.5, 105.5).reference_shortfall(TRACK_M) is None
    assert "disagrees with its frames" in _lap(105.5, 115.0).reference_shortfall(TRACK_M)


def test_predicate_rejects_a_lap_recorded_from_midway():
    # The frames begin 3263 m in, the way a lap joined halfway round reads.
    assert "opened" in _lap(52.178, 52.178, first_m=3263.0).reference_shortfall(TRACK_M)


def test_snapshot_with_corrupt_best_is_not_usable():
    # A corrupt best lap is rejected as a reference before the coverage check;
    # it would otherwise also be trusted by the best-time gate, blocking
    # genuine laps.
    key = LapBucketKey(
        simulator="Sim", track="T", layout_length_m=4630.0, car="Car",
        wetness_bucket=0, temperature_bucket=0, tyre_compound="Medium",
    )
    store = LapBucketStore(persist=False)
    corrupt = LapBucketSnapshot(key=key, tyre_compound="Medium")
    corrupt.top_laps = [_lap(105.5, 115.0)]
    assert store._is_snapshot_usable(key, corrupt) is False
