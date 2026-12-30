# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

import math
import pytest
from hypothesis import given, strategies as st
from uuid import uuid4
from game_monitor.tracking.lap_validator import (
    LapValidator,
    flag_time_frame_mismatch,
    flag_implausible_avg_speed,
    LAP_TIME_FRAME_MISMATCH_TOLERANCE,
    IMPLAUSIBLE_AVG_SPEED_MARGIN,
    IMPLAUSIBLE_AVG_SPEED_MIN_COVERAGE,
    resolve_lap_time,
)
from models.telemetry import DriverTelemetry, LapFrames, TelemetryLap, WheelCompoundData

# Auxiliary strategy for generating valid float values avoiding NaN/Inf
valid_float = st.floats(allow_nan=False, allow_infinity=False, min_value=-1e6, max_value=1e6)
positive_float = st.floats(allow_nan=False, allow_infinity=False, min_value=0, max_value=1e6)
# Strategy for small positive time deltas (seconds)
# Must be > 0.001 to trigger jitter detection logic in LapValidator
delta_time_strategy = st.floats(min_value=0.002, max_value=1.0) 

# Strategy for velocity components. 
# We need total magnitude < 150m/s (teleport threshold). 
# If we set component max to 80, max mag is sqrt(3 * 80^2) = 138.5 m/s < 150.
velocity_strategy = st.floats(allow_nan=False, allow_infinity=False, min_value=-80.0, max_value=80.0)

def create_telemetry(
    time_ms, pos_x, pos_y, pos_z, 
    vel_x, vel_y, vel_z, 
    speed_kph,
    driver_id="driver_test"
):
    """Helper to create a valid DriverTelemetry object with specified physics state."""
    return DriverTelemetry(
        driver_id=driver_id,
        is_player=False,
        car_name="test_car",
        class_uuid=uuid4(),
        class_label="GT3",
        position_x=pos_x,
        position_y=pos_y,
        position_z=pos_z,
        speed_kph=speed_kph,
        lap_progress=0.5,
        lap_distance_meters=1000.0,
        lap_number=1,
        is_valid_lap=True,
        is_in_pit=False,
        time_from_lap_start_ms=time_ms,
        session_time_s=time_ms / 1000.0,
        velocity_x=vel_x,
        velocity_y=vel_y,
        velocity_z=vel_z,
        wheel_compounds=[WheelCompoundData(index=i, tyre_compound="s") for i in range(4)]
    )

@given(
    time_prev=positive_float,
    dt=delta_time_strategy,
    pos_x=valid_float, pos_y=valid_float, pos_z=valid_float,
    vel_x=velocity_strategy, vel_y=velocity_strategy, vel_z=velocity_strategy,
    base_speed_kph=positive_float
)
def test_detect_jitter_consistent_physics(time_prev, dt, pos_x, pos_y, pos_z, vel_x, vel_y, vel_z, base_speed_kph):
    """
    Test that mathematically consistent movement (within thresholds) is NOT detected as jitter.
    """
    validator = LapValidator()
    
    # Calculate velocity magnitude
    vel_mag = math.sqrt(vel_x**2 + vel_y**2 + vel_z**2)
    
    # Ensure speed_kph is consistent with velocity magnitude (at least vel_mag / 1.3 to avoid velocity_mismatch_high)
    # detection logic: velocity_mag_sq > (speed_ms * 1.3)^2  => mismatch
    # so we need: speed_ms * 1.3 >= velocity_mag  => speed_ms >= velocity_mag / 1.3
    min_speed_ms = vel_mag / 1.3
    speed_kph = max(base_speed_kph, min_speed_ms * 3.6 + 1.0) # +1.0 buffer
    
    prev = create_telemetry(
        time_ms=time_prev,
        pos_x=pos_x, pos_y=pos_y, pos_z=pos_z,
        vel_x=vel_x, vel_y=vel_y, vel_z=vel_z,
        speed_kph=speed_kph
    )
    
    # Simulate movement: new_pos = old_pos + velocity * dt
    dt_sec = dt
    time_curr = time_prev + (dt_sec * 1000.0)
    
    curr = create_telemetry(
        time_ms=time_curr,
        pos_x=pos_x + (vel_x * dt_sec),
        pos_y=pos_y + (vel_y * dt_sec),
        pos_z=pos_z + (vel_z * dt_sec),
        vel_x=vel_x, vel_y=vel_y, vel_z=vel_z,
        speed_kph=speed_kph
    )
    
    is_jitter, details = validator.detect_jitter(prev, curr)
    
    assert not is_jitter, f"Consistent movement detected as jitter. Details: {details}"

@given(
    time_prev=positive_float,
    dt=delta_time_strategy,
    pos_x=valid_float, pos_y=valid_float, pos_z=valid_float
)
def test_detect_teleport(time_prev, dt, pos_x, pos_y, pos_z):
    """
    Test that a large jump in position (teleport) IS detected as jitter.
    """
    validator = LapValidator()
    
    # Start at rest
    prev = create_telemetry(
        time_ms=time_prev,
        pos_x=pos_x, pos_y=pos_y, pos_z=pos_z,
        vel_x=0, vel_y=0, vel_z=0,
        speed_kph=0
    )
    
    # Teleport far away instantly
    # Threshold is (150 * dt + 5)^2
    threshold_dist = 150.0 * dt + 5.0
    jump_dist = threshold_dist + 10.0 # Force it to be larger
    
    time_curr = time_prev + (dt * 1000.0)
    
    curr = create_telemetry(
        time_ms=time_curr,
        pos_x=pos_x + jump_dist, # Teleport in X
        pos_y=pos_y,
        pos_z=pos_z,
        vel_x=0, vel_y=0, vel_z=0,
        speed_kph=0
    )
    
    is_jitter, details = validator.detect_jitter(prev, curr)
    
    assert is_jitter, "Huge position jump (teleport) NOT detected as jitter"
    assert details['reason'] == "teleport", f"Expected 'teleport', got {details.get('reason')}"

@given(
    time_prev=positive_float,
    dt=delta_time_strategy,
    speed_kph=st.floats(min_value=10.0, max_value=300.0)
)
def test_detect_velocity_mismatch(time_prev, dt, speed_kph):
    """
    Test that high velocity vector magnitude compared to scalar speed IS detected.
    """
    validator = LapValidator()
    
    # Scalar speed is low/normal
    # Vector velocity is HUGE
    
    speed_ms = speed_kph / 3.6
    threshold_vel = speed_ms * 1.3
    
    # Construct a velocity that exceeds threshold
    violating_vel = threshold_vel + 50.0 # significant violation
    
    prev = create_telemetry(
        time_ms=time_prev,
        pos_x=0, pos_y=0, pos_z=0,
        vel_x=violating_vel, vel_y=0, vel_z=0, # All in X
        speed_kph=speed_kph
    )
    
    # Keep position constant (dist_moved=0) so the teleport check cannot fire:
    # detect_jitter reads dist_moved from positions, not velocity * dt.
    
    time_curr = time_prev + (dt * 1000.0)
    
    curr = create_telemetry(
        time_ms=time_curr,
        pos_x=0, pos_y=0, pos_z=0, # No movement
        vel_x=violating_vel, vel_y=0, vel_z=0,
        speed_kph=speed_kph
    )
    
    is_jitter, details = validator.detect_jitter(prev, curr)
    
    assert is_jitter, "High velocity mismatch NOT detected"
    assert details['reason'] == "velocity_mismatch_high", f"Expected 'velocity_mismatch_high', got {details.get('reason')}"

@given(
    time_prev=st.floats(min_value=10000.0, max_value=1e6),
    # Negative or zero dt
    dt=st.floats(min_value=-10.0, max_value=0.0) 
)
def test_detect_jitter_ignores_non_positive_dt(time_prev, dt):
    validator = LapValidator()
    
    prev = create_telemetry(
        time_ms=time_prev,
        pos_x=0, pos_y=0, pos_z=0,
        vel_x=10, vel_y=0, vel_z=0,
        speed_kph=100
    )
    
    curr = create_telemetry(
        time_ms=time_prev + (dt * 1000.0),
        pos_x=100, pos_y=100, pos_z=100, # Big jump
        vel_x=10, vel_y=0, vel_z=0,
        speed_kph=100
    )
    
    is_jitter, details = validator.detect_jitter(prev, curr)
    
    assert not is_jitter, "Should ignore non-positive dt"
    assert details['reason'] is None


TRACK_M = 1000.0


def _lap_over_track(lap_time_seconds, frame_times_ms, distances_m):
    """A TelemetryLap whose frames sit at the given lap distances and lap times."""
    lap = TelemetryLap(
        session_id="s", driver_id="d", lap_number=1,
        lap_time_seconds=lap_time_seconds, is_valid=True, is_full_coverage=True,
        car_name="test_car", is_player=False, lap_uuid=uuid4(), frames=LapFrames(DriverTelemetry),
        pit_stop_count=0,
    )
    for time_ms, distance in zip(frame_times_ms, distances_m):
        frame = create_telemetry(time_ms=time_ms, pos_x=0.0, pos_y=0.0, pos_z=0.0,
                                 vel_x=0.0, vel_y=0.0, vel_z=0.0, speed_kph=100.0)
        frame.lap_distance_meters = distance
        lap.add_frame(frame, segment_length_m=10.0, track_length_m=TRACK_M)
    return lap


def _steady_lap(lap_time_seconds, frames_span_s, n_frames=200):
    """A whole lap at constant speed whose frames take `frames_span_s` from the line to the line."""
    times = [frames_span_s * 1000.0 * (i + 0.5) / n_frames for i in range(n_frames)]
    distances = [TRACK_M * (i + 0.5) / n_frames for i in range(n_frames)]
    return _lap_over_track(lap_time_seconds, times, distances)


def test_time_frame_mismatch_flags_divergent_lap_time():
    """A lap_time hint that disagrees with the time the frames took is flagged.

    Mirrors prod bucket 36 (Portimao Ford): 104.54s hint vs ~115s of frames.
    """
    lap = _steady_lap(lap_time_seconds=104.54, frames_span_s=115.0)
    flag_time_frame_mismatch(lap, lap.trace(TRACK_M))
    assert lap.has_time_frame_mismatch is True
    assert lap.validation_cause == "time_frame_mismatch"


def test_time_frame_mismatch_passes_matching_lap_time():
    """A lap_time within tolerance of the frames' own time is not flagged."""
    lap = _steady_lap(lap_time_seconds=107.04, frames_span_s=107.04)
    flag_time_frame_mismatch(lap, lap.trace(TRACK_M))
    assert lap.has_time_frame_mismatch is False
    assert lap.validation_cause != "time_frame_mismatch"


def test_time_frame_mismatch_boundary_just_inside_tolerance():
    """Just-under-tolerance divergence stays valid (tolerance is exclusive upper bound)."""
    span_s = 100.0
    lap = _steady_lap(lap_time_seconds=span_s * (1.0 + LAP_TIME_FRAME_MISMATCH_TOLERANCE * 0.99), frames_span_s=span_s)
    flag_time_frame_mismatch(lap, lap.trace(TRACK_M))
    assert lap.has_time_frame_mismatch is False


def test_time_frame_mismatch_frame_derived_time_never_trips():
    """When lap_time was read off the trace (no-hint fallback), the guard is silent."""
    lap = _steady_lap(lap_time_seconds=0.0, frames_span_s=99.5)
    lap.lap_time_seconds = resolve_lap_time(lap, None, lap.trace(TRACK_M))
    flag_time_frame_mismatch(lap, lap.trace(TRACK_M))
    assert lap.has_time_frame_mismatch is False


def test_resolve_lap_time_takes_the_closing_frame_hint():
    lap = _steady_lap(lap_time_seconds=0.0, frames_span_s=3.0)
    assert resolve_lap_time(lap, 90.5, lap.trace(TRACK_M)) == 90.5


def test_resolve_lap_time_without_a_closing_hint_is_when_the_frames_reach_the_line():
    # Not the time any of the lap's own frames carried: those name the lap
    # before (LMU carries it through the whole next lap).
    lap = _steady_lap(lap_time_seconds=0.0, frames_span_s=3.0)
    assert resolve_lap_time(lap, None, lap.trace(TRACK_M)) == pytest.approx(3.0)


def test_resolve_lap_time_drops_a_lap_whose_timer_restarted_mid_buffer():
    # Joined 600 m in, then the timer restarted at the line: the frames hold
    # the end of one lap and the start of the next, and their span is no lap.
    lap = _lap_over_track(0.0, [60_000.0, 80_000.0, 100.0, 20_000.0], [600.0, 999.0, 5.0, 250.0])
    assert resolve_lap_time(lap, None, lap.trace(TRACK_M)) is None


def test_resolve_lap_time_drops_a_lap_joined_midway():
    lap = _lap_over_track(0.0, [40_000.0, 60_000.0, 80_000.0], [400.0, 700.0, 999.0])
    assert resolve_lap_time(lap, None, lap.trace(TRACK_M)) is None


def _coverage_lap(segment_speeds, segment_count, lap_time_seconds):
    """Build a TelemetryLap with an explicit per-segment speed witness.

    ``segment_speeds`` maps covered segment_index -> mean speed_kph (one frame
    each); uncovered segments simply have no entry, mirroring ``add_frame``.
    """
    lap = TelemetryLap(
        session_id="s", driver_id="d", lap_number=1,
        lap_time_seconds=lap_time_seconds, is_valid=True, is_full_coverage=False,
        car_name="test_car", is_player=False, lap_uuid=uuid4(), frames=LapFrames(DriverTelemetry),
        pit_stop_count=0, segment_count=segment_count,
    )
    for seg, spd in segment_speeds.items():
        lap.covered_segments.add(seg)
        lap.segment_speed_sum_kph[seg] = spd
        lap.segment_speed_count[seg] = 1
    return lap


def test_segment_coverage_ratio_reports_observed_fraction():
    lap = _coverage_lap({0: 100.0, 3: 100.0, 4: 100.0}, segment_count=5, lap_time_seconds=100.0)
    assert lap.segment_coverage_ratio == pytest.approx(0.6)
    assert _coverage_lap({}, segment_count=0, lap_time_seconds=100.0).segment_coverage_ratio == 0.0


def test_implausible_avg_speed_stands_down_when_sectors_missing():
    """A legit lap whose fast sectors 1-2 weren't sampled must not be flagged:
    the witness averages covered segments only, so with coverage below the trust
    threshold the gate stands down instead of acting on a biased witness."""
    # 5 sectors; the two fast ones (1, 2) are missing -> 60% coverage of slow ones.
    lap = _coverage_lap({0: 100.0, 3: 100.0, 4: 100.0}, segment_count=5, lap_time_seconds=100.0)
    track_length_m = 3611.1  # implied avg = 130.0 kph (genuine, includes fast sectors)

    # Precondition: on the covered subset the gate would fire.
    implied = (track_length_m / lap.lap_time_seconds) * 3.6
    assert implied > lap.physical_avg_kph * IMPLAUSIBLE_AVG_SPEED_MARGIN
    assert lap.segment_coverage_ratio < IMPLAUSIBLE_AVG_SPEED_MIN_COVERAGE

    flag_implausible_avg_speed(lap, track_length_m, lap.lap_time_seconds, lap.lap_number)
    assert lap.has_impossible_avg_speed is False


def test_implausible_avg_speed_fires_at_min_coverage_threshold():
    """At/above the coverage threshold a genuinely corrupt short time still
    flags; the threshold is inclusive (exactly 80% coverage is trusted)."""
    lap = _coverage_lap({0: 100.0, 1: 100.0, 2: 100.0, 3: 100.0}, segment_count=5, lap_time_seconds=50.0)
    track_length_m = 4000.0  # implied avg = 288 kph, far above witness*margin

    assert lap.segment_coverage_ratio == pytest.approx(IMPLAUSIBLE_AVG_SPEED_MIN_COVERAGE)
    flag_implausible_avg_speed(lap, track_length_m, lap.lap_time_seconds, lap.lap_number)
    assert lap.has_impossible_avg_speed is True


def test_implausible_avg_speed_passes_legit_full_coverage_lap():
    """A consistent lap time with full coverage is not flagged."""
    lap = _coverage_lap({i: 130.0 for i in range(5)}, segment_count=5, lap_time_seconds=100.0)
    track_length_m = 3611.1  # implied 130 kph, within margin of the 130 kph witness
    flag_implausible_avg_speed(lap, track_length_m, lap.lap_time_seconds, lap.lap_number)
    assert lap.has_impossible_avg_speed is False
