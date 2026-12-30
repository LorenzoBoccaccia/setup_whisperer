# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from typing import List, Optional, Tuple
import logging

from models.telemetry import DriverTelemetry, LapTrace, TelemetryLap
from models.telemetry.lap_trace import MAX_UNRECORDED_M

logger = logging.getLogger(__name__)


# Margin the lap-time-implied average speed may exceed the frame-witness average.
IMPLAUSIBLE_AVG_SPEED_MARGIN = 1.20

# Minimum segment coverage before the physical-average witness gates lap time.
IMPLAUSIBLE_AVG_SPEED_MIN_COVERAGE = 0.80

# Maximum fraction of unrecorded segments for a lap to count as full coverage.
FULL_COVERAGE_MAX_MISSING = 0.30

# Maximum relative disagreement between lap_time_seconds and frame elapsed time.
LAP_TIME_FRAME_MISMATCH_TOLERANCE = 0.05


def flag_implausible_avg_speed(
    lap_obj: TelemetryLap,
    track_length_m: float,
    lap_time_seconds: float,
    lap_number: int,
) -> None:
    """Gate the lap against an implausibly short ``lap_time_seconds`` by
    comparing the implied average speed to the frame-witness average speed.
    """
    if track_length_m <= 0 or lap_time_seconds <= 0:
        return
    if lap_obj.segment_coverage_ratio < IMPLAUSIBLE_AVG_SPEED_MIN_COVERAGE:
        return
    physical_avg_kph = lap_obj.physical_avg_kph
    if physical_avg_kph <= 0:
        return
    implied_avg_kph = (track_length_m / lap_time_seconds) * 3.6
    if implied_avg_kph > physical_avg_kph * IMPLAUSIBLE_AVG_SPEED_MARGIN:
        lap_obj.has_impossible_avg_speed = True
        logger.warning(
            "Lap %d flagged impossible_avg_speed: implied=%.1fkph physical=%.1fkph "
            "(margin x%.2f) track=%.1fm time=%.3fs",
            lap_number,
            implied_avg_kph,
            physical_avg_kph,
            IMPLAUSIBLE_AVG_SPEED_MARGIN,
            track_length_m,
            lap_time_seconds,
        )


def assess_completed_lap(
    lap_obj: TelemetryLap,
    lap_time_hint: Optional[float],
    track_length_m: float,
) -> bool:
    """Time and judge a completed lap; returns False when it has no time."""
    trace = lap_obj.trace(track_length_m)
    lap_time_seconds = resolve_lap_time(lap_obj, lap_time_hint, trace)
    if lap_time_seconds is None:
        return False
    lap_obj.lap_time_seconds = lap_time_seconds
    lap_obj.is_complete = True
    if lap_obj.segment_count <= 0:
        raise ValueError("Lap segment_count missing for coverage validation")

    partial = trace.line_to_line_shortfall()
    if partial is not None:
        logger.info("Lap %d is not one whole lap: %s", lap_obj.lap_number, partial)
    missing_ratio = len(lap_obj.missing_segments) / lap_obj.segment_count
    lap_obj.is_full_coverage = partial is None and missing_ratio < FULL_COVERAGE_MAX_MISSING
    lap_obj.has_frame_gap = trace.largest_gap_m > MAX_UNRECORDED_M

    flag_implausible_avg_speed(lap_obj, track_length_m, lap_time_seconds, lap_obj.lap_number)
    if partial is None:
        flag_time_frame_mismatch(lap_obj, trace)
    lap_obj.is_valid = lap_obj.validation_cause is None
    return True


def flag_time_frame_mismatch(lap_obj: TelemetryLap, trace: LapTrace) -> None:
    """Gate the lap when ``lap_time_seconds`` disagrees with its frame elapsed
    time, catching a hint paired with a different lap's telemetry.
    """
    frame_time_s = trace.line_time_s
    disagreement = abs(lap_obj.lap_time_seconds - frame_time_s) / frame_time_s
    if disagreement > LAP_TIME_FRAME_MISMATCH_TOLERANCE:
        lap_obj.has_time_frame_mismatch = True
        logger.warning(
            "Lap %d flagged time_frame_mismatch: lap_time=%.3fs frames=%.3fs "
            "disagreement=%.1f%% (tolerance %.0f%%)",
            lap_obj.lap_number,
            lap_obj.lap_time_seconds,
            frame_time_s,
            disagreement * 100.0,
            LAP_TIME_FRAME_MISMATCH_TOLERANCE * 100.0,
        )


def resolve_lap_time(
    lap_obj: TelemetryLap,
    lap_time_hint: Optional[float],
    trace: LapTrace,
) -> Optional[float]:
    """Resolve a lap's duration from the sim hint, or from frames spanning one
    line-to-line lap; returns None for any other lap.
    """
    if lap_time_hint is not None:
        return lap_time_hint
    partial = trace.line_to_line_shortfall()
    if partial is not None:
        logger.warning(
            "Discarding lap %s for driver %s: no lap time, and its frames are not one lap (%s)",
            lap_obj.lap_number,
            lap_obj.driver_id,
            partial,
        )
        return None
    return trace.line_time_s


# The one word a rejection log gives each cause it adds no detail to.
_REJECTION_LABELS = {
    "game_invalid_flag": "game_invalid_flag",
    "flag_on_lap": "flag",
    "pit_lane_on_lap": "pit",
    "jitter_detected": "jitter",
}


def _missing_segments_detail(missing_segments: List[int], segment_count: int) -> str:
    return f" (>{len(missing_segments) / segment_count * 100:.1f}% missing, threshold=2%)"


def log_rejected_lap(lap_obj: TelemetryLap) -> None:
    """Log why a finished lap failed validation."""
    cause = lap_obj.validation_cause
    last_frame = lap_obj.latest_frame
    frame_count = len(lap_obj.frames)
    segment_count = lap_obj.segment_count
    lap_summary = (
        "Player lap rejected" if lap_obj.is_player else "Lap rejected",
        lap_obj.driver_id,
        last_frame.car_name,
        last_frame.class_label,
        lap_obj.lap_number,
        lap_obj.lap_time_seconds,
        frame_count,
        frame_count / segment_count,
    )
    if cause and cause.startswith("missing_segments"):
        missing_segments = lap_obj.missing_segments
        preview = missing_segments[:50]
        extra = len(missing_segments) - len(preview)
        logger.info(
            "%s: driver=%s car=%s class=%s lap=%s time=%.3fs frames=%d fps=%.1f "
            "first_dist=%.1fm last_dist=%.1fm cause=%s%s missing=%s/%s%s",
            *lap_summary,
            lap_obj.frames[0].lap_distance_meters,
            last_frame.lap_distance_meters,
            cause,
            _missing_segments_detail(missing_segments, segment_count),
            preview,
            segment_count,
            "" if extra <= 0 else f" (+{extra} more)",
        )
    else:
        logger.info(
            "%s: driver=%s car=%s class=%s lap=%s time=%.3fs frames=%d fps=%.1f cause=%s",
            *lap_summary,
            _REJECTION_LABELS.get(cause, cause or "unknown"),
        )


class LapValidator:

    def detect_jitter(self, prev: DriverTelemetry, curr: DriverTelemetry) -> Tuple[bool, dict]:
        dt = (curr.time_from_lap_start_ms - prev.time_from_lap_start_ms) / 1000.0
        if dt <= 0:
            return False, {"reason": None}
        
        prev_speed_ms = prev.speed_kph / 3.6
        curr_speed_ms = curr.speed_kph / 3.6
        dspeed_ms2 = (curr_speed_ms - prev_speed_ms) / dt
        
        reason = None
        dist_moved_sq = None
        dist_threshold_sq = None
        velocity_mag_sq = None
        
        if dt > 0.001:
            dist_moved_sq = (
                (curr.position_x - prev.position_x) ** 2
                + (curr.position_y - prev.position_y) ** 2
                + (curr.position_z - prev.position_z) ** 2
            )
            dist_threshold_sq = (150.0 * dt + 5.0) ** 2
            
            if dist_moved_sq > dist_threshold_sq:
                reason = "teleport"
            else:
                velocity_mag_sq = curr.velocity_x ** 2 + curr.velocity_y ** 2 + curr.velocity_z ** 2
                if curr_speed_ms > 0 and velocity_mag_sq > (curr_speed_ms * 1.3) ** 2:
                    reason = "velocity_mismatch_high"
        
        return reason is not None, {
            "reason": reason,
            "dt": dt,
            "dist_moved_sq": dist_moved_sq,
            "dist_threshold_sq": dist_threshold_sq,
            "velocity_mag_ms_sq": velocity_mag_sq,
            "speed_ms": curr_speed_ms,
            "dspeed_ms2": dspeed_ms2,
        }
