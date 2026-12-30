# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

import json
import logging
import math
from dataclasses import dataclass
from operator import attrgetter
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from coaching import aero_stall
from models.core.game_quirks import GameContext, format_quirk_lines
from models.session import TelemetrySession
from models.telemetry import PlayerTelemetry, PlayerTelemetryLap, WheelData
from models.telemetry.telemetry_models import LAP_TIME_FRAME_TOLERANCE
from models.track import (
    LapClock,
    SectorBenchmark,
    SectorSpan,
    SegmentSample,
    SegmentedLap,
    SegmentedTrack,
    SEGMENT_LENGTH,
    PHASE_ACCELERATION,
    PHASE_BRAKING,
    PHASE_ENTRY,
    PHASE_EXIT,
    PHASE_MAX_ROT,
    PHASE_TRANSITION,
    PHASE_END,
    PHASE_UNKNOWN,
)
from models.track.phase_runs import consecutive_runs
from models.track.sector_benchmark import PHASE_NAMES

logger = logging.getLogger(__name__)

# Segments that mark where a corner stops, or that carry no classification,
# have no driving phase of their own and are timed with the run beside them.
_UNPHASED = (PHASE_END, PHASE_TRANSITION, PHASE_UNKNOWN)

_PHASE_DELTA_LABELS = (
    (PHASE_ACCELERATION, "Acceleration"),
    (PHASE_BRAKING, "Braking"),
    (PHASE_ENTRY, "Entry"),
    (PHASE_MAX_ROT, "Max Rotation"),
    (PHASE_EXIT, "Exit"),
)

# The sector deltas are built to add up to the lap delta; beyond rounding they
# can only disagree if the sectors stopped tiling the lap.
_SECTOR_SUM_TOLERANCE_MS = 5.0

# A lap whose frames and recorded time disagree by more than sampling at the
# line can explain gets that disagreement printed next to its deltas.
_CLOCK_NOTE_TOLERANCE = 0.003

_DRIVER_AIDS = (("ABS", "abs_active"), ("TC", "tc_active"))

_PSI_PER_KPA = 0.145038
_DEGREES_PER_RADIAN = 180.0 / math.pi

# Below these the front wheels point straight ahead, or the car barely moves,
# and a yaw gain would divide by noise.
_YAW_GAIN_MIN_FRONT_ANGLE_RAD = math.radians(1.0)
_YAW_GAIN_MIN_SPEED_MS = 5.0

# Defines each figure below the header (definition, unit, sign); closes the
# header after the game's caveats.
_CAR_BALANCE_NOTE = (
    "Car Balance: The car is a coupled system with finite grip that must be balanced across axles and "
    "phases: mechanical grip dominates slow corners and also affects fast ones, aero dominates fast "
    "corners, weight transfer under braking and acceleration shifts grip between axles, and platform "
    "movement alters splitter and diffuser load, so no corner can be fixed in isolation."
)

_REPORT_LEGEND = (
    "Report Legend:",
    "  Phases: each sector splits into the reference lap's Braking, Entry, Max Rotation (where the "
    "corner is tightest), Exit and Acceleration stretches.",
    "  Stats blocks: Avg is the mean over the phase, Var the variance, and NormTotalVar the summed "
    "sample-to-sample change over (range x (samples - 1)): near 0 is steady or one-way, 1 flips "
    "between its extremes every sample.",
    "  Longitudinal G: acceleration along the car, + accelerating, - braking. Lateral G: across the "
    "car, + towards its left.",
    "  Front Wheel Angle: degrees each front wheel points off the car's nose, read at the wheel "
    "(steering plus toe), + left.",
    "  Yaw Rate: how fast the car rotates, degrees per second, + turning left.",
    "  Yaw Gain: yaw rate / (speed x mean front wheel angle), per metre, over the frames with the "
    f"fronts turned at least {math.degrees(_YAW_GAIN_MIN_FRONT_ANGLE_RAD):.0f} degree above "
    f"{_YAW_GAIN_MIN_SPEED_MS * 3.6:.0f} km/h; negative when the fronts point against the rotation.",
    "  Slip Angle: degrees between where each tyre points and where it travels.",
    "  ABS Active, TC Active: the share of the sector's length and the seconds the aid was intervening, "
    "each frame standing for the stretch up to the next frame, then the lowest and highest speed in km/h "
    "at which it intervened.",
    "  Suspension Compression: mm of travel per wheel, + compressed.",
    "  Dynamic Rake: rear minus front ride height, mm, + nose down. Heave: mean ride height, mm. "
    "Roll: left minus right suspension compression, mm.",
)

def _clean_display_name(value: str) -> str:
    return value.replace("_", " ")


def _wetness_bucket_label(bucket_idx: int) -> str:
    names = ["Dry", "Damp", "Wet", "Heavy"]
    if bucket_idx not in range(len(names)):
        return "Unknown"
    return names[bucket_idx]


def _temperature_bucket_label(bucket_idx: int) -> str:
    if bucket_idx == 0:
        return "Cold"
    if bucket_idx == 1:
        return "Temperate"
    if bucket_idx == 2:
        return "Hot"
    return "Unknown"


def _format_lap_time(seconds: Optional[float]) -> str:
    if seconds is None or not math.isfinite(seconds) or seconds <= 0:
        return "Unknown"
    minutes = int(seconds // 60)
    rem_seconds = seconds % 60
    return f"{minutes}:{rem_seconds:06.3f}"


def _format_compound(compound_json: Optional[str]) -> str:
    if not compound_json:
        return "Unknown"
    try:
        compound_map = json.loads(compound_json)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError(f"player_compound is not valid JSON: {compound_json!r}") from exc
    if not isinstance(compound_map, dict):
        return str(compound_json)
    keys = ("fl", "fr", "rl", "rr")
    if all(key in compound_map for key in keys):
        return "FL {fl} | FR {fr} | RL {rl} | RR {rr}".format(
            **{key: compound_map[key] for key in keys}
        )
    return str(compound_json)


def _format_delta_text(delta_ms: float) -> str:
    rounded = round(delta_ms)
    if rounded > 0:
        return f"Player slower than reference by {rounded} ms"
    if rounded < 0:
        return f"Player faster than reference by {-rounded} ms"
    return "Player matches reference time"


@dataclass(frozen=True)
class PhaseRun:
    """A stretch of one driving phase inside a sector, on the sector's distance scale."""

    phase: int
    segment_indices: Tuple[int, ...]
    start_m: float
    end_m: float


def phase_runs(span: SectorSpan) -> List[PhaseRun]:
    """The sector's stretches of one phase, in lap order, tiling the sector.

    An unphased segment joins the run before it, or the first run when it
    opens the sector, so the runs cover every metre of the span.
    """
    runs: List[List[int]] = []
    for phase, first, last in consecutive_runs([seg.phase for seg in span.segments]):
        if phase in _UNPHASED:
            if runs:
                runs[-1][2] = last
        elif runs and runs[-1][0] == phase:
            runs[-1][2] = last
        else:
            runs.append([phase, first if runs else 0, last])
    if not runs:
        raise ValueError(f"Sector at {span.start_m} m has no driving phase")
    return [
        PhaseRun(
            phase=phase,
            segment_indices=tuple(seg.index for seg in span.segments[first : last + 1]),
            start_m=span.boundaries_m[first],
            end_m=span.boundaries_m[last + 1],
        )
        for phase, first, last in runs
    ]


def _delta_ms(player_clock: LapClock, reference_clock: LapClock, start_m: float, end_m: float) -> float:
    player_s = player_clock.elapsed(start_m, end_m)
    reference_s = reference_clock.elapsed(start_m, end_m)
    return (player_s - reference_s) * 1000.0


def _lap_clock_line(player_clock: LapClock, reference_clock: LapClock) -> Optional[str]:
    """The header line owed to laps whose frames disagree with their recorded time.

    Beyond LAP_TIME_FRAME_TOLERANCE the time belongs to a different lap and
    raises; below _CLOCK_NOTE_TOLERANCE the gap is sampling at the line.
    """
    notes = []
    for name, clock in (("Player", player_clock), ("Reference", reference_clock)):
        disagreement = abs(clock.frame_span_s - clock.lap_time_s) / clock.lap_time_s
        if disagreement > LAP_TIME_FRAME_TOLERANCE:
            raise ValueError(
                f"{name} lap time {clock.lap_time_s:.3f}s disagrees with its own frames "
                f"({clock.frame_span_s:.3f}s): the time belongs to a different lap"
            )
        if disagreement > _CLOCK_NOTE_TOLERANCE:
            notes.append(
                f"{name} frames {_format_lap_time(clock.frame_span_s)} "
                f"against lap time {_format_lap_time(clock.lap_time_s)}"
            )
    if not notes:
        return None
    return "Lap Clock: " + "; ".join(notes) + "; sector times are scaled to the lap times"


def _plateau(
    series: Sequence[Tuple[float, float]],
    *,
    k_clip: float = 3.5,
    k_band: float = 3.0,
    min_plateau_s: float = 0.5,
    hole_max_s: float = 0.15,
    trim: float = 0.1,
) -> Tuple[float, Optional[float]]:
    """The level a chassis metric holds within one phase, and when it gets there.

    series is (seconds since phase start, value). Level is a median/MAD-band
    centre; plateau is the longest in-band stretch allowing holes up to
    hole_max_s. Second value is plateau start, or None if never held for
    min_plateau_s.
    """
    times = np.asarray([t for t, _ in series], dtype=float)
    values = np.asarray([v for _, v in series], dtype=float)

    inliers = np.ones(values.size, dtype=bool)
    centre = float(np.median(values))
    sigma = 0.0
    for _ in range(2):
        centre = float(np.median(values[inliers]))
        sigma = 1.4826 * float(np.median(np.abs(values[inliers] - centre)))
        if sigma <= 1e-12:
            break
        inliers = np.abs(values - centre) <= k_clip * sigma
    in_band = np.abs(values - centre) <= max(k_band * sigma, 1e-9)

    best: Optional[Tuple[float, float]] = None
    stretch_start: Optional[float] = None
    last_good: Optional[float] = None

    def close_stretch() -> None:
        nonlocal best
        if stretch_start is None or last_good is None:
            return
        if last_good - stretch_start >= min_plateau_s and (
            best is None or last_good - stretch_start > best[1] - best[0]
        ):
            best = (stretch_start, last_good)

    for t, ok in zip(times, in_band):
        if ok:
            if stretch_start is None:
                stretch_start = float(t)
            last_good = float(t)
        elif last_good is not None and float(t) - last_good > hole_max_s:
            close_stretch()
            stretch_start = None
            last_good = None
    close_stretch()

    if best is None:
        return centre, None
    plateau = np.sort(values[(times >= best[0]) & (times <= best[1])])
    k = int(np.floor(trim * plateau.size))
    level = float(np.mean(plateau[k : plateau.size - k])) if 2 * k < plateau.size else float(np.mean(plateau))
    return level, best[0]


def _pitch_mm(frame: PlayerTelemetry) -> float:
    # Positive pitch = front lower than rear (nose-down rake)
    return frame.ride_height_rear_mm - frame.ride_height_front_mm


def _heave_mm(frame: PlayerTelemetry) -> float:
    return (frame.ride_height_front_mm + frame.ride_height_rear_mm) / 2.0


def _roll_mm(frame: PlayerTelemetry) -> float:
    fl, fr, rl, rr = (wheel.suspension_travel_mm for wheel in frame.wheels)
    return (fl + rl) / 2.0 - (fr + rr) / 2.0


_CHASSIS_METRICS: Tuple[Tuple[str, Callable[[PlayerTelemetry], float]], ...] = (
    ("Dynamic Rake", _pitch_mm),
    ("Roll", _roll_mm),
    ("Heave", _heave_mm),
)


def _describe_transitions(
    label: str,
    metric: Callable[[PlayerTelemetry], float],
    runs: Sequence[PhaseRun],
    frames_by_run: Sequence[Sequence[Tuple[float, PlayerTelemetry]]],
    player_clock: LapClock,
) -> str:
    """How a chassis metric moves through the sector's phases.

    From the second phase on, "in N s" is how long after the phase began the
    metric reached its level.
    """
    parts = []
    for run, frames in zip(runs, frames_by_run):
        if not frames:
            continue
        series = [(player_clock.elapsed(run.start_m, distance), metric(frame)) for distance, frame in frames]
        level, settle_s = _plateau(series)
        name = PHASE_NAMES[run.phase]
        if not parts:
            parts.append(f"{label}: {name} {level:.1f}mm")
        elif settle_s is None:
            parts.append(f"transition to {level:.1f}mm during {name} without settling")
        else:
            parts.append(f"transition to {level:.1f}mm during {name} in {settle_s:.2f}s")
    if not parts:
        raise ValueError(f"Missing {label} data for telemetry report")
    return ", ".join(parts)


def _series_stats(values: List[float]) -> Dict[str, float]:
    total_variation = sum(abs(b - a) for a, b in zip(values, values[1:]))
    value_range = max(values) - min(values)
    ntv = 0.0 if value_range == 0 else total_variation / (value_range * (len(values) - 1))
    return {"var": float(np.var(values)), "ntv": ntv}


_WHEEL_LABELS = ("FL", "FR", "RL", "RR")

Channel = Tuple[str, Callable[[PlayerTelemetry], Optional[float]]]
LongLine = Callable[[str, float, Dict[str, float]], str]
ShortLine = Callable[[str, float], str]


def _wheel_channels(extract: Callable[[WheelData], Optional[float]], wheel_count: int = 4) -> List[Channel]:
    return [
        (label, lambda frame, index=index: extract(frame.wheels[index]))
        for index, label in enumerate(_WHEEL_LABELS[:wheel_count])
    ]


def _unit_lines(unit: str, var_digits: int, avg_digits: int = 2) -> Tuple[LongLine, ShortLine]:
    def long_line(label: str, avg: float, stats: Dict[str, float]) -> str:
        return (
            f"  {label} Avg{unit}: {avg:.{avg_digits}f} Var{unit}2: {stats['var']:.{var_digits}f} "
            f"NormTotalVar: {stats['ntv']:.3f}"
        )

    def short_line(label: str, avg: float) -> str:
        return f"  {label} Avg{unit}: {avg:.{avg_digits}f}"

    return long_line, short_line


def _phase_stats(
    header: str,
    frames: Sequence[PlayerTelemetry],
    channels: Sequence[Channel],
    lines: Tuple[LongLine, ShortLine],
    unit_per_value: float = 1.0,
) -> List[str]:
    """Average, variance and normalized total variation of each channel over a phase.

    A block whose channels no frame carries is omitted.
    """
    if not frames:
        return []
    series = [(label, [extract(frame) for frame in frames]) for label, extract in channels]
    present = [value is not None for _, values in series for value in values]
    if not any(present):
        return []
    if not all(present):
        raise ValueError(f"{header}: a channel is missing from some frames of the phase")
    long_line, short_line = lines
    block = [f"{header}:"]
    for label, raw_values in series:
        values = [value * unit_per_value for value in raw_values]
        avg = float(np.mean(values))
        if len(values) >= 3:
            block.append(long_line(label, avg, _series_stats(values)))
        else:
            block.append(short_line(label, avg))
    return block


def _slip_stats(phase_label: str, frames: Sequence[PlayerTelemetry]) -> List[str]:
    return _phase_stats(
        f"Slip angle stats {phase_label}",
        frames,
        _wheel_channels(attrgetter("slip_angle_rad")),
        _unit_lines("Deg", 2),
        _DEGREES_PER_RADIAN,
    )


def _suspension_stats(phase_label: str, frames: Sequence[PlayerTelemetry]) -> List[str]:
    return _phase_stats(
        f"Suspension Compression Stats {phase_label}",
        frames,
        _wheel_channels(attrgetter("suspension_travel_mm")),
        (
            lambda label, avg, stats: f"  {label} Average: {avg:.2f}mm Variance: {stats['var']:.2f} Normalized Total Variation: {stats['ntv']:.3f}",
            lambda label, avg: f"  {label} AvgMm: {avg:.2f}",
        ),
    )


def _g_force_stats(phase_label: str, frames: Sequence[PlayerTelemetry]) -> List[str]:
    return _phase_stats(
        f"G-Force Stats {phase_label}",
        frames,
        [("Longitudinal", attrgetter("longitudinal_g")), ("Lateral", attrgetter("lateral_g"))],
        _unit_lines("G", 3),
    )


def _front_wheel_angle_stats(phase_label: str, frames: Sequence[PlayerTelemetry]) -> List[str]:
    return _phase_stats(
        f"Front Wheel Angle Stats {phase_label}",
        frames,
        _wheel_channels(attrgetter("steer_angle_rad"), wheel_count=2),
        _unit_lines("Deg", 2),
        _DEGREES_PER_RADIAN,
    )


def _yaw_rate_stats(phase_label: str, frames: Sequence[PlayerTelemetry]) -> List[str]:
    return _phase_stats(
        f"Yaw Rate Stats {phase_label}",
        frames,
        [("Yaw", attrgetter("yaw_rate_rad_s"))],
        _unit_lines("DegPerS", 2),
        _DEGREES_PER_RADIAN,
    )


def _front_wheel_angle_rad(frame: PlayerTelemetry) -> Optional[float]:
    fl, fr = (wheel.steer_angle_rad for wheel in frame.wheels[:2])
    return None if fl is None or fr is None else (fl + fr) / 2.0


def _speed_ms(frame: PlayerTelemetry) -> float:
    return frame.speed_kph / 3.6


def _yaw_gain(frame: PlayerTelemetry) -> Optional[float]:
    front = _front_wheel_angle_rad(frame)
    if frame.yaw_rate_rad_s is None or front is None:
        return None
    return frame.yaw_rate_rad_s / (_speed_ms(frame) * front)


def _yaw_gain_stats(phase_label: str, frames: Sequence[PlayerTelemetry]) -> List[str]:
    """Yaw rate per metre of travel per radian of front wheel angle, where the fronts are turned.

    Dividing by speed removes the rotation speed alone brings (speed x angle /
    wheelbase).
    """
    turned = [
        frame
        for frame in frames
        if abs(_front_wheel_angle_rad(frame) or 0.0) >= _YAW_GAIN_MIN_FRONT_ANGLE_RAD
        and _speed_ms(frame) >= _YAW_GAIN_MIN_SPEED_MS
    ]
    return _phase_stats(
        f"Yaw Gain Stats {phase_label}",
        turned,
        [("Gain", _yaw_gain)],
        _unit_lines("PerM", 4, avg_digits=3),
    )


def _tyre_lines(frames: Sequence[PlayerTelemetry]) -> List[str]:
    wheels = [wheel for frame in frames for wheel in frame.wheels]
    tyre_temps = [w.tyre_overall_temp_celsius for w in wheels]
    brake_temps = [w.brake_temp_celsius for w in wheels]
    pressures = [w.tyre_pressure_kpa for w in wheels]

    # Across-tread readings at the sector's last frame, matching the balances.
    # Inner minus outer carries camber/pressure; the raw triple is printed too
    # because a hot middle with cold edges is over-pressure.
    w = frames[-1].wheels
    labels = ("FL", "FR", "RL", "RR")
    tread = [w[idx].surface_temps_celsius() for idx in range(4)]

    temp = attrgetter("tyre_overall_temp_celsius")
    pressure = attrgetter("tyre_pressure_kpa")

    def front_minus_rear(value) -> float:
        return (value(w[0]) + value(w[1])) / 2.0 - (value(w[2]) + value(w[3])) / 2.0

    def left_minus_right(value) -> float:
        return (value(w[0]) + value(w[2])) / 2.0 - (value(w[1]) + value(w[3])) / 2.0

    return [
        f"Tyre Temp Min C: {min(tyre_temps):.0f}",
        f"Tyre Temp Max C: {max(tyre_temps):.0f}",
        f"Tyre Temp Balance Front Minus Rear C: {front_minus_rear(temp):+.1f}",
        f"Tyre Temp Balance Left Minus Right C: {left_minus_right(temp):+.1f}",
        "Tyre Core Temps C: " + " ".join(f"{labels[idx]} {w[idx].core_temp_celsius():.0f}" for idx in range(4)),
        "Tyre Tread Temps C Inner/Middle/Outer: "
        + " ".join(f"{labels[idx]} {i:.0f}/{m:.0f}/{o:.0f}" for idx, (i, m, o) in enumerate(tread)),
        "Tyre Tread Spread Inner Minus Outer C: "
        + " ".join(f"{labels[idx]} {i - o:+.1f}" for idx, (i, _, o) in enumerate(tread)),
        f"Tyre PSI Min: {min(pressures) * _PSI_PER_KPA:.1f}",
        f"Tyre PSI Max: {max(pressures) * _PSI_PER_KPA:.1f}",
        f"Tyre PSI Balance Front Minus Rear: {front_minus_rear(pressure) * _PSI_PER_KPA:+.1f}",
        f"Tyre PSI Balance Left Minus Right: {left_minus_right(pressure) * _PSI_PER_KPA:+.1f}",
        f"Brake Temp Min C: {min(brake_temps):.0f}",
        f"Brake Temp Max C: {max(brake_temps):.0f}",
    ]


def _min_speed_line(span: SectorSpan, frames_by_segment: Dict[int, List[PlayerTelemetry]]) -> str:
    """Slowest point of the sector for both laps, in the same units.

    Player frames are replayed through SegmentSample so both sides are 10 m
    segment averages, not raw frames against a smoothed mean.
    """
    reference_speeds = [seg.speed for seg in span.segments if seg.samples and seg.speed is not None]
    player_speeds = []
    for seg in span.segments:
        seg_frames = frames_by_segment.get(seg.index)
        if not seg_frames:
            continue
        player_segment = SegmentSample(seg.index)
        for frame in seg_frames:
            if frame.speed_kph is None or not math.isfinite(frame.speed_kph):
                raise ValueError("Player telemetry speed missing for sector minimum speed")
            player_segment.add_sample(
                frame.position_x,
                frame.position_y,
                frame.position_z,
                frame.speed_kph,
                frame.time_from_lap_start_ms,
            )
        if player_segment.samples:
            player_speeds.append(player_segment.speed)
    if not reference_speeds or min(reference_speeds) <= 0:
        raise ValueError(f"Invalid reference minimum speed in sector at {span.start_m} m")
    if not player_speeds:
        raise ValueError(f"Missing player telemetry frames for sector minimum speed at {span.start_m} m")
    reference_min = min(reference_speeds)
    player_min = min(player_speeds)
    return (
        f"Sector Min Speed Kph: Ref {reference_min:.1f} / Player {player_min:.1f} "
        f"({player_min - reference_min:+.1f})"
    )


def _corner_direction(benchmark: SectorBenchmark) -> Optional[str]:
    if benchmark.corner_stack_start_idx is None or benchmark.corner_stack_end_idx is None:
        return None
    stack = benchmark.segments[benchmark.corner_stack_start_idx : benchmark.corner_stack_end_idx + 1]
    angle_sum = sum(seg.angle for seg in stack if seg.angle is not None)
    if angle_sum > 1e-4:
        return "left"
    if angle_sum < -1e-4:
        return "right"
    return None


def _wrapped_distance_delta_m(track_length_m: float, distance_a: float, distance_b: float) -> float:
    delta = distance_a - distance_b
    half_track = track_length_m / 2.0
    if delta > half_track:
        delta -= track_length_m
    elif delta < -half_track:
        delta += track_length_m
    return delta


def _segment_offset_m(segment: SegmentSample, frame: PlayerTelemetry) -> Optional[float]:
    if segment.position is None or frame.position_x is None or frame.position_z is None:
        return None
    normal_len = math.hypot(segment.normal_dx, segment.normal_dz)
    if normal_len == 0:
        return None
    dx = frame.position_x - segment.position.x
    dz = frame.position_z - segment.position.z
    return (dx * segment.normal_dx + dz * segment.normal_dz) / normal_len


def _track_usage_line(
    label: str,
    segment: Optional[SegmentSample],
    expected_position: str,
    corner_direction: Optional[str],
    frames: Sequence[PlayerTelemetry],
    track_length_m: float,
    car_width_m: float,
) -> Optional[str]:
    if segment is None or not frames:
        return None
    target_m = segment.index * SEGMENT_LENGTH
    frame = min(
        frames,
        key=lambda f: abs(_wrapped_distance_delta_m(track_length_m, f.lap_distance_meters, target_m)),
    )
    offset = _segment_offset_m(segment, frame)
    if offset is None:
        return None
    line_threshold_m = car_width_m * 0.25
    if offset > line_threshold_m:
        side = "left"
    elif offset < -line_threshold_m:
        side = "right"
    else:
        side = "center"
    usage = f"Track Usage {label}: {side} of reference ({offset:+.2f}m), {corner_direction or 'unknown'} corner"
    if corner_direction not in ("left", "right"):
        return usage
    if side == "center":
        status = "on line"
    elif side == corner_direction:
        status = "too inside"
    else:
        status = "too outside"
    return f"{usage}, expected {expected_position} -> {status}"


def _track_usage_lines(
    benchmark: SectorBenchmark,
    frames: Sequence[PlayerTelemetry],
    track_length_m: float,
    car_width_m: float,
) -> List[str]:
    corner_direction = _corner_direction(benchmark)
    stack = benchmark.segments[benchmark.corner_stack_start_idx or 0 :]
    transition_segment = next((seg for seg in stack if seg.phase == PHASE_TRANSITION), None)
    end_segment = next((seg for seg in stack if seg.phase == PHASE_END), None)
    checkpoints = (
        ("Corner Stack Start", benchmark.corner_stack_start, "outside"),
        ("First Max Rotation", benchmark.first_max_rot, "inside"),
        ("Transition", transition_segment, "outside"),
        ("End", end_segment, "outside"),
    )
    lines = (
        _track_usage_line(label, segment, expected, corner_direction, frames, track_length_m, car_width_m)
        for label, segment, expected in checkpoints
    )
    return [line for line in lines if line]


def _aero_lines(
    span: SectorSpan, aero: Optional[aero_stall.AeroEstimate], positions_by_segment: Dict[int, List[int]]
) -> List[str]:
    if aero is None:
        return []
    return aero.sector_lines([position for segment in span.segments for position in positions_by_segment.get(segment.index, [])])


def _aid_activation_line(
    label: str, channel: str, span: SectorSpan, track: Sequence[Tuple[float, PlayerTelemetry]]
) -> str:
    """How much of the sector an aid intervened and at what speeds.

    Each frame stands for the stretch up to the next; the last frame stands
    for none.
    """
    read = attrgetter(channel)
    states = [read(frame) for _, frame in track]
    if all(state is None for state in states):
        return f"{label} Active: not available"
    if any(state is None for state in states):
        raise ValueError(f"{channel} is missing from some frames of the sector at {span.start_m} m")
    if not any(states):
        return f"{label} Active: not active"
    distance_m = 0.0
    time_s = 0.0
    for active, (start_m, frame), (end_m, next_frame) in zip(states, track, track[1:]):
        if active:
            distance_m += end_m - start_m
            time_s += (next_frame.time_from_lap_start_ms - frame.time_from_lap_start_ms) / 1000.0
    speeds_kph = [frame.speed_kph for active, (_, frame) in zip(states, track) if active]
    return (
        f"{label} Active: {100.0 * distance_m / (span.end_m - span.start_m):.1f}% of the sector length, "
        f"{time_s:.2f} s, between {min(speeds_kph):.1f} and {max(speeds_kph):.1f} km/h"
    )


def _aid_lines(span: SectorSpan, track: Sequence[Tuple[float, PlayerTelemetry]]) -> List[str]:
    return [_aid_activation_line(label, channel, span, track) for label, channel in _DRIVER_AIDS]


def _sector_lines(
    order: int,
    span: SectorSpan,
    player_clock: LapClock,
    reference_clock: LapClock,
    frames_by_segment: Dict[int, List[PlayerTelemetry]],
    aero: Optional[aero_stall.AeroEstimate],
    positions_by_segment: Dict[int, List[int]],
    track_length_m: float,
    car_width_m: float,
) -> Tuple[float, List[str]]:
    """The sector's delta and the block of report lines describing it."""
    runs = phase_runs(span)
    frames_by_run = [
        sorted(
            (
                (span.unwrap(frame.lap_distance_meters, track_length_m), frame)
                for index in run.segment_indices
                for frame in frames_by_segment.get(index, [])
            ),
            key=lambda item: item[0],
        )
        for run in runs
    ]
    sector_track = sorted((item for run_frames in frames_by_run for item in run_frames), key=lambda item: item[0])
    sector_frames = [frame for _, frame in sector_track]
    if not sector_frames:
        raise ValueError(f"No player telemetry in sector at {span.start_m} m")
    for frame in sector_frames:
        if not frame.wheels:
            raise ValueError("Player telemetry wheels data missing for sector metrics")
        if frame.ride_height_front_mm is None or frame.ride_height_rear_mm is None:
            raise ValueError("Player telemetry ride height missing for phase reporting")

    sector_delta_ms = _delta_ms(player_clock, reference_clock, span.start_m, span.end_m)
    phase_delta_ms: Dict[int, float] = {}
    frames_by_phase: Dict[int, List[PlayerTelemetry]] = {}
    for run, run_frames in zip(runs, frames_by_run):
        phase_delta_ms[run.phase] = phase_delta_ms.get(run.phase, 0.0) + _delta_ms(
            player_clock, reference_clock, run.start_m, run.end_m
        )
        frames_by_phase.setdefault(run.phase, []).extend(frame for _, frame in run_frames)

    lines = [
        f"Sector: {order}",
        f"Segment Delta: {_format_delta_text(sector_delta_ms)}",
        _min_speed_line(span, frames_by_segment),
        *_aid_lines(span, sector_track),
    ]
    lines.extend(_tyre_lines(sector_frames))
    lines.extend(
        f"{label} Delta: {_format_delta_text(phase_delta_ms[phase])}"
        for phase, label in _PHASE_DELTA_LABELS
        if phase in phase_delta_ms
    )
    lines.extend(_track_usage_lines(span.benchmark, sector_frames, track_length_m, car_width_m))
    lines.extend(
        _describe_transitions(label, metric, runs, frames_by_run, player_clock)
        for label, metric in _CHASSIS_METRICS
    )
    lines.extend(_aero_lines(span, aero, positions_by_segment))
    lines.extend(_slip_stats("entry", frames_by_phase.get(PHASE_ENTRY, [])))
    lines.extend(_slip_stats("max rotation", frames_by_phase.get(PHASE_MAX_ROT, [])))
    lines.extend(_slip_stats("exit", frames_by_phase.get(PHASE_EXIT, [])))
    for stats in (_suspension_stats, _g_force_stats, _front_wheel_angle_stats, _yaw_rate_stats, _yaw_gain_stats):
        for phase, label in _PHASE_DELTA_LABELS:
            lines.extend(stats(label, frames_by_phase.get(phase, [])))
    return sector_delta_ms, lines


def build_telemetry_report(
    *,
    segmented_lap: SegmentedLap,
    telemetry_lap: PlayerTelemetryLap,
    track_info: Optional[SegmentedTrack],
    session_info: Optional[TelemetrySession],
    wetness_bucket: int,
    temp_bucket: int,
    car_width_m: float = 2.0,
    game_context: Optional[GameContext] = None,
) -> List[str]:
    if not track_info:
        return []
    spans = segmented_lap.sector_spans()
    if not spans:
        return []
    if not session_info:
        raise ValueError("Session info missing for telemetry report header")

    track_length_m = segmented_lap.layoutLength
    reference_clock = segmented_lap.clock
    player_clock = LapClock.from_samples(
        telemetry_lap.frame_column("lap_distance_meters"),
        telemetry_lap.frame_column("time_from_lap_start_ms"),
        telemetry_lap.lap_time_seconds,
        track_length_m,
    )

    segment_count = len(segmented_lap.segments)
    aero = aero_stall.estimate(telemetry_lap, game_context.aero_stall if game_context else None)
    frames_by_segment: Dict[int, List[PlayerTelemetry]] = {}
    positions_by_segment: Dict[int, List[int]] = {}
    for position, frame in enumerate(telemetry_lap.frames):
        if frame.is_valid_lap:
            index = int(frame.lap_distance_meters / SEGMENT_LENGTH) % segment_count
            frames_by_segment.setdefault(index, []).append(frame)
            positions_by_segment.setdefault(index, []).append(position)

    # The connector is authoritative for which game a lap came from;
    # track_info.simulatorName is the fallback for stored laps.
    simulator_name = _clean_display_name(
        game_context.game_name if game_context else track_info.simulatorName
    )
    # Measure against the segmented_lap argument, not track_info.reference_lap,
    # which later laps rewrite in place.
    lap_delta_ms = (player_clock.lap_time_s - reference_clock.lap_time_s) * 1000.0
    header_lines = [
        (
            f"GAME: {simulator_name} | "
            f"Track: {_clean_display_name(session_info.track_name)} | "
            f"LayoutM: {session_info.track_length_meters:.0f} | "
            f"Car: {_clean_display_name(session_info.player_car_name)} | "
            f"Wetness: {_wetness_bucket_label(wetness_bucket)} | "
            f"Temp: {_temperature_bucket_label(temp_bucket)}"
        ),
        "Telemetry Coach Sector Report",
        (
            f"Player Lap Time: {_format_lap_time(player_clock.lap_time_s)} | "
            f"Reference Lap Time: {_format_lap_time(reference_clock.lap_time_s)} | "
            f"Tyres: {_format_compound(session_info.player_compound)}"
        ),
        f"Lap Delta: {_format_delta_text(lap_delta_ms)}",
        *_REPORT_LEGEND,
    ]
    if aero is not None:
        header_lines.append(aero.legend)
    lap_clock_line = _lap_clock_line(player_clock, reference_clock)
    if lap_clock_line:
        header_lines.append(lap_clock_line)
    header_lines.extend(format_quirk_lines(game_context))
    header_lines.append(_CAR_BALANCE_NOTE)

    blocks = []
    sector_sum_ms = 0.0
    for order, span in enumerate(spans, start=1):
        sector_delta_ms, lines = _sector_lines(
            order, span, player_clock, reference_clock, frames_by_segment, aero, positions_by_segment, track_length_m,
            car_width_m,
        )
        sector_sum_ms += sector_delta_ms
        blocks.append(lines)
    if abs(sector_sum_ms - lap_delta_ms) > _SECTOR_SUM_TOLERANCE_MS:
        raise ValueError(
            f"Sector deltas sum to {sector_sum_ms:.0f} ms against a lap delta of {lap_delta_ms:.0f} ms"
        )

    blocks[0] = header_lines + blocks[0]
    recommendations = ["\n".join(lines) for lines in blocks]
    for block in recommendations:
        logger.info(block)
    return recommendations
