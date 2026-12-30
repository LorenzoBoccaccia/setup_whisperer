# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""SegmentedLap class and utilities for track lap management."""

import logging
from dataclasses import dataclass
import numpy as np
from typing import Dict, List, Optional

from models.telemetry import DriverTelemetry, TelemetryLap
from utils.diagnostic_dump import write_failure_dump

from .point import Point
from .segment_sample import (
    SegmentSample,
    PHASE_ACCELERATION,
    PHASE_BRAKING,
    PHASE_ENTRY,
    PHASE_END,
    PHASE_EXIT,
    PHASE_MAX_ROT,
    PHASE_TRANSITION,
    PHASE_UNKNOWN,
)
from .sector_benchmark import SectorBenchmark
from .sector_span import SectorSpan
from .lap_clock import LapClock
from .constants import SEGMENT_LENGTH

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class InputCurveModel:
    max_curve_log_a0: float
    max_curve_log_k: float
    brake_curve_a0: float
    brake_curve_a2: float
    coast_curve_coeffs: np.ndarray
    coast_curve_poly: np.poly1d
    max_accel_points: np.ndarray
    coast_points: np.ndarray
    braking_power_points: np.ndarray
    raw_accel_samples: np.ndarray
    raw_brake_samples: np.ndarray


@dataclass(frozen=True)
class SegmentInputEstimate:
    throttle: float
    brake: float


@dataclass(frozen=True)
class InputEstimationDiagnostics:
    avg_brake: float
    min_brake: Optional[float]
    max_brake: Optional[float]
    full_brake_time: float
    brake_count: int


_KPH_TO_MS = 1.0 / 3.6


def _non_increasing_projection(y: np.ndarray) -> np.ndarray:
    """Least-squares projection onto non-increasing sequences (pool adjacent violators)."""
    means: List[float] = []
    counts: List[int] = []
    for value in y:
        means.append(float(value))
        counts.append(1)
        while len(means) > 1 and means[-2] < means[-1]:
            total = means[-1] * counts[-1] + means[-2] * counts[-2]
            count = counts[-1] + counts[-2]
            means[-2:] = [total / count]
            counts[-2:] = [count]
    return np.array([m for m, c in zip(means, counts) for _ in range(c)])


# A flat envelope fitted by thrust alone leaves loss terms at ~1e-19; taking
# that sign at face value makes non-negativity a coin flip. A loss too small to
# move a car reads as zero (c scales ~1e6 at racing speed, r is a decel outright).
_NEGLIGIBLE_LOSS = 1e-9


def _drop_loss_noise(value: float) -> float:
    return 0.0 if abs(value) < _NEGLIGIBLE_LOSS else float(value)


def _fit_coast_curve_from_envelope(max_accel_points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Recover coast (drag + rolling) deceleration from the full-throttle acceleration envelope.

    Fits a(v) = k/v - c*v^2 - r by non-negative least squares, dropping capped
    points and refitting; omits engine braking, which never appears at full
    throttle. Returns (coast_coeffs, coast_points): a quadratic in kph of
    negative coast accel (m/s^2) plus per-envelope-point diagnostics.
    """
    v_ms = max_accel_points[:, 0] * _KPH_TO_MS
    accel = max_accel_points[:, 1]

    def fit(v: np.ndarray, a: np.ndarray) -> tuple[Optional[tuple[float, float, float, float]], List[Dict]]:
        # For non-negative (c, r), y = k - c*v^3 - r*v is non-increasing in v;
        # projecting onto non-increasing sequences removes noise spikes and
        # guarantees a feasible fit.
        y = _non_increasing_projection(a * v)
        columns = {"k": np.ones_like(v), "c": -v ** 3, "r": -v}
        best = None
        attempts = []
        for names in (("k", "c", "r"), ("k", "c"), ("k", "r")):
            design = np.column_stack([columns[n] for n in names])
            coeffs, *_ = np.linalg.lstsq(design, y, rcond=None)
            params = dict(zip(names, coeffs))
            k = float(params.get("k", 0.0))
            c = _drop_loss_noise(params.get("c", 0.0))
            r = _drop_loss_noise(params.get("r", 0.0))
            residual = float(np.linalg.norm(design @ coeffs - y))
            attempts.append(
                {"terms": list(names), "k": k, "c": c, "r": r, "residual": residual}
            )
            if k <= 0 or c < 0 or r < 0:
                continue
            if best is None or residual < best[0]:
                best = (residual, k, c, r)
        return best, attempts

    best, attempts = fit(v_ms, accel)
    if best is None:
        # Every candidate produced negative loss or non-positive thrust: the
        # envelope is not power-limited. Dump the input so it replays here.
        dump = write_failure_dump(
            "coast_curve_fit",
            {"max_accel_points_kph_ms2": max_accel_points, "rejected_fits": attempts},
        )
        raise ValueError(
            f"Unable to fit a physical thrust/loss model to the acceleration envelope; input dumped to {dump}"
        )
    _, k, c, r = best

    # Drop traction/torque-capped points (thrust well below the power curve)
    # and refit on the power-limited region only.
    thrust = accel + c * v_ms ** 2 + r
    uncapped = thrust >= 0.9 * (k / v_ms)
    if np.any(~uncapped) and int(np.sum(uncapped)) >= 3:
        refit, _ = fit(v_ms[uncapped], accel[uncapped])
        if refit is not None:
            _, k, c, r = refit

    # Quadratic over speed in kph, negative accel convention (matches the
    # coast_curve_poly interface).
    coast_coeffs = np.array([-c * _KPH_TO_MS ** 2, 0.0, -r])
    coast_decel = c * v_ms ** 2 + r
    coast_points = np.column_stack((max_accel_points[:, 0], -coast_decel))
    return coast_coeffs, coast_points


def build_input_curve_model(segments: List[SegmentSample]) -> InputCurveModel:
    data_points = [
        (s.speed, s.accel_data_lon, abs(s.accel_data_lat) if s.accel_data_lat is not None else 0.0, s.phase)
        for s in segments[1:-1]
        if s.valid() and s.accel_data_lon is not None
    ]
    raw_accel_samples = [(d[0], d[1]) for d in data_points if d[1] > 0]
    raw_brake_samples = [(d[0], -d[1]) for d in data_points if d[1] < 0]

    if not data_points:
        raise ValueError("No valid data points for throttle estimation")

    data = np.array(data_points)
    speeds = data[:, 0]
    accels = data[:, 1]
    lats = data[:, 2]
    phases = data[:, 3]

    min_speed = np.min(speeds)
    max_speed = np.max(speeds)

    if max_speed <= min_speed:
        raise ValueError(f"Insufficient speed range: {min_speed} - {max_speed}")

    accel_bins = np.arange(min_speed, max_speed + 25, 25)
    brake_bins = np.arange(min_speed, max_speed + 25, 25)

    max_accel_points = []
    braking_power_points = []

    for i in range(len(accel_bins) - 1):
        mask = (
            (speeds >= accel_bins[i])
            & (speeds < accel_bins[i + 1])
            & (phases == PHASE_ACCELERATION)
        )
        if np.any(mask):
            bin_accels = accels[mask]
            bin_speeds = speeds[mask]
            bin_lats = lats[mask]

            low_lat_mask = bin_lats < 2.5

            if np.sum(low_lat_mask) > 3:
                clean_accels = bin_accels[low_lat_mask]
                clean_speeds = bin_speeds[low_lat_mask]
            else:
                sorted_indices = np.argsort(bin_lats)
                n_samples = len(bin_lats)
                n_keep = max(min(n_samples, 3), int(n_samples * 0.5))

                keep_indices = sorted_indices[:n_keep]
                clean_accels = bin_accels[keep_indices]
                clean_speeds = bin_speeds[keep_indices]

            positive = clean_accels > 0
            clean_accels = clean_accels[positive]
            clean_speeds = clean_speeds[positive]
            if clean_accels.size == 0:
                continue

            p_max = np.percentile(clean_accels, 98)

            # Pair envelope accel with the speed of the samples that set it:
            # top-accel samples are the bin's slowest, and a whole-bin average
            # would sit above the true envelope at its recorded speed.
            top_speeds = clean_speeds[clean_accels >= p_max]
            mean_speed = np.mean(top_speeds) if top_speeds.size else np.mean(clean_speeds)
            max_accel_points.append((mean_speed, p_max))

    if not max_accel_points or len(max_accel_points) < 3:
        raise ValueError(f"Not enough points for throttle/brake estimation: {len(max_accel_points)}")

    max_accel_points = np.array(max_accel_points)

    log_speeds = np.log1p(max_accel_points[:, 0])
    log_accels = np.log(max_accel_points[:, 1])
    log_coeffs = np.polyfit(log_speeds, log_accels, 1)
    log_k = log_coeffs[0]
    log_a0 = log_coeffs[1]

    max_accel_points = max_accel_points[max_accel_points[:, 0].argsort()]
    coast_coeffs, coast_points = _fit_coast_curve_from_envelope(max_accel_points)

    for i in range(len(brake_bins) - 1):
        mask = (speeds >= brake_bins[i]) & (speeds < brake_bins[i + 1])
        if not np.any(mask):
            continue
        bin_accels = accels[mask]
        bin_speeds = speeds[mask]
        bin_lats = lats[mask]
        low_lat_mask = bin_lats < 2.5
        decel_mask = low_lat_mask & (bin_accels < 0)
        decel_samples = bin_accels[decel_mask]
        decel_speeds = bin_speeds[decel_mask]
        if decel_samples.size == 0:
            decel_mask = bin_accels < 0
            decel_samples = bin_accels[decel_mask]
            decel_speeds = bin_speeds[decel_mask]
        if decel_samples.size == 0:
            continue
        decel_values = -decel_samples
        strong_decel_mask = decel_values >= 1.0
        if not np.any(strong_decel_mask):
            continue
        decel_values = decel_values[strong_decel_mask]
        decel_speeds = decel_speeds[strong_decel_mask]
        max_brake = float(np.max(decel_values))
        if max_brake <= 0 or not np.isfinite(max_brake):
            raise ValueError(f"Invalid braking max: {max_brake}")
        strongest_cutoff = max_brake * 0.9
        strongest_mask = decel_values >= strongest_cutoff
        if not np.any(strongest_mask):
            raise ValueError("No braking samples available above strongest cutoff")
        braking_power = float(np.mean(decel_values[strongest_mask]))
        if braking_power <= 0 or not np.isfinite(braking_power):
            raise ValueError(f"Invalid braking power estimate: {braking_power}")
        mean_speed = float(np.mean(decel_speeds[strongest_mask]))
        if not np.isfinite(mean_speed):
            raise ValueError(f"Invalid braking mean speed: {mean_speed}")
        braking_power_points.append((mean_speed, braking_power))

    if len(braking_power_points) < 3:
        raise ValueError(f"Not enough braking buckets for estimation: {len(braking_power_points)}")

    braking_power_points = np.array(braking_power_points)
    braking_power_points = braking_power_points[braking_power_points[:, 0].argsort()]
    if np.any(braking_power_points[:, 1] <= 0):
        raise ValueError("Invalid braking power points: non-positive values detected")
    brake_speeds = braking_power_points[:, 0]
    brake_powers = braking_power_points[:, 1]
    brake_x = brake_speeds ** 2
    brake_design = np.column_stack((np.ones_like(brake_x), brake_x))
    brake_coeffs, *_ = np.linalg.lstsq(brake_design, brake_powers, rcond=None)
    brake_candidates = []
    if np.all(brake_coeffs >= 0):
        a0, a2 = float(brake_coeffs[0]), float(brake_coeffs[1])
        residual = np.linalg.norm(brake_design @ brake_coeffs - brake_powers)
        brake_candidates.append((residual, a0, a2))
    a0_only = float(np.mean(brake_powers))
    if a0_only >= 0:
        residual = np.linalg.norm((a0_only * np.ones_like(brake_powers)) - brake_powers)
        brake_candidates.append((residual, a0_only, 0.0))
    denom = float(np.dot(brake_x, brake_x))
    if denom > 0:
        a2_only = float(np.dot(brake_x, brake_powers) / denom)
        if a2_only >= 0:
            residual = np.linalg.norm((a2_only * brake_x) - brake_powers)
            brake_candidates.append((residual, 0.0, a2_only))
    if not brake_candidates:
        raise ValueError("Unable to fit non-negative braking curve")
    _, brake_a0, brake_a2 = min(brake_candidates, key=lambda item: item[0])

    return InputCurveModel(
        max_curve_log_a0=log_a0,
        max_curve_log_k=log_k,
        brake_curve_a0=brake_a0,
        brake_curve_a2=brake_a2,
        coast_curve_coeffs=coast_coeffs,
        coast_curve_poly=np.poly1d(coast_coeffs),
        max_accel_points=max_accel_points,
        coast_points=coast_points,
        braking_power_points=braking_power_points,
        raw_accel_samples=np.array(raw_accel_samples) if raw_accel_samples else np.empty((0, 2)),
        raw_brake_samples=np.array(raw_brake_samples) if raw_brake_samples else np.empty((0, 2)),
    )


def evaluate_max_accel_curve(model: InputCurveModel, speed: float) -> float:
    return float(np.exp(model.max_curve_log_a0 + model.max_curve_log_k * np.log1p(speed)))


def evaluate_brake_power_curve(model: InputCurveModel, speed: float) -> float:
    return float(model.brake_curve_a0 + model.brake_curve_a2 * (speed ** 2))


def evaluate_coast_curve(model: InputCurveModel, speed: float) -> float:
    return float(model.coast_curve_poly(speed))


def estimate_segment_inputs(
    segments: List[SegmentSample],
    model: InputCurveModel,
) -> tuple[List[SegmentInputEstimate], InputEstimationDiagnostics]:
    estimates = [SegmentInputEstimate(throttle=0.0, brake=0.0) for _ in segments]

    for s in segments:
        if s.index == 0 or s.index == (len(segments) - 1):
            continue
        if not s.valid() or s.accel_data_lon is None:
            continue

        v = s.speed
        a = s.accel_data_lon

        a_max = evaluate_max_accel_curve(model, v)
        a_coast = evaluate_coast_curve(model, v)
        if a_max <= 0:
            raise ValueError(f"Invalid max acceleration estimate at {v:.3f} kph: {a_max}")
        if not np.isfinite(a_coast):
            raise ValueError(f"Invalid coast acceleration estimate at {v:.3f} kph: {a_coast}")
        if a_max <= a_coast:
            raise ValueError(
                f"Invalid acceleration window at {v:.3f} kph: max={a_max:.3f} coast={a_coast:.3f}"
            )

        if s.prev_segment is None:
            raise ValueError(f"Segment {s.index} missing prev_segment for throttle/brake estimation")
        prev_idx = s.prev_segment.index

        if a >= a_coast:
            val = (a - a_coast) / (a_max - a_coast)
            estimates[prev_idx] = SegmentInputEstimate(
                throttle=float(np.clip(val, 0.0, 1.0)),
                brake=0.0,
            )
        else:
            brake_power = evaluate_brake_power_curve(model, v)
            if brake_power <= 0 or not np.isfinite(brake_power):
                raise ValueError(f"Invalid braking power estimate at {v:.3f} kph: {brake_power}")
            val = (a_coast - a) / brake_power
            estimates[prev_idx] = SegmentInputEstimate(
                throttle=0.0,
                brake=float(np.clip(val, 0.0, 1.0)),
            )

    diagnostics = _summarize_brake_diagnostics(segments, estimates)
    return estimates, diagnostics


def _summarize_brake_diagnostics(
    segments: List[SegmentSample],
    estimates: List[SegmentInputEstimate],
) -> InputEstimationDiagnostics:
    total_brake = 0.0
    brake_count = 0
    full_brake_time = 0.0
    brake_min = None
    brake_max = None

    for idx, s in enumerate(segments):
        if not s.valid():
            continue
        brake_val = estimates[idx].brake
        total_brake += brake_val
        brake_count += 1
        if brake_min is None or brake_val < brake_min:
            brake_min = brake_val
        if brake_max is None or brake_val > brake_max:
            brake_max = brake_val
        if brake_val > 0.9 and s.speed > 1:
            t_seg = SEGMENT_LENGTH / (s.speed / 3.6)
            full_brake_time += t_seg

    avg_brake = total_brake / brake_count if brake_count > 0 else 0.0
    return InputEstimationDiagnostics(
        avg_brake=avg_brake,
        min_brake=brake_min,
        max_brake=brake_max,
        full_brake_time=full_brake_time,
        brake_count=brake_count,
    )


def slice_with_wrap(seq: list, start: int, end: int) -> list:
    """Elements from `start` (inclusive) to `end` (exclusive), wrapping at the list end."""
    n = len(seq)
    if start < 0 or end < 0:
        raise IndexError("Indices must be non‑negative")
    start %= n
    end   %= n
    return seq[start:end] if start < end else seq[start:] + seq[:end]


class SegmentedLap:
    def __init__(self, layoutLength, speak=False, benchmark = False, tyre_compound: Optional[str] = None, is_player_lap: bool = False):
        self.layoutLength = layoutLength
        
        self.tyre_compound = tyre_compound
        self.max_speed = -1
        self._segments: List[SegmentSample] = [SegmentSample(0)]
        i = 0
        while len(self._segments) <= int(layoutLength/SEGMENT_LENGTH):
            i = i +1 
            ns = SegmentSample(i)
            ns.next_segment = self._segments[0]
            self._segments[0].prev_segment = ns

            ns.prev_segment = self._segments[-1]
            self._segments[-1].next_segment = ns

            self._segments.append(ns)

        self._session_best_time: float = None
        self.speak = speak
        self.phase = -1
        self._accel_data =  {
            'under_75': {'lateral': 0, 'longitudinal': 0, 'samples':0},
            '75_to_150': {'lateral': 0, 'longitudinal': 0, 'samples':0},
            'above_150': {'lateral': 0, 'longitudinal': 0, 'samples':0} 
        }
        self.sector_benchmarks : Dict[int, SectorBenchmark] = {}
        self._first_sector_start_index: Optional[int] = None
        self._sector_spans: Optional[List[SectorSpan]] = None
        self.populated = False
        self.start_time = None
        self.lap_time = None
        self._clock: Optional[LapClock] = None

    @property
    def segments(self) -> List[SegmentSample]:
        return self._segments

    @property
    def session_best_time(self) -> float:
        return self._session_best_time
    
    @session_best_time.setter
    def session_best_time(self, value: float):
        self._session_best_time = value

    @property
    def accel_data(self) -> Dict:
        return self._accel_data

    @property
    def clock(self) -> LapClock:
        if self._clock is None:
            raise ValueError("Lap clock exists only once the lap's frames are in")
        return self._clock

    def get_segment(self, x: DriverTelemetry) -> SegmentSample:
        if not x:
            return
        lap_distance = x.lap_distance_meters
        segment_index = int(lap_distance/SEGMENT_LENGTH)
        if segment_index >= len(self._segments):
            return None
        return self._segments[segment_index]

    def get_sector_benchmark(self, isg:SegmentSample| int) -> SectorBenchmark:
        segment: SegmentSample = None
        if isinstance(isg, SegmentSample):
            segment = self._segments[isg.index]
        elif isinstance(isg, int):
            segment = self._segments[isg]    
        if segment.index in self.sector_benchmarks:
            return self.sector_benchmarks[segment.index]
        
        if segment.phase in [PHASE_END, PHASE_TRANSITION]:
            #valid sector start find the end
            start_segment = segment
            end_segment = segment.next_segment
            has_corner_start = start_segment.phase in (PHASE_BRAKING, PHASE_ENTRY)
            visited = 0
            while end_segment and end_segment.phase not in [PHASE_END, PHASE_TRANSITION]:
                if end_segment.phase in (PHASE_BRAKING, PHASE_ENTRY):
                    has_corner_start = True
                end_segment = end_segment.next_segment
                visited += 1
                if visited > len(self._segments):
                    raise ValueError("Sector boundary scan overflow")
            if start_segment != end_segment:
                if not has_corner_start:
                    logger.info(
                        "Skipping sector benchmark start at %s; no braking/entry before next boundary at %s",
                        start_segment.index,
                        end_segment.index if end_segment else None,
                    )
                    self.sector_benchmarks[start_segment.index] = None
                    return None
                end_index = (end_segment.index + 1) % len(self._segments)
                sb = SectorBenchmark(slice_with_wrap(self._segments, start_segment.index, end_index))
                self.sector_benchmarks[start_segment.index] = sb
                return sb
        self.sector_benchmarks[segment.index] = None
        return None

    def _get_sector_benchmark_index(self) -> list[tuple[int, SectorBenchmark]]:
        benchmarks = []
        for segment in self._segments:
            if segment.phase in (PHASE_END, PHASE_TRANSITION):
                sb = self.get_sector_benchmark(segment)
                if sb:
                    benchmarks.append((segment.index, sb))
        benchmarks.sort(key=lambda item: item[0])
        return benchmarks

    def get_all_sector_benchmarks(self) -> Dict[int, SectorBenchmark]:
        self._get_sector_benchmark_index()
        return self.sector_benchmarks

    @property
    def first_sector_start_index(self) -> int:
        """Segment index where this lap's first timed sector begins.

        Sector boundaries come from this lap's braking phases, so the value
        belongs to the lap rather than the track.
        """
        if self._first_sector_start_index is None:
            indices = [idx for idx, bench in self.get_all_sector_benchmarks().items() if bench]
            if not indices:
                raise ValueError("sector benchmarks missing for first sector start index")
            self._first_sector_start_index = min(indices)
        return self._first_sector_start_index

    def sector_spans(self) -> List[SectorSpan]:
        """The lap tiled into sectors, in lap order from the one holding the line.

        Each benchmark owns every segment up to the next benchmark's start, so
        the spans cover the whole lap exactly once.
        """
        if not self.populated:
            raise ValueError("Sector spans exist only once the lap's frames are in")
        if self._sector_spans is None:
            starts = self._get_sector_benchmark_index()
            spans = [
                SectorSpan.between(benchmark, self._segments, next_index, self.layoutLength)
                for (_, benchmark), (next_index, _) in zip(starts, starts[1:] + starts[:1])
            ]
            # Ordered by where they start, the last span is the one that wraps
            # through the line, and it opens the lap.
            self._sector_spans = spans[-1:] + spans[:-1]
        return self._sector_spans

    def get_sector_benchmark_at_distance(self, lap_distance_meters: float) -> Optional[SectorBenchmark]:
        if lap_distance_meters is None:
            raise ValueError("lap_distance_meters is required")
        if lap_distance_meters < 0:
            raise ValueError("lap_distance_meters must be non-negative")
        for span in self.sector_spans():
            if span.start_m <= span.unwrap(lap_distance_meters, self.layoutLength) < span.end_m:
                return span.benchmark
        return None

    def put_data(self, data: TelemetryLap):
        lap_time = data.lap_time_seconds

        if len(data.frames) == 0:
            raise ValueError("No data to put")

        distances = data.frame_column("lap_distance_meters")
        times_ms = data.frame_column("time_from_lap_start_ms")
        speeds = data.frame_column("speed_kph")
        positions_x = data.frame_column("position_x")
        positions_y = data.frame_column("position_y")
        positions_z = data.frame_column("position_z")
        lap_numbers = data.frame_column("lap_number")
        if np.isnan(positions_x[0]): raise ValueError("No position data")
        if np.isnan(speeds[0]): raise ValueError("No speed data")
        if np.any(lap_numbers != lap_numbers[0]):
            raise ValueError("Data contains multiple laps")

        start_time = float(times_ms[0])
        end_time = max(0.0, float(times_ms.max()))
        self.start_time = start_time / 1000.0
        self.max_speed = max(self.max_speed, float(speeds.max()))

        # Clamp distance to layout length to avoid index out of bounds, and the
        # index to the last segment for a distance exactly at the layout length.
        clamped = np.clip(distances, 0.0, self.layoutLength)
        segment_indices = np.minimum((clamped / SEGMENT_LENGTH).astype(int), len(self._segments) - 1)
        for segment_index, x, y, z, speed, time_ms in zip(
            segment_indices.tolist(),
            positions_x.tolist(),
            positions_y.tolist(),
            positions_z.tolist(),
            speeds.tolist(),
            times_ms.tolist(),
        ):
            self._segments[segment_index].add_sample(x, y, z, speed, time_ms)
        
        valued_segment = sum([1 for x in self._segments if x.samples>0])
        if valued_segment < 10:
            raise ValueError("INVALID LAP", len(self._segments), len(data.frames))
        
        if lap_time is not None and lap_time > 0:
            self.lap_time = lap_time
        else:
            self.lap_time = (end_time - start_time) / 1000.0       
             
        self._clock = LapClock.from_samples(distances, times_ms, self.lap_time, self.layoutLength)

        if self._session_best_time is None:  
            self._session_best_time = self.lap_time
        else: 
            if self.lap_time < self._session_best_time:
                self._session_best_time = self.lap_time     

        self.fix_gaps()
        self.calculate_inputs()
        self.populated = True

        self._validate_phases()

        return self._segments

    def calculate_inputs(self):
        """Estimate throttle and brake application per segment from speed and longitudinal acceleration."""
        model = build_input_curve_model(self._segments)
        estimates, diagnostics = estimate_segment_inputs(self._segments, model)

        for idx, s in enumerate(self._segments):
            s.throttle = estimates[idx].throttle
            s.brake = estimates[idx].brake

        logger.info(
            "Throttle/Brake Est: MaxCurve(log a0=%.6f k=%.6f), BrakeCurve(a0=%.6f a2=%.6f), "
            "AvgBrake=%.3f, MinBrake=%s, MaxBrake=%s, FullBrakeTime=%.3fs, Samples=%d",
            model.max_curve_log_a0,
            model.max_curve_log_k,
            model.brake_curve_a0,
            model.brake_curve_a2,
            diagnostics.avg_brake,
            f"{diagnostics.min_brake:.3f}" if diagnostics.min_brake is not None else "None",
            f"{diagnostics.max_brake:.3f}" if diagnostics.max_brake is not None else "None",
            diagnostics.full_brake_time,
            diagnostics.brake_count,
        )

    def _validate_phases(self) -> None:
        def _phase_window(center: SegmentSample) -> str:
            phases = []
            seg = center
            for _ in range(4):
                seg = seg.prev_segment if seg.prev_segment else seg
                phases.append(f"{seg.index}:{seg.phase}:{seg.samples}")
            phases = list(reversed(phases))
            phases.append(f"{center.index}:{center.phase}:{center.samples}")
            seg = center
            for _ in range(4):
                seg = seg.next_segment if seg.next_segment else seg
                phases.append(f"{seg.index}:{seg.phase}:{seg.samples}")
            return ", ".join(phases)

        for seg in self._segments:
            if seg.samples == 0:
                continue
            if seg.phase == PHASE_UNKNOWN:
                diag = (
                    f"speed={seg.speed}, prev_speed={seg.prev_segment.speed if seg.prev_segment else None}, "
                    f"next_speed={seg.next_segment.speed if seg.next_segment else None}, "
                    f"angle={seg.angle}, accel_lon={seg.accel_data_lon}, "
                    f"accel_lat={seg.accel_data_lat}, d_v={seg.d_v}, samples={seg.samples}"
                )
                raise ValueError(
                    f"Segment {seg.index} missing phase assignment; {diag}; phases around={_phase_window(seg)}"
                )
            prev = seg.prev_segment
            if prev is None or prev.samples == 0:
                continue
            if seg.phase == PHASE_MAX_ROT and prev.phase != PHASE_ENTRY:
                raise ValueError(f"Segment {seg.index} MAX_ROT without prior ENTRY (prev={prev.phase})")
            if seg.phase == PHASE_END and prev.phase not in (PHASE_ENTRY, PHASE_EXIT, PHASE_MAX_ROT):
                raise ValueError(f"Segment {seg.index} END with invalid prev phase {prev.phase}")
            if seg.phase == PHASE_TRANSITION and prev.phase not in (PHASE_MAX_ROT, PHASE_ENTRY, PHASE_EXIT):
                raise ValueError(f"Segment {seg.index} TRANSITION with invalid prev phase {prev.phase}")
            if seg.phase == PHASE_EXIT and prev.phase in (PHASE_ACCELERATION, PHASE_END):
                raise ValueError(f"Segment {seg.index} EXIT follows invalid prev phase {prev.phase}")

    def fix_gaps(self):
        logger.info("Attempting to fix gaps in SegmentedLap data...")
        segments_interpolated = 0
        gaps_found = False
        for i in range(len(self._segments)):
            current_segment = self._segments[i]
            if current_segment.samples == 0:
                prev = current_segment.prev_segment
                while (not prev.valid()) and prev != current_segment:
                    prev = prev.prev_segment
                    if prev == self._segments[i]:
                        prev = None
                        break

                next_seg = current_segment.next_segment
                while not (next_seg.valid()) and next_seg != current_segment:
                    next_seg = next_seg.next_segment
                    if next_seg == self._segments[i]:
                        next_seg = None
                        break

                if prev and next_seg and prev != next_seg:
                    gaps_found = True
                    si = prev.index
                    ei = next_seg.index

                    total_segments = len(self._segments)
                    gap_size = (ei - si + total_segments) % total_segments
                    if gap_size == 0: continue

                    logger.info(f"Found gap between valid segments {si} and {ei}. Gap size: {gap_size}")

                    for k in range(1, gap_size):
                        j = (si + k) % total_segments
                        to_populate = self._segments[j]

                        if to_populate.samples > 0:
                            continue

                        ratio = k / gap_size

                        to_populate.position = Point()
                        to_populate.position.x = prev.position.x * (1 - ratio) + next_seg.position.x * ratio
                        to_populate.position.y = prev.position.y * (1 - ratio) + next_seg.position.y * ratio
                        to_populate.position.z = prev.position.z * (1 - ratio) + next_seg.position.z * ratio
                        to_populate.speed = prev.speed * (1 - ratio) + next_seg.speed * ratio
                        if prev.elapsed_time is None or next_seg.elapsed_time is None:
                            raise ValueError(
                                f"Cannot interpolate elapsed_time for segment {j}: "
                                f"prev={prev.elapsed_time} next={next_seg.elapsed_time}"
                            )
                        to_populate.elapsed_time = prev.elapsed_time * (1 - ratio) + next_seg.elapsed_time * ratio
                        to_populate.samples = 1
                        to_populate.is_interpolated = True
                        segments_interpolated += 1
        self._recalculate_phases()

        if not gaps_found and segments_interpolated == 0:
            logger.info("No gaps found or fixed.")
        else:
            logger.info("Interpolated %d segments while fixing gaps.", segments_interpolated)

    def _recalculate_phases(self) -> None:
        for seg in self._segments:
            seg.phase = PHASE_UNKNOWN
            seg.accel_data_lat = None
            seg.accel_data_lon = None
            seg.d_v = None
        for seg in self._segments:
            if seg.samples == 0:
                continue
            seg.recalculate()
