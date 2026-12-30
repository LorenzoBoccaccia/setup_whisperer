# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Fuel-flow-vs-speed model, split by throttle regime, fitted from lap frames.

Acceleration flow is fitted vs speed; coasting flow is a robust constant. Litres
per metre is ``flow / speed`` for the lift-and-coast simulator.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from models.telemetry import PlayerTelemetryLap

logger = logging.getLogger(__name__)

_KMH_TO_MS = 1.0 / 3.6
DEFAULT_ACCEL_THROTTLE = 0.8     # >= this throttle (and not braking) counts as full-throttle
DEFAULT_COAST_THROTTLE = 0.05    # <= this throttle counts as coasting/overrun
DEFAULT_MAX_FRAME_GAP_S = 0.5    # skip pairs spanning a stall/pause/lap boundary
MIN_SPEED_MS = 5.0
MIN_ACCEL_SAMPLES = 10
_SPEED_BUCKET_MS = 5.0


@dataclass(frozen=True)
class FuelRateModel:
    accel_flow_coeffs: np.ndarray   # poly(speed_ms) -> acceleration fuel flow, L/s
    accel_flow_poly: np.poly1d
    coast_flow_lps: float           # ~constant overrun fuel flow, L/s
    accel_samples: int
    coast_samples: int
    fit_speed_min_ms: float         # speed range the polynomial was actually fitted over
    fit_speed_max_ms: float

    def accel_flow_lps(self, speed_ms: float) -> float:
        """Full-throttle fuel flow, held flat outside the fitted speed range."""
        clamped = min(max(float(speed_ms), self.fit_speed_min_ms), self.fit_speed_max_ms)
        return max(0.0, float(self.accel_flow_poly(clamped)))

    def accel_liters_per_meter(self, speed_ms: float) -> float:
        if speed_ms <= 0:
            raise ValueError(f"speed_ms must be > 0, got {speed_ms}")
        return self.accel_flow_lps(speed_ms) / speed_ms

    def coast_liters_per_meter(self, speed_ms: float) -> float:
        if speed_ms <= 0:
            raise ValueError(f"speed_ms must be > 0, got {speed_ms}")
        return self.coast_flow_lps / speed_ms


def _bucketed_polyfit(
    speeds: np.ndarray, flows: np.ndarray
) -> tuple[np.ndarray, float, float]:
    """Robust fit of flow vs speed: median per speed bucket, then a low-order poly.

    Returns coefficients and the valid speed range (span of fitted bucket centres).
    """
    lo, hi = float(speeds.min()), float(speeds.max())
    if hi - lo < _SPEED_BUCKET_MS:
        return np.array([float(np.median(flows))]), lo, hi  # too little range -> constant
    edges = np.arange(lo, hi + _SPEED_BUCKET_MS, _SPEED_BUCKET_MS)
    centers: List[float] = []
    medians: List[float] = []
    for i in range(len(edges) - 1):
        mask = (speeds >= edges[i]) & (speeds < edges[i + 1])
        if np.any(mask):
            centers.append(float(np.mean(speeds[mask])))
            medians.append(float(np.median(flows[mask])))
    if len(centers) < 2:
        return np.array([float(np.median(flows))]), lo, hi
    degree = 2 if len(centers) >= 4 else 1
    return np.polyfit(np.array(centers), np.array(medians), degree), min(centers), max(centers)


def _frame_pairs(
    lap: PlayerTelemetryLap, max_frame_gap_s: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(speed m/s, fuel flow L/s, throttle, brake) over each pair of consecutive frames.

    Speed is the pair's mean, throttle and brake the first frame's, NaN where a
    frame has no reading. Only pairs at most ``max_frame_gap_s`` apart with a
    finite flow at ``MIN_SPEED_MS`` or more are kept.
    """
    dt_s = np.diff(lap.frame_column("time_from_lap_start_ms")) / 1000.0
    paired = (dt_s > 0.0) & (dt_s <= max_frame_gap_s)
    fuel = lap.frame_column("fuel_liters")
    speed_kph = lap.frame_column("speed_kph")
    flow = (fuel[:-1] - fuel[1:])[paired] / dt_s[paired]
    speed_ms = (0.5 * (speed_kph[:-1] + speed_kph[1:]) * _KMH_TO_MS)[paired]
    throttle = lap.frame_column("throttle")[:-1][paired]
    brake = lap.frame_column("brake")[:-1][paired]
    kept = np.isfinite(flow) & (speed_ms >= MIN_SPEED_MS)
    return speed_ms[kept], flow[kept], throttle[kept], brake[kept]


def build_fuel_rate_model(
    lap: PlayerTelemetryLap,
    *,
    accel_throttle: float = DEFAULT_ACCEL_THROTTLE,
    coast_throttle: float = DEFAULT_COAST_THROTTLE,
    max_frame_gap_s: float = DEFAULT_MAX_FRAME_GAP_S,
) -> Optional[FuelRateModel]:
    """Fit a FuelRateModel from a completed lap; None if too few full-throttle samples."""
    speed_ms, flow, throttle, brake = _frame_pairs(lap, max_frame_gap_s)
    # A missing reading is NaN: no brake reading counts as off the brake, and no
    # throttle reading as neither accelerating nor coasting.
    accelerating = (throttle >= accel_throttle) & ~(brake > 0.1) & (flow > 0.0)
    coast_flows = np.maximum(flow[throttle <= coast_throttle], 0.0)
    accel_samples = int(np.count_nonzero(accelerating))

    if accel_samples < MIN_ACCEL_SAMPLES:
        logger.info("Insufficient full-throttle samples for fuel-rate model: %d", accel_samples)
        return None

    accel_coeffs, fit_lo, fit_hi = _bucketed_polyfit(speed_ms[accelerating], flow[accelerating])
    coast_lps = float(np.median(coast_flows)) if coast_flows.size else 0.0
    model = FuelRateModel(
        accel_flow_coeffs=accel_coeffs,
        accel_flow_poly=np.poly1d(accel_coeffs),
        coast_flow_lps=max(0.0, coast_lps),
        accel_samples=accel_samples,
        coast_samples=int(coast_flows.size),
        fit_speed_min_ms=fit_lo,
        fit_speed_max_ms=fit_hi,
    )
    # Logged because the fitted range decides whether a probe is measured or held.
    logger.info(
        "Built fuel-rate model: accel_samples=%d coast_samples=%d coast_flow=%.4fL/s "
        "fit_range=%.1f-%.1fm/s accel_flow@50m/s=%.4fL/s",
        model.accel_samples,
        model.coast_samples,
        model.coast_flow_lps,
        model.fit_speed_min_ms,
        model.fit_speed_max_ms,
        model.accel_flow_lps(50.0),
    )
    return model
