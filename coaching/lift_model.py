# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Forward lift-and-coast simulator from fitted coast and braking deceleration curves.

Compares holding full throttle then braking against coasting from a lift point then
braking later, both reaching the same corner entry speed; pure kinematics.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from models.track.segmented_lap import InputCurveModel

logger = logging.getLogger(__name__)

DecelCurve = Callable[[np.ndarray], np.ndarray]  # speed (m/s) -> deceleration magnitude (m/s^2), > 0

_INTEGRATION_STEPS = 256
_KPH_PER_MS = 3.6


@dataclass(frozen=True)
class ZoneLiftResult:
    """Cost of lifting before one braking zone (pure kinematics)."""
    requested_lift_m: float
    applied_lift_m: float            # capped at max_useful_lift_m
    max_useful_lift_m: float         # beyond this, coasting alone undershoots corner entry
    delta_time_s: float              # time lost vs full beans over the same stretch (>= 0)
    feasible: bool                   # requested lift was within the useful range

    @property
    def wot_distance_removed_m(self) -> float:
        """Distance of wide-open-throttle running replaced by coasting (fuel-relevant)."""
        return self.applied_lift_m

    def fuel_saved_liters(self, wot_liters_per_meter: float) -> float:
        if wot_liters_per_meter < 0:
            raise ValueError(f"wot_liters_per_meter must be >= 0, got {wot_liters_per_meter}")
        return self.wot_distance_removed_m * wot_liters_per_meter

    def seconds_per_liter(self, wot_liters_per_meter: float) -> float:
        """Marginal exchange rate; +inf when no fuel is saved."""
        fuel = self.fuel_saved_liters(wot_liters_per_meter)
        if fuel <= 0.0:
            return float("inf")
        return self.delta_time_s / fuel


def _integrate_decel(decel: DecelCurve, v_lo: float, v_hi: float, steps: int) -> tuple[float, float]:
    """
    Distance and time to decelerate from v_hi down to v_lo under decel(v).

    Uses a = v dv/ds, so ds = v/a dv and dt = 1/a dv, integrated over a speed grid.
    """
    if v_hi <= v_lo:
        return 0.0, 0.0
    grid = np.linspace(v_lo, v_hi, steps)
    a = np.broadcast_to(np.asarray(decel(grid), dtype=float), grid.shape)
    if np.any(a <= 0.0) or not np.all(np.isfinite(a)):
        raise ValueError("Deceleration curve must be finite and positive over the speed range")
    distance = float(np.trapezoid(grid / a, grid))
    time = float(np.trapezoid(1.0 / a, grid))
    return distance, time


def max_useful_lift_m(
    coast_decel: DecelCurve,
    brake_decel: DecelCurve,
    approach_speed_ms: float,
    corner_entry_speed_ms: float,
    *,
    steps: int = _INTEGRATION_STEPS,
) -> float:
    """Largest lift that still reaches corner entry speed via coasting then braking."""
    if approach_speed_ms <= corner_entry_speed_ms:
        return 0.0
    coast_full, _ = _integrate_decel(coast_decel, corner_entry_speed_ms, approach_speed_ms, steps)
    brake_full, _ = _integrate_decel(brake_decel, corner_entry_speed_ms, approach_speed_ms, steps)
    return max(0.0, coast_full - brake_full)


def simulate_zone_lift(
    coast_decel: DecelCurve,
    brake_decel: DecelCurve,
    approach_speed_ms: float,
    corner_entry_speed_ms: float,
    lift_distance_m: float,
    *,
    steps: int = _INTEGRATION_STEPS,
) -> ZoneLiftResult:
    """
    Time cost of lifting ``lift_distance_m`` before a braking zone.

    Both trajectories cover the same stretch (lift point → corner entry) and reach
    ``corner_entry_speed_ms`` at the corner; only the throttle/brake split differs.
    """
    v0 = float(approach_speed_ms)
    vc = float(corner_entry_speed_ms)
    n_max = max_useful_lift_m(coast_decel, brake_decel, v0, vc, steps=steps)

    if lift_distance_m <= 0.0 or v0 <= vc or n_max <= 0.0:
        return ZoneLiftResult(
            requested_lift_m=max(0.0, float(lift_distance_m)),
            applied_lift_m=0.0,
            max_useful_lift_m=n_max,
            delta_time_s=0.0,
            feasible=lift_distance_m <= n_max,
        )

    feasible = lift_distance_m <= n_max
    n_eff = min(float(lift_distance_m), n_max)

    s_brake, t_brake = _integrate_decel(brake_decel, vc, v0, steps)
    window = s_brake + n_eff
    baseline_time = n_eff / v0 + t_brake

    # Solve for the brake-onset speed v_b1: coast v0->v_b1 then brake v_b1->vc must
    # exactly fill `window`. f(v_b1) is monotonically decreasing in v_b1.
    def window_residual(v_b1: float) -> float:
        coast_dist, _ = _integrate_decel(coast_decel, v_b1, v0, steps)
        brake_dist, _ = _integrate_decel(brake_decel, vc, v_b1, steps)
        return coast_dist + brake_dist - window

    lo, hi = vc, v0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if window_residual(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    v_b1 = 0.5 * (lo + hi)

    _, coast_time = _integrate_decel(coast_decel, v_b1, v0, steps)
    _, brake_time = _integrate_decel(brake_decel, vc, v_b1, steps)
    delta_time = max(0.0, (coast_time + brake_time) - baseline_time)

    return ZoneLiftResult(
        requested_lift_m=float(lift_distance_m),
        applied_lift_m=n_eff,
        max_useful_lift_m=n_max,
        delta_time_s=delta_time,
        feasible=feasible,
    )


def coast_decel_from_model(model: "InputCurveModel") -> DecelCurve:
    """Coast (drag) deceleration magnitude in m/s^2 as a function of speed in m/s."""
    def decel(v_ms: np.ndarray) -> np.ndarray:
        return -model.coast_curve_poly(np.asarray(v_ms) * _KPH_PER_MS)
    return decel


def brake_decel_from_model(model: "InputCurveModel") -> DecelCurve:
    """Braking deceleration magnitude in m/s^2 as a function of speed in m/s."""
    def decel(v_ms: np.ndarray) -> np.ndarray:
        v_kph = np.asarray(v_ms) * _KPH_PER_MS
        return model.brake_curve_a0 + model.brake_curve_a2 * (v_kph ** 2)
    return decel
