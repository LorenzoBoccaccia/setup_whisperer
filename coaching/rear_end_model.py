# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Reference-profile rear-end contact prediction.

Integrates both cars forward from their actual speeds under the reference lap's
position-dependent braking deceleration, avoiding braking-zone false alarms from
raw closing speed.
"""
from __future__ import annotations

from typing import Callable, Optional

from models.track.constants import SEGMENT_LENGTH

_KPH_TO_MPS = 1.0 / 3.6


def reference_decel_mps2_at(reference_lap, distance_m: float) -> Optional[float]:
    """Reference braking deceleration (m/s^2, >= 0) at a spline distance.

    ``a = (v0^2 - v1^2) / (2 * segment_length)`` when slowing, else 0. Distance wraps
    into the lap; returns None when either covering segment has no speed."""
    segments = reference_lap.segments
    n = len(segments)
    if n == 0:
        return None
    idx = int(distance_m // SEGMENT_LENGTH) % n
    v0 = segments[idx].speed
    v1 = segments[(idx + 1) % n].speed
    if v0 is None or v1 is None:
        return None
    v0 *= _KPH_TO_MPS
    v1 *= _KPH_TO_MPS
    if v1 >= v0:
        return 0.0
    return (v0 * v0 - v1 * v1) / (2.0 * SEGMENT_LENGTH)


def predict_rear_contact_time(
    lead_distance_m: float,
    lead_speed_mps: float,
    trail_distance_m: float,
    trail_speed_mps: float,
    reference_decel_at: Callable[[float], Optional[float]],
    car_length_m: float = 4.0,
    horizon_s: float = 2.5,
    dt_s: float = 0.02,
) -> Optional[float]:
    """Time until the trailing car's front bumper reaches the leading car's rear.

    Both cars brake or hold speed along ``reference_decel_at``; never accelerate.
    Distances are on the shared spline (de-wrapped) with contact at separation
    ``car_length_m``. Returns seconds within ``horizon_s``, else None.
    """
    s_lead, v_lead = lead_distance_m, lead_speed_mps
    s_trail, v_trail = trail_distance_m, trail_speed_mps

    gap = (s_lead - s_trail) - car_length_m
    if gap <= 0.0:
        return 0.0  # already within a car length directly behind — contact now

    prev_gap = gap
    t = 0.0
    while t < horizon_s:
        a_lead = reference_decel_at(s_lead)
        a_trail = reference_decel_at(s_trail)
        if a_lead is None or a_trail is None:
            return None  # reference gap — cannot solve, stay silent
        v_lead = max(0.0, v_lead - a_lead * dt_s)
        v_trail = max(0.0, v_trail - a_trail * dt_s)
        s_lead += v_lead * dt_s
        s_trail += v_trail * dt_s
        t += dt_s
        gap = (s_lead - s_trail) - car_length_m
        if gap <= 0.0:
            return t
        # Trailer no longer gaining and the gap is opening back up: the braking
        # interaction is resolved without contact — stop.
        if v_trail <= v_lead and gap >= prev_gap:
            return None
        prev_gap = gap
    return None
