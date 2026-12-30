# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Lift-and-coast planning: find braking zones and allocate lift metres to hit a fuel target.

Each zone is priced by ``lift_model`` (time lost) and ``fuel_rate_model`` (fuel
saved); the greedy optimiser fills cheapest seconds-per-litre first.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import List, Sequence

from coaching.fuel_rate_model import FuelRateModel
from coaching.lift_model import DecelCurve, max_useful_lift_m, simulate_zone_lift
from models.track.segment_sample import PHASE_BRAKING, PHASE_ENTRY

logger = logging.getLogger(__name__)

_KMH_TO_MS = 1.0 / 3.6
_SEG_LEN_M = 10.0
_BRAKING_PHASES = frozenset({PHASE_BRAKING, PHASE_ENTRY})

# A lift is executed off the braking boards, so it is allocated and spoken in
# the units the driver can actually see. Anything finer is a number they cannot
# hit, and a zone whose cap will not hold one whole step is not worth calling.
DEFAULT_LIFT_STEP_M = 50.0

# Four big lifts beat eight small ones the driver has to remember. Concentrating
# the metres also costs nothing: the greedy fills cheapest-marginal-first, so the
# zones it opens first are the ones where lifting is cheapest per litre anyway.
DEFAULT_MAX_LIFT_ZONES = 4

DEFAULT_MIN_CORNER_DROP_MS = 5.0


@dataclass(frozen=True)
class BrakingZone:
    corner_segment_index: int
    approach_speed_ms: float        # top speed at the end of the straight, before braking
    corner_entry_speed_ms: float    # minimum speed through the braking zone
    straight_length_m: float        # accelerating straight before the brake point


@dataclass(frozen=True)
class ZoneLift:
    zone: BrakingZone
    lift_m: float
    delta_time_s: float
    fuel_saved_liters: float


@dataclass(frozen=True)
class LiftPlan:
    lifts: List[ZoneLift]
    total_delta_time_s: float
    total_fuel_saved_liters: float


def find_braking_zones(
    segments: Sequence[object],
    *,
    segment_length_m: float = _SEG_LEN_M,
    min_corner_drop_ms: float = DEFAULT_MIN_CORNER_DROP_MS,
) -> List[BrakingZone]:
    """
    Detect braking zones from the segmented lap's phase classification.

    A zone is a contiguous run of braking/entry segments; the corner entry speed is
    the run's minimum speed, the approach speed is the speed just before the run, and
    the straight length is the accelerating run preceding it.
    """
    n = len(segments)
    zones: List[BrakingZone] = []
    accel_run_start = 0
    i = 0
    while i < n:
        if getattr(segments[i], "phase", None) in _BRAKING_PHASES:
            j = i
            while j < n and getattr(segments[j], "phase", None) in _BRAKING_PHASES:
                j += 1
            run = segments[i:j]
            speeds_ms = [s.speed * _KMH_TO_MS for s in run if s.speed is not None]
            if speeds_ms:
                corner_entry = min(speeds_ms)
                if i > 0 and segments[i - 1].speed is not None:
                    approach = segments[i - 1].speed * _KMH_TO_MS
                else:
                    approach = max(speeds_ms)
                straight_length = max(0.0, (i - accel_run_start) * segment_length_m)
                if approach - corner_entry >= min_corner_drop_ms:
                    zones.append(BrakingZone(
                        corner_segment_index=i,
                        approach_speed_ms=approach,
                        corner_entry_speed_ms=corner_entry,
                        straight_length_m=straight_length,
                    ))
            i = j
            accel_run_start = j
        else:
            i += 1
    return zones


def _zone_net_liters_per_meter(zone: BrakingZone, fuel_model: FuelRateModel) -> float:
    """Fuel saved per metre of lift: full-throttle cost minus coast cost at approach speed."""
    accel = fuel_model.accel_liters_per_meter(zone.approach_speed_ms)
    coast = fuel_model.coast_liters_per_meter(zone.approach_speed_ms)
    return max(0.0, accel - coast)


def plan_lifts(
    zones: Sequence[BrakingZone],
    coast_decel: DecelCurve,
    brake_decel: DecelCurve,
    fuel_model: FuelRateModel,
    target_fuel_saved_liters: float,
    *,
    lift_step_m: float = DEFAULT_LIFT_STEP_M,
    max_zones: int = DEFAULT_MAX_LIFT_ZONES,
) -> LiftPlan:
    """Greedily assign lift metres to zones to hit the fuel target at minimum time cost.

    Each step adds ``lift_step_m`` to the zone with the cheapest marginal
    seconds-per-litre, opening at most ``max_zones``. Stops at target or when all
    zones are capped.
    """
    if target_fuel_saved_liters <= 0 or not zones:
        return LiftPlan([], 0.0, 0.0)
    if lift_step_m <= 0:
        raise ValueError(f"lift_step_m must be positive metres, got {lift_step_m}")
    if max_zones <= 0:
        raise ValueError(f"max_zones must be at least 1, got {max_zones}")

    caps: List[float] = []
    net_lpm: List[float] = []
    for zone in zones:
        physical_max = max_useful_lift_m(
            coast_decel, brake_decel, zone.approach_speed_ms, zone.corner_entry_speed_ms
        )
        usable = min(physical_max, zone.straight_length_m)
        caps.append(math.floor(usable / lift_step_m) * lift_step_m)
        net_lpm.append(_zone_net_liters_per_meter(zone, fuel_model))

    lifts = [0.0 for _ in zones]

    def delta_time_at(i: int, lift_m: float) -> float:
        if lift_m <= 0.0:
            return 0.0
        return simulate_zone_lift(
            coast_decel, brake_decel,
            zones[i].approach_speed_ms, zones[i].corner_entry_speed_ms, lift_m,
        ).delta_time_s

    total_fuel = 0.0
    while total_fuel < target_fuel_saved_liters:
        best_i = -1
        best_marginal = float("inf")
        best_new_lift = 0.0
        opened = sum(1 for lift in lifts if lift > 0.0)
        for i in range(len(zones)):
            if net_lpm[i] <= 0.0 or lifts[i] >= caps[i] - 1e-9:
                continue
            if lifts[i] <= 0.0 and opened >= max_zones:
                continue  # the driver's four zones are chosen; deepen them instead
            new_lift = min(lifts[i] + lift_step_m, caps[i])
            d_fuel = (new_lift - lifts[i]) * net_lpm[i]
            if d_fuel <= 0.0:
                continue
            marginal = (delta_time_at(i, new_lift) - delta_time_at(i, lifts[i])) / d_fuel
            if marginal < best_marginal:
                best_marginal = marginal
                best_i = i
                best_new_lift = new_lift
        if best_i < 0:
            break  # every zone capped; cannot save more
        lifts[best_i] = best_new_lift
        total_fuel = sum(lifts[i] * net_lpm[i] for i in range(len(zones)))

    plan_lifts_list: List[ZoneLift] = []
    for i, zone in enumerate(zones):
        if lifts[i] <= 0.0:
            continue
        plan_lifts_list.append(ZoneLift(
            zone=zone,
            lift_m=lifts[i],
            delta_time_s=delta_time_at(i, lifts[i]),
            fuel_saved_liters=lifts[i] * net_lpm[i],
        ))

    plan = LiftPlan(
        lifts=plan_lifts_list,
        total_delta_time_s=sum(z.delta_time_s for z in plan_lifts_list),
        total_fuel_saved_liters=sum(z.fuel_saved_liters for z in plan_lifts_list),
    )
    logger.info(
        "Planned lifts: zones=%d total_fuel_saved=%.3fL target=%.3fL total_time_cost=%.3fs",
        len(plan.lifts), plan.total_fuel_saved_liters, target_fuel_saved_liters,
        plan.total_delta_time_s,
    )
    return plan


def render_lift_plan(plan: LiftPlan) -> str:
    """A spoken lift plan: one distance and a zone count.

    Quotes the upper median lift so a split plan errs towards saving more fuel.
    """
    if not plan.lifts:
        return "Full beans, no fuel saving needed."
    lifts = sorted(int(round(zone_lift.lift_m)) for zone_lift in plan.lifts)
    metres = lifts[len(lifts) // 2]
    if len(lifts) == 1:
        return f"Lift {metres} meters into your heaviest braking zone."
    return f"Lift {metres} meters into your {len(lifts)} heaviest braking zones."
