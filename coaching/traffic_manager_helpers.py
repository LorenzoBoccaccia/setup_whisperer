# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations
import math
from typing import Callable, Dict, List, Optional, Any, TYPE_CHECKING

if TYPE_CHECKING:
    from game_monitor.tracking.driver_registry import DriverRegistry
from models.telemetry import DriverTelemetry
from models.track import SegmentedLap


def _segment_elapsed_seconds(segment: Any) -> float:
    if segment.elapsed_time is None:
        raise ValueError(f"Missing elapsed_time on reference segment index={segment.index}")
    return segment.elapsed_time / 1000.0


def _lap_time_seconds(reference_lap: SegmentedLap) -> float:
    if reference_lap.lap_time is None or reference_lap.lap_time <= 0:
        raise ValueError(
            f"TrafficCoach: reference lap time missing for traffic warning lap_time={reference_lap.lap_time}"
        )
    return reference_lap.lap_time


def _time_ahead_seconds(segment: Any, player_time: float, lap_time: float) -> float:
    delta = _segment_elapsed_seconds(segment) - player_time
    if delta < 0:
        delta += lap_time
    return delta


def _distance_delta_m(
    track_length: float,
    driver_lap_distance_meters: float,
    player_lap_distance_meters: float,
) -> float:
    if track_length <= 0:
        raise ValueError(f"Invalid track length for traffic warning length={track_length}")
    distance_m = driver_lap_distance_meters - player_lap_distance_meters
    half_track = track_length / 2.0
    if distance_m > half_track:
        distance_m -= track_length
    elif distance_m < -half_track:
        distance_m += track_length
    return distance_m


def _velocity_alignment_deg(
    segment: Any,
    driver: DriverTelemetry,
    segment_vectors: Callable[[Any], tuple[float, float, float, float]],
    zero_velocity_alignment_deg: float,
) -> float:
    if driver.velocity_x is None or driver.velocity_z is None:
        raise ValueError(f"Missing driver velocity for traffic alignment driver={driver.driver_id}")
    vx = driver.velocity_x
    vz = driver.velocity_z
    v_len = math.hypot(vx, vz)
    if v_len == 0:
        return zero_velocity_alignment_deg
    tx, tz, _, _ = segment_vectors(segment)
    dot = (vx * tx + vz * tz) / v_len
    dot = max(-1.0, min(1.0, dot))
    return math.degrees(math.acos(dot))


def _lateral_offset_m(
    segment: Any,
    driver: DriverTelemetry,
    pos: Callable[[DriverTelemetry], tuple[float, float]],
    segment_vectors: Callable[[Any], tuple[float, float, float, float]],
) -> float:
    if segment.position is None:
        raise ValueError(f"Missing segment position for traffic classification segment={segment.index}")
    _, _, nx, nz = segment_vectors(segment)
    x, z = pos(driver)
    dx = x - segment.position.x
    dz = z - segment.position.z
    return dx * nx + dz * nz


def _lane_from_offset(
    offset_m: float,
    lane_side_threshold_m: float,
    previous_lane: Optional[str] = None,
    hysteresis_m: float = 0.0,
) -> str:
    """Classify a car's lane, holding a side lane until it clears the threshold
    by `hysteresis_m` (prevents flicker and repeated corrections on jitter)."""
    exit_threshold_m = lane_side_threshold_m - hysteresis_m
    if previous_lane == "left" and offset_m >= exit_threshold_m:
        return "left"
    if previous_lane == "right" and offset_m <= -exit_threshold_m:
        return "right"
    if offset_m >= lane_side_threshold_m:
        return "left"
    if offset_m <= -lane_side_threshold_m:
        return "right"
    return "center"


def _predict_intercept(
    entry: Dict[str, object],
    reference_lap: SegmentedLap,
    time_by_segment: Dict[int, float],
    player_time: float,
    lap_time: float,
    max_intercept_window_seconds: float,
    zero_speed_kph: float,
    kph_to_mps: float,
    crash_alignment_threshold_deg: float,
    segment_length: float,
    segment_vectors: Callable[[Any], tuple[float, float, float, float]],
    zero_velocity_alignment_deg: float,
) -> Optional[dict]:
    driver = entry["driver"]
    current_seg = entry["segment"]
    driver_speed_kph = driver.speed_kph
    if driver_speed_kph is None:
        raise ValueError(f"Missing driver speed for traffic intercept driver={driver.driver_id}")
    if driver.velocity_x is None or driver.velocity_z is None:
        raise ValueError(f"Missing driver velocity for traffic intercept driver={driver.driver_id}")

    is_crashed = entry["is_crashed"]
    stopped = is_crashed and driver_speed_kph <= zero_speed_kph
    if stopped:
        player_time_to_segment = _time_ahead_seconds(current_seg, player_time, lap_time)
        if player_time_to_segment > max_intercept_window_seconds:
            return None
        return {
            "segment": current_seg,
            "time": player_time_to_segment,
        }

    speed_frozen = is_crashed and entry["alignment_deg"] > crash_alignment_threshold_deg
    driver_time = 0.0
    visited = 0
    while visited < len(reference_lap.segments):
        player_time_to_segment = time_by_segment.get(current_seg.index)
        if player_time_to_segment is not None and driver_time >= player_time_to_segment:
            return {
                "segment": current_seg,
                "time": player_time_to_segment,
            }
        if driver_speed_kph <= zero_speed_kph:
            if player_time_to_segment is None:
                return None
            return {
                "segment": current_seg,
                "time": player_time_to_segment,
            }
        speed_ms = driver_speed_kph * kph_to_mps
        driver_time += segment_length / speed_ms
        if driver_time > max_intercept_window_seconds and player_time_to_segment is None:
            break
        next_seg = current_seg.next_segment
        if next_seg is None:
            raise ValueError(
                f"Missing segment link for traffic intercept driver={driver.driver_id} "
                f"segment={current_seg.index}"
            )

        if speed_frozen:
            if (
                _velocity_alignment_deg(
                    next_seg,
                    driver,
                    segment_vectors,
                    zero_velocity_alignment_deg,
                )
                <= crash_alignment_threshold_deg
            ):
                speed_frozen = False

        if not speed_frozen:
            if next_seg.d_v is None:
                raise ValueError(
                    f"Missing segment delta speed for traffic intercept driver={driver.driver_id} "
                    f"segment={next_seg.index}"
                )
            if current_seg.speed is None:
                raise ValueError(
                    f"Missing segment speed for traffic intercept driver={driver.driver_id} "
                    f"segment={current_seg.index}"
                )

            speed_ratio = driver_speed_kph / current_seg.speed if current_seg.speed > 0 else 0.0
            scaled_delta = next_seg.d_v * speed_ratio
            driver_speed_kph += scaled_delta
            if driver_speed_kph < 0:
                driver_speed_kph = 0.0

        current_seg = next_seg
        visited += 1
    return None


def _prune_announced_behind_player(
    announced_state: Dict[str, str],
    drivers: DriverRegistry,
    track_length: float,
    player_lap_distance_meters: float,
) -> None:
    """Drop announced crash hazards the player has cleared.

    Cleared when the hazard falls behind the player or its driver leaves the
    registry.
    """
    for driver_id in list(announced_state.keys()):
        driver = drivers.get(driver_id)
        if driver is None:
            announced_state.pop(driver_id, None)
            continue
        if _distance_delta_m(track_length, driver.lap_distance_meters, player_lap_distance_meters) <= 0:
            announced_state.pop(driver_id, None)


def _announce_transitions(
    announced_state: Dict[str, str],
    current_state_by_id: Dict[str, str],
    traffic_crashed: str,
    debounced_alert: Callable[..., bool],
) -> None:
    previous_state_by_id = dict(announced_state)
    if not previous_state_by_id:
        return
    current_crash_ids = {
        driver_id
        for driver_id, state in current_state_by_id.items()
        if state == traffic_crashed
    }

    if not current_state_by_id:
        gone_ids = ",".join(sorted(previous_state_by_id.keys()))
        debounced_alert("Gone.", context="traffic_transition gone", driver_id=gone_ids)
        announced_state.clear()
        return

    crashed_before = {
        driver_id for driver_id, state in previous_state_by_id.items() if state == traffic_crashed
    }

    if crashed_before and not current_crash_ids:
        recovered_ids = ",".join(sorted(crashed_before))
        debounced_alert(
            "Crash recovering.",
            context="traffic_transition crash_recovering",
            driver_id=recovered_ids,
        )

    for driver_id, prev_state in previous_state_by_id.items():
        current_state = current_state_by_id.get(driver_id)
        if current_state is None:
            announced_state.pop(driver_id, None)
            continue
        if current_state != prev_state:
            announced_state[driver_id] = current_state


INCIDENT_BLOCKED = "blocked"


def _group_incidents(
    crashed_cars: List[dict],
    incident_separation_seconds: float,
) -> List[List[dict]]:
    """Split the hazards ahead into distinct incidents by player arrival time.

    Single-linkage on the gap between consecutive cars: cars within
    incident_separation_seconds form one incident.
    """
    ordered = sorted(crashed_cars, key=lambda entry: entry["intercept_time"])
    incidents: List[List[dict]] = []
    for entry in ordered:
        if incidents and (
            entry["intercept_time"] - incidents[-1][-1]["intercept_time"]
            < incident_separation_seconds
        ):
            incidents[-1].append(entry)
        else:
            incidents.append([entry])
    return incidents


def _incident_recommendation(incident: List[dict]) -> str:
    """The lane to take through one incident, or blocked when there is none."""
    left_count = sum(1 for hazard in incident if hazard["lane"] == "left")
    right_count = sum(1 for hazard in incident if hazard["lane"] == "right")
    center_count = sum(1 for hazard in incident if hazard["lane"] == "center")
    if left_count > 0 and right_count > 0 and center_count > 0:
        return INCIDENT_BLOCKED
    lead_lane = incident[0]["lane"]
    if lead_lane == "left":
        return "right"
    if lead_lane == "right":
        return "left"
    if right_count == 0:
        return "right"
    if left_count == 0:
        return "left"
    return INCIDENT_BLOCKED


def _previous_recommendation(
    driver_ids: frozenset,
    announced_incidents: List[dict],
) -> Optional[str]:
    """What we last told the driver to do about this incident, if anything.

    Matched across frames by shared cars, not by position.
    """
    best: Optional[str] = None
    best_overlap = 0
    for announced in announced_incidents:
        overlap = len(driver_ids & announced["driver_ids"])
        if overlap > best_overlap:
            best_overlap = overlap
            best = announced["recommendation"]
    return best


def _incident_word(
    incident: List[dict],
    recommendation: str,
    reference_lap: SegmentedLap,
    turn_direction_from_benchmark: Callable[..., int],
    side_label: Callable[..., str],
    segment_length: float,
) -> Optional[str]:
    if recommendation == INCIDENT_BLOCKED:
        return None
    intercept_segment = incident[0]["intercept_segment"]
    benchmark = reference_lap.get_sector_benchmark_at_distance(
        intercept_segment.index * segment_length
    )
    turn_direction = turn_direction_from_benchmark(benchmark) if benchmark else 0
    return side_label(recommendation, turn_direction != 0, turn_direction)


def _plan_message(plan: List[dict], is_correction: bool) -> str:
    """Render the whole sequence as one instruction.

    Phrases join with "then" in player order; "Stay" marks no movement needed.
    A correction leads with "No" and drops the opening "Go".
    """
    if plan and plan[0]["recommendation"] == INCIDENT_BLOCKED:
        # "No brake!" is one dropped comma away from meaning its opposite; a
        # newly blocked road is the plain imperative, still flagged urgent.
        is_correction = False
    parts: List[str] = []
    previous_recommendation: Optional[str] = None
    for position, item in enumerate(plan):
        recommendation = item["recommendation"]
        word = item["word"]
        if recommendation == INCIDENT_BLOCKED:
            if recommendation == previous_recommendation:
                phrase = "stay braking"
            elif position == 0 and not is_correction:
                phrase = "Brake"
            else:
                phrase = "brake"
        elif recommendation == previous_recommendation:
            phrase = f"stay {word}"
        elif position == 0 and not is_correction:
            phrase = f"Go {word}"
        else:
            phrase = word
        parts.append(phrase)
        previous_recommendation = recommendation
    body = " then ".join(parts)
    return f"No {body}!" if is_correction else f"{body}!"


def _announce_incidents(
    crashed_cars: List[dict],
    reference_lap: SegmentedLap,
    turn_direction_from_benchmark: Callable[..., int],
    side_label: Callable[..., str],
    debounced_alert: Callable[..., bool],
    announced_state: Dict[str, str],
    announced_incidents: List[dict],
    traffic_crashed: str,
    segment_length: float,
    incident_separation_seconds: float,
) -> None:
    """Announce the sequence of incidents ahead, and correct it when it moves.

    The plan is rebuilt from the live hazard set every frame; silence means
    nothing about the plan changed.
    """
    if not crashed_cars:
        announced_incidents.clear()
        return

    plan: List[dict] = []
    is_correction = False
    for incident in _group_incidents(crashed_cars, incident_separation_seconds):
        recommendation = _incident_recommendation(incident)
        driver_ids = frozenset(hazard["driver_id"] for hazard in incident)
        announced = _previous_recommendation(driver_ids, announced_incidents)
        if announced is not None and announced != recommendation:
            is_correction = True
        plan.append(
            {
                "driver_ids": driver_ids,
                "recommendation": recommendation,
                "incident": incident,
                "lead_driver_id": incident[0]["driver_id"],
            }
        )

    sequence = [item["recommendation"] for item in plan]
    announced_sequence = [item["recommendation"] for item in announced_incidents]
    if not is_correction and sequence == announced_sequence:
        return

    # Only once there is something to say: this runs on every frame the player
    # has a hazard ahead, and most of them change nothing.
    for item in plan:
        item["word"] = _incident_word(
            item["incident"],
            item["recommendation"],
            reference_lap,
            turn_direction_from_benchmark,
            side_label,
            segment_length,
        )

    message = _plan_message(plan, is_correction)
    spoken = debounced_alert(
        message,
        driver_id=",".join(item["lead_driver_id"] for item in plan),
        context=(
            f"crash_guidance incidents={len(plan)} "
            f"plan={'>'.join(sequence)} correction={is_correction}"
        ),
        urgent=is_correction,
    )
    if not spoken:
        return

    announced_incidents.clear()
    announced_incidents.extend(
        {"driver_ids": item["driver_ids"], "recommendation": item["recommendation"]}
        for item in plan
    )
    for entry in crashed_cars:
        announced_state[entry["driver_id"]] = traffic_crashed


def _prune_announced_incidents(
    announced_incidents: List[dict],
    announced_state: Dict[str, str],
) -> None:
    """Drop cars the debounce state has already let go of.

    announced_state is pruned first each frame; an incident that loses all its
    cars must not match a future incident.
    """
    live_ids = set(announced_state)
    for announced in list(announced_incidents):
        remaining = announced["driver_ids"] & live_ids
        if not remaining:
            announced_incidents.remove(announced)
        elif remaining != announced["driver_ids"]:
            announced["driver_ids"] = remaining
