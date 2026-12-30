# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Reports where lap time went in the corner sequence just finished, split by driving phase.

A sequence is one sector benchmark, possibly several linked corners (an esse, a
chicane), plus a straight projection priced from the car's acceleration curve.
"""

import logging
import math
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

from models.track.constants import SEGMENT_LENGTH
from models.track.phase_runs import consecutive_runs
from models.track.segment_sample import (
    PHASE_ACCELERATION,
    PHASE_BRAKING,
    PHASE_END,
    PHASE_ENTRY,
    PHASE_EXIT,
    PHASE_MAX_ROT,
    PHASE_TRANSITION,
    SegmentSample,
)
from models.track.segmented_lap import InputCurveModel, evaluate_max_accel_curve

logger = logging.getLogger(__name__)

MARK_BRAKING = "braking"
MARK_ENTRY = "entry"
MARK_EXIT = "exit"
MARK_ACCELERATION = "acceleration"

# The driver-facing vocabulary is four marks; everything else is a join.
_PHASE_MARKS = {
    PHASE_BRAKING: MARK_BRAKING,
    PHASE_ENTRY: MARK_ENTRY,
    PHASE_EXIT: MARK_EXIT,
    PHASE_ACCELERATION: MARK_ACCELERATION,
}

# Join phases mark where phases meet; their time is charged to the run they lead
# into so the runs tile the sequence and sum to the lap timer's delta.
_JOIN_PHASES = (PHASE_MAX_ROT, PHASE_END, PHASE_TRANSITION)

_CORNER_PHASES = (PHASE_BRAKING, PHASE_ENTRY, PHASE_EXIT, PHASE_MAX_ROT)

# Where a corner sequence begins: the driver's first input for it.
_CORNER_START_PHASES = (PHASE_BRAKING, PHASE_ENTRY)

# Under this there is no straight worth pricing: the exit speed advantage is
# spent before the curve can turn it into time, and the projection is noise.
MIN_STRAIGHT_M = 100.0

# Corners closer together than this on the reference are reported as one sequence.
JOIN_STRAIGHT_S = 1.0

_KPH_TO_MS = 1.0 / 3.6
_MS_TO_KPH = 3.6


@dataclass(frozen=True)
class PhaseRun:
    """One stretch of the sequence spent doing a single thing."""

    mark: str
    delta_s: float
    start_segment: int
    end_segment: int


@dataclass(frozen=True)
class StraightProjection:
    """Time the exit speed is worth on the straight that follows.

    ``last_segment`` is below ``first_segment`` when the straight runs over the start line.
    """

    delta_s: float
    length_m: float
    player_exit_kph: float
    reference_exit_kph: float
    first_segment: int
    last_segment: int


@dataclass(frozen=True)
class SequenceSpan:
    """The stretch a report covers, with ``group_ids`` marking each segment's corner or link."""

    segments: List[SegmentSample]
    group_ids: List[int]
    group_is_corner: List[bool]
    straight_ahead: List[SegmentSample]


@dataclass(frozen=True)
class RunGroup:
    """Runs belonging to one corner, or to a link between two."""

    is_corner: bool
    runs: Tuple[PhaseRun, ...]


@dataclass(frozen=True)
class SegmentDeltaReport:
    sector_start_segment: int
    groups: Tuple[RunGroup, ...]
    straight: Optional[StraightProjection]
    start_delta_s: float

    @property
    def runs(self) -> Tuple[PhaseRun, ...]:
        return tuple(run for group in self.groups for run in group.runs)

    @property
    def corner_count(self) -> int:
        return sum(1 for group in self.groups if group.is_corner)

    @property
    def runs_delta_s(self) -> float:
        return sum(run.delta_s for run in self.runs)

    @property
    def last_segment(self) -> int:
        return self.runs[-1].end_segment

    @property
    def end_delta_s(self) -> float:
        """The running delta the span closes on: opening delta plus every run shown."""
        return self.start_delta_s + self.runs_delta_s

    @property
    def total_delta_s(self) -> float:
        """Everything this sequence is worth, the straight ahead included."""
        straight_delta = self.straight.delta_s if self.straight else 0.0
        return self.runs_delta_s + straight_delta


def _mark_for(phase: int) -> Optional[str]:
    return _PHASE_MARKS.get(phase)


def _sequence_marks(
    segments: Sequence[SegmentSample], group_ids: Sequence[int]
) -> Optional[List[str]]:
    """One mark per segment, joins charged to the run they lead into; None when no driving phase is named."""
    marks: List[Optional[str]] = [_mark_for(seg.phase) for seg in segments]
    if all(mark is None for mark in marks):
        return None

    for index in range(len(marks) - 2, -1, -1):
        # Only within the same corner: its closing boundary is that corner's time.
        if marks[index] is None and group_ids[index] == group_ids[index + 1]:
            marks[index] = marks[index + 1]
    # A join with nothing left to lead into closes the run behind it rather
    # than being dropped.
    for index in range(1, len(marks)):
        if marks[index] is None:
            marks[index] = marks[index - 1]
    return marks


def _from_lap_start(span: SequenceSpan) -> SequenceSpan:
    """The part of a sequence driven on this lap, resuming at the start line where delta is zero."""
    for position in range(1, len(span.segments)):
        if span.segments[position].index < span.segments[position - 1].index:
            return SequenceSpan(
                span.segments[position:],
                span.group_ids[position:],
                span.group_is_corner,
                span.straight_ahead,
            )
    return span


def _straight_ahead(
    sector_end: SegmentSample,
    segment_count: int,
) -> List[SegmentSample]:
    """Segments from the sequence end up to the next braking or turn-in."""
    straight: List[SegmentSample] = []
    segment = sector_end.next_segment
    visited = 0
    while segment is not None and segment.phase not in _CORNER_PHASES:
        straight.append(segment)
        segment = segment.next_segment
        visited += 1
        if visited > segment_count:
            raise ValueError("Straight scan overflow: segment ring is not closed")
    return straight


def _reference_time(segments: Sequence[SegmentSample]) -> float:
    """Seconds the reference spends over these segments."""
    elapsed = 0.0
    for segment in segments:
        speed = segment.speed
        if speed is None or not math.isfinite(speed) or speed <= 0:
            raise ValueError(
                f"Reference segment {segment.index} has no usable speed: {speed}"
            )
        elapsed += float(SEGMENT_LENGTH) / (speed * _KPH_TO_MS)
    return elapsed


def _corner_from(
    brake_start: SegmentSample, segment_count: int
) -> List[SegmentSample]:
    """A corner: its braking point through the boundary that closes it."""
    corner = [brake_start]
    segment = brake_start.next_segment
    visited = 0
    while segment is not None and segment.phase not in (PHASE_END, PHASE_TRANSITION):
        corner.append(segment)
        segment = segment.next_segment
        visited += 1
        if visited > segment_count:
            raise ValueError("Corner scan overflow: segment ring is not closed")
    if segment is None:
        raise ValueError("Corner scan missing next_segment linkage")
    corner.append(segment)
    return corner


def braking_point(
    sector_segments: Sequence[SegmentSample],
) -> Optional[SegmentSample]:
    """The driver's first input for this sector's corner; the previous corner already priced the straight in."""
    for segment in sector_segments:
        if segment.phase in _CORNER_START_PHASES:
            return segment
    return None


def sequence_span(brake_start: SegmentSample, segment_count: int) -> SequenceSpan:
    """The corner, any corners chained to it, and the straight that follows.

    Corners separated by less than ``JOIN_STRAIGHT_S`` of reference running are
    reported as one sequence, with the connecting straight as a measured run.
    """
    segments: List[SegmentSample] = []
    group_ids: List[int] = []
    group_is_corner: List[bool] = []

    def add(part: Sequence[SegmentSample], is_corner: bool) -> None:
        if not part:
            return
        group_id = len(group_is_corner)
        group_is_corner.append(is_corner)
        segments.extend(part)
        group_ids.extend([group_id] * len(part))

    add(_corner_from(brake_start, segment_count), True)
    joined = {brake_start.index}
    while True:
        straight = _straight_ahead(segments[-1], segment_count)
        if straight and _reference_time(straight) >= JOIN_STRAIGHT_S:
            return SequenceSpan(segments, group_ids, group_is_corner, straight)
        # A chicane can have no straight at all between its halves, which is
        # the strongest case for joining rather than a reason to stop.
        last = straight[-1] if straight else segments[-1]
        next_start = last.next_segment
        if (
            next_start is None
            or next_start.phase not in _CORNER_START_PHASES
            or next_start.index in joined
        ):
            return SequenceSpan(segments, group_ids, group_is_corner, straight)
        next_corner = _corner_from(next_start, segment_count)
        if any(segment.index == brake_start.index for segment in next_corner):
            # A layout with no straight long enough to break the chain would
            # otherwise swallow the whole lap; stop before wrapping into it.
            return SequenceSpan(segments, group_ids, group_is_corner, straight)
        joined.add(next_start.index)
        add(straight, False)
        add(next_corner, True)
        if len(segments) > segment_count:
            raise ValueError("Sequence span overflow: segment ring is not closed")


def _traverse_straight(
    curve_model: InputCurveModel,
    entry_kph: float,
    length_m: float,
    cap_kph: float,
    step_m: float,
) -> float:
    """Seconds to cover ``length_m`` accelerating from ``entry_kph``, integrating the max-acceleration curve.

    Speed is capped at ``cap_kph``, the speed the reference reaches on this straight.
    """
    if entry_kph <= 0:
        raise ValueError(f"Straight entry speed must be positive: {entry_kph}")
    if cap_kph <= 0:
        raise ValueError(f"Straight speed cap must be positive: {cap_kph}")
    if step_m <= 0:
        raise ValueError(f"Straight integration step must be positive: {step_m}")

    speed_kph = min(entry_kph, cap_kph)
    elapsed = 0.0
    remaining = length_m
    while remaining > 0:
        step = min(step_m, remaining)
        speed_ms = speed_kph * _KPH_TO_MS
        accel = evaluate_max_accel_curve(curve_model, speed_kph)
        if not math.isfinite(accel):
            raise ValueError(f"Non-finite acceleration at {speed_kph} kph")
        next_ms = math.sqrt(max(speed_ms * speed_ms + 2.0 * accel * step, 0.0))
        next_kph = min(next_ms * _MS_TO_KPH, cap_kph)
        mean_ms = (speed_ms + next_kph * _KPH_TO_MS) / 2.0
        if mean_ms <= 0:
            raise ValueError("Straight traversal stalled at zero speed")
        elapsed += step / mean_ms
        speed_kph = next_kph
        remaining -= step
    return elapsed


def project_straight_delta(
    curve_model: InputCurveModel,
    player_exit_kph: float,
    reference_exit_kph: float,
    length_m: float,
    cap_kph: float,
    step_m: float = float(SEGMENT_LENGTH),
) -> float:
    """Time the player's exit speed costs (+) or gains (-) down the straight."""
    player_time = _traverse_straight(
        curve_model, player_exit_kph, length_m, cap_kph, step_m
    )
    reference_time = _traverse_straight(
        curve_model, reference_exit_kph, length_m, cap_kph, step_m
    )
    return player_time - reference_time


def build_segment_delta_report(
    span: SequenceSpan,
    cumulative_delta: Callable[[int], Optional[float]],
    player_speed_kph: Callable[[int], Optional[float]],
    curve_model: InputCurveModel,
) -> Optional[SegmentDeltaReport]:
    """Per-phase deltas over a driven span, plus the straight ahead.

    ``cumulative_delta`` gives the running delta at a segment end, so each run is
    a difference across it. Returns None when the player has not driven the whole span.
    """
    if not span.segments:
        raise ValueError("Sequence span has no segments")

    cut = _from_lap_start(span)
    sequence = cut.segments
    straight_segments = cut.straight_ahead

    marks = _sequence_marks(sequence, cut.group_ids)
    if marks is None:
        return None

    if sequence[0].index == 0:
        # Nothing precedes the line, where the running delta is zero.
        span_start_delta = 0.0
    else:
        previous = sequence[0].prev_segment
        if previous is None:
            raise ValueError("Sector start segment has no prev_segment linkage")
        span_start_delta = cumulative_delta(previous.index)
        if span_start_delta is None:
            return None

    # Keying runs by (mark, group) keeps every run inside a single corner.
    baseline = span_start_delta
    runs: List[PhaseRun] = []
    run_groups: List[int] = []
    for (mark, group_id), first, last in consecutive_runs(
        list(zip(marks, cut.group_ids))
    ):
        end_delta = cumulative_delta(sequence[last].index)
        if end_delta is None:
            return None
        runs.append(
            PhaseRun(
                mark=mark,
                delta_s=end_delta - baseline,
                start_segment=sequence[first].index,
                end_segment=sequence[last].index,
            )
        )
        run_groups.append(group_id)
        baseline = end_delta

    grouped = tuple(
        RunGroup(
            is_corner=cut.group_is_corner[group_id],
            runs=tuple(runs[first : last + 1]),
        )
        for group_id, first, last in consecutive_runs(run_groups)
    )

    sector_end = sequence[-1]
    straight = None
    length_m = len(straight_segments) * float(SEGMENT_LENGTH)
    if length_m >= MIN_STRAIGHT_M:
        reference_exit = sector_end.speed
        player_exit = player_speed_kph(sector_end.index)
        if reference_exit is None or not math.isfinite(reference_exit) or reference_exit <= 0:
            raise ValueError(
                f"Reference segment {sector_end.index} has no usable exit speed: {reference_exit}"
            )
        if player_exit is not None and player_exit > 0:
            cap_kph = max(
                [reference_exit]
                + [seg.speed for seg in straight_segments if seg.speed is not None]
            )
            straight = StraightProjection(
                delta_s=project_straight_delta(
                    curve_model, player_exit, reference_exit, length_m, cap_kph
                ),
                length_m=length_m,
                player_exit_kph=player_exit,
                reference_exit_kph=reference_exit,
                first_segment=straight_segments[0].index,
                last_segment=straight_segments[-1].index,
            )

    return SegmentDeltaReport(
        sector_start_segment=sequence[0].index,
        groups=grouped,
        straight=straight,
        start_delta_s=span_start_delta,
    )
