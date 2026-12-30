# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""A lap's frames read as one pass from the start/finish line to the line."""

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

# How far short of the line a lap's first frame may still read. A sim stamps
# the new lap number a frame or two before its distance counter wraps, so the
# opening frames can report the end of the previous lap's distance.
LINE_MARGIN_M = 100.0
# The longest stretch of a whole lap without a frame, at the line or inside
# the lap. Position rounding, a lap change stamped a frame early or late, and a
# frame or two dropped leave a few 10 m segments unrecorded.
MAX_UNRECORDED_M = 40.0
# How long after the crossing the first frame of a whole lap may arrive. AI cars
# read from LMU's slower scoring buffer arrive up to a few tenths late.
OPENING_TOLERANCE_S = 1.0
# A lap timer going back by more than this restarted at the line.
TIMER_RESTART_S = 1.0
# The least a kept sample advances past the last one. A 50 Hz frame at racing
# speed covers metres; a distance creeping by millimetres has stalled.
MIN_ADVANCE_M = 0.05
# The stretch before the last frame whose pace carries a lap to the line when
# its frames stop short of it.
CLOSING_PACE_BASELINE_M = 50.0


def _unwrapped(distances_m: np.ndarray, track_length_m: float) -> np.ndarray:
    """Lap distances made continuous across the line.

    The first reads as before the line when it is within LINE_MARGIN_M of the
    lap length, and every step of more than half a lap is a wrap.
    """
    if distances_m.size == 0:
        return distances_m
    steps = np.diff(distances_m)
    wraps = np.where(steps < -track_length_m / 2.0, 1.0, np.where(steps > track_length_m / 2.0, -1.0, 0.0))
    start = -track_length_m if distances_m[0] > track_length_m - LINE_MARGIN_M else 0.0
    return distances_m + start + np.concatenate([[0.0], np.cumsum(wraps)]) * track_length_m


def _kept_samples(distances_m: np.ndarray, times_s: np.ndarray) -> np.ndarray:
    """Which samples advance at least MIN_ADVANCE_M past the last kept one, with a time no earlier.

    The first sample is the line and is kept; a sample advancing past its kept
    predecessor is kept too.
    """
    advances = (distances_m[1:] >= distances_m[:-1] + MIN_ADVANCE_M) & (times_s[1:] >= times_s[:-1])
    kept = np.ones(distances_m.size, dtype=bool)
    stalls = np.flatnonzero(~advances) + 1
    if not stalls.size:
        return kept
    distances, times = distances_m.tolist(), times_s.tolist()
    resumed = 0
    for stall in stalls.tolist():
        if stall > resumed:
            resumed = _next_kept(distances, times, stall - 1)
            kept[stall:resumed] = False
    return kept


def _next_kept(distances: list, times: list, last_kept: int) -> int:
    """The first sample after `last_kept` that advances past it, or the sample count when none does."""
    reached_m = distances[last_kept] + MIN_ADVANCE_M
    reached_s = times[last_kept]
    following = last_kept + 1
    while following < len(distances) and not (distances[following] >= reached_m and times[following] >= reached_s):
        following += 1
    return following


@dataclass(frozen=True)
class LapTrace:
    """Where and when one lap's frames place the car, from the line onwards.

    `distances_m`/`times_s` start at the line and keep only samples advancing
    past the last kept one; frames before the lap timer's last restart are
    counted in `recorded_before_restart_m`.
    """

    distances_m: np.ndarray
    times_s: np.ndarray
    track_length_m: float
    opening_time_s: float
    recorded_before_restart_m: float

    @classmethod
    def from_samples(
        cls,
        distances_m: Sequence[float],
        times_ms: Sequence[float],
        track_length_m: float,
    ) -> "LapTrace":
        """Trace for a lap from its frames' lap distances and lap times, in the order recorded."""
        if track_length_m <= 0:
            raise ValueError(f"A lap trace needs a positive track length, got {track_length_m}")
        distances = np.asarray(distances_m, dtype=float)
        times = np.asarray(times_ms, dtype=float) / 1000.0
        if distances.size == 0:
            raise ValueError("A lap trace needs frames")
        restarts = np.nonzero(np.diff(times) < -TIMER_RESTART_S)[0]
        first = int(restarts[-1]) + 1 if restarts.size else 0
        before = _unwrapped(distances[:first], track_length_m)
        from_line_m = np.concatenate([[0.0], _unwrapped(distances[first:], track_length_m)])
        from_line_s = np.concatenate([[0.0], times[first:]])
        kept = _kept_samples(from_line_m, from_line_s)
        return cls(
            distances_m=from_line_m[kept],
            times_s=from_line_s[kept],
            track_length_m=track_length_m,
            opening_time_s=float(times[first]),
            recorded_before_restart_m=float(np.ptp(before)) if before.size else 0.0,
        )

    def line_to_line_shortfall(self) -> Optional[str]:
        """Why these frames are not one lap recorded from the line to the line, or None when they are."""
        if self.recorded_before_restart_m > MAX_UNRECORDED_M:
            return f"lap timer restarted after {self.recorded_before_restart_m:.0f} m of recording"
        if self.opening_time_s > OPENING_TOLERANCE_S:
            return f"recording opened {self.opening_time_s:.1f} s into the lap"
        if self.distances_m.size < 2:
            return "no frame past the line"
        if self.distances_m[1] > MAX_UNRECORDED_M:
            return f"recording opened {self.distances_m[1]:.0f} m into the lap"
        short_m = self.track_length_m - self.distances_m[-1]
        if short_m > MAX_UNRECORDED_M:
            return f"recording closed {short_m:.0f} m short of the line"
        return None

    @property
    def largest_gap_m(self) -> float:
        """The longest stretch between two frames inside the lap."""
        return float(np.diff(self.distances_m[1:]).max()) if self.distances_m.size > 2 else 0.0

    def time_at(self, distance_m: float) -> float:
        """Frame time at a distance along the pass; past the last frame, at the closing pace."""
        last_distance = self.distances_m[-1]
        if distance_m <= last_distance:
            return float(np.interp(distance_m, self.distances_m, self.times_s))
        base = max(int(np.searchsorted(self.distances_m, last_distance - CLOSING_PACE_BASELINE_M, side="right")) - 1, 0)
        pace = (self.times_s[-1] - self.times_s[base]) / (last_distance - self.distances_m[base])
        return float(self.times_s[-1] + (distance_m - last_distance) * pace)

    @property
    def line_time_s(self) -> float:
        """When the frames bring the car back to the line: the lap's time by its own frames."""
        return self.time_at(self.track_length_m)
