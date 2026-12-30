# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""When one lap reached each point of the track."""

from typing import Sequence

from models.telemetry.lap_trace import LapTrace


class LapClock:
    """Elapsed time into one lap as a function of lap distance.

    Pins the trace so the line is crossed again exactly at the recorded lap
    time, making any set of spans tiling the lap add up to that time.
    `frame_span_s` keeps what the frames measured on their own.
    """

    def __init__(self, trace: LapTrace, lap_time_s: float):
        if lap_time_s <= 0:
            raise ValueError(f"Lap clock needs a positive lap time, got {lap_time_s}")
        if trace.distances_m.size < 2:
            raise ValueError("Lap clock needs at least one frame past the line")
        self._trace = trace
        self._lap_time_s = lap_time_s
        self._frame_span_s = trace.line_time_s
        if self._frame_span_s <= 0:
            raise ValueError("Lap clock frames never advance in time")

    @classmethod
    def from_samples(
        cls,
        distances_m: Sequence[float],
        times_ms: Sequence[float],
        lap_time_s: float,
        track_length_m: float,
    ) -> "LapClock":
        """Clock for a lap from its frames' lap distances and lap times, in the order recorded."""
        return cls(LapTrace.from_samples(distances_m, times_ms, track_length_m), lap_time_s)

    @property
    def lap_time_s(self) -> float:
        return self._lap_time_s

    @property
    def frame_span_s(self) -> float:
        return self._frame_span_s

    @property
    def track_length_m(self) -> float:
        return self._trace.track_length_m

    def time_at(self, distance_m: float) -> float:
        if not 0.0 <= distance_m <= self.track_length_m:
            raise ValueError(f"Distance {distance_m} is outside the lap (0..{self.track_length_m})")
        return self._trace.time_at(distance_m) * self._lap_time_s / self._frame_span_s

    def elapsed(self, start_m: float, end_m: float) -> float:
        """Time the lap took from `start_m` to `end_m`.

        Both are lap distances unwrapped along one pass; an `end_m` beyond the
        track length lies past the line within this same lap.
        """
        length = self.track_length_m
        if start_m < 0 or not start_m <= end_m <= start_m + length:
            raise ValueError(f"Span {start_m}..{end_m} is not one pass of a {length} m lap")
        if start_m >= length:
            start_m -= length
            end_m -= length
        if end_m <= length:
            return self.time_at(end_m) - self.time_at(start_m)
        return (self._lap_time_s - self.time_at(start_m)) + self.time_at(end_m - length)
