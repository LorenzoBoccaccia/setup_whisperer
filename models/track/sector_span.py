# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""One sector of a lap's tiling into sectors."""

from dataclasses import dataclass
from typing import List, Tuple

from .constants import SEGMENT_LENGTH
from .sector_benchmark import SectorBenchmark
from .segment_sample import SegmentSample


@dataclass(frozen=True)
class SectorSpan:
    """A benchmark and every segment up to where the next benchmark starts.

    Distances are unwrapped along one pass from `start_m`; `boundaries_m` holds
    where each segment starts, then `end_m`.
    """

    benchmark: SectorBenchmark
    segments: Tuple[SegmentSample, ...]
    boundaries_m: Tuple[float, ...]

    @classmethod
    def between(
        cls,
        benchmark: SectorBenchmark,
        lap_segments: List[SegmentSample],
        next_start_index: int,
        track_length_m: float,
    ) -> "SectorSpan":
        start_index = benchmark.sector_start.index
        count = (next_start_index - start_index) % len(lap_segments) or len(lap_segments)
        segments = tuple(lap_segments[(start_index + k) % len(lap_segments)] for k in range(count))
        start_m = start_index * SEGMENT_LENGTH
        if start_m >= track_length_m:
            raise ValueError(f"Sector starts at {start_m} m, beyond the {track_length_m} m lap")
        boundaries = [
            min(seg.index * SEGMENT_LENGTH, track_length_m) + (track_length_m if seg.index < start_index else 0.0)
            for seg in segments
        ]
        end_m = next_start_index * SEGMENT_LENGTH
        if end_m <= start_m:
            end_m += track_length_m
        boundaries.append(end_m)
        return cls(benchmark=benchmark, segments=segments, boundaries_m=tuple(boundaries))

    @property
    def start_m(self) -> float:
        return self.boundaries_m[0]

    @property
    def end_m(self) -> float:
        return self.boundaries_m[-1]

    def unwrap(self, distance_m: float, track_length_m: float) -> float:
        """A lap distance inside this span, on the span's own unwrapped scale."""
        return distance_m + track_length_m if distance_m < self.start_m else distance_m
