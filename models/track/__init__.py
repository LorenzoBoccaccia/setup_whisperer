# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Track models and utilities."""

from .constants import SEGMENT_LENGTH

from .segment_sample import (
    PHASE_ACCELERATION,
    PHASE_BRAKING,
    PHASE_ENTRY,
    PHASE_EXIT,
    PHASE_MAX_ROT,
    PHASE_TRANSITION,
    PHASE_END,
    PHASE_UNKNOWN,
)

from .point import Point
from .segment_sample import SegmentSample
from .sector_benchmark import SectorBenchmark
from .sector_span import SectorSpan
from .lap_clock import LapClock
from .segmented_lap import SegmentedLap
from .segmented_track import SegmentedTrack

from .segmented_lap import slice_with_wrap

__all__ = [
    "SEGMENT_LENGTH",
    "PHASE_ACCELERATION",
    "PHASE_BRAKING",
    "PHASE_ENTRY",
    "PHASE_EXIT",
    "PHASE_MAX_ROT",
    "PHASE_TRANSITION",
    "PHASE_END",
    "PHASE_UNKNOWN",
    "Point",
    "SegmentSample",
    "SectorBenchmark",
    "SectorSpan",
    "LapClock",
    "SegmentedLap",
    "SegmentedTrack",
    "slice_with_wrap",
]
