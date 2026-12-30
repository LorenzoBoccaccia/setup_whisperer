# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

from dataclasses import dataclass, field
from typing import List, Union
import time

from models.telemetry import PlayerTelemetryLap, TelemetryLap

LapTelemetry = Union[TelemetryLap, PlayerTelemetryLap]


@dataclass(frozen=True)
class LapBucketKey:
    simulator: str
    track: str
    layout_length_m: float
    car: str
    wetness_bucket: int
    temperature_bucket: int
    tyre_compound: str


@dataclass
class LapBucketSnapshot:
    key: LapBucketKey
    tyre_compound: str
    top_laps: List[LapTelemetry] = field(default_factory=list)
    updated_at: float = field(default_factory=time.time)
