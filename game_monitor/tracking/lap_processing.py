# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Types passed between the capture loop and the off-thread lap worker."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from models.session import TelemetrySession
    from models.telemetry import DriverTelemetry, PlayerTelemetry, PlayerTelemetryLap, TelemetryLap
    from models.track.segmented_lap import SegmentedLap
    from models.tracking import LapBucketKey


@dataclass(slots=True)
class LapForProcessing:
    """A completed lap handed from the capture thread to the worker."""

    lap: "TelemetryLap | PlayerTelemetryLap"
    session: "TelemetrySession"
    driver: "DriverTelemetry | PlayerTelemetry"
    # The player's car at submit time; a non-player lap in this car still
    # updates the player's reference.
    player_car: Optional[str]


@dataclass(slots=True)
class ProcessedLap:
    """A persisted lap with pre-built, immutable segmentation artifacts,
    installed by a single atomic reference assignment."""

    lap: "TelemetryLap | PlayerTelemetryLap"
    driver: "DriverTelemetry | PlayerTelemetry"
    session: "TelemetrySession"
    compound: str
    last_lap_segmented: Optional["SegmentedLap"] = None
    last_lap_ready: bool = False
    reference_segmented: Optional["SegmentedLap"] = None
    is_fastest_player_lap: bool = False

    @property
    def driver_id(self) -> str:
        return self.lap.driver_id

    @property
    def is_player(self) -> bool:
        return self.lap.is_player


@dataclass(slots=True, frozen=True)
class BucketReferenceLoad:
    """A request to build the benchmark reference for ``key`` from its stored laps."""

    key: "LapBucketKey"


@dataclass(slots=True, frozen=True)
class BucketReference:
    """The reference a ``BucketReferenceLoad`` built; None when the bucket holds no usable lap."""

    key: "LapBucketKey"
    reference: Optional["SegmentedLap"]
