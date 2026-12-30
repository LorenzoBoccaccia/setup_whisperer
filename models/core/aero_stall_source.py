# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""How a simulator's telemetry can tell where the floor and wing lost their downforce.

Each connector declares one for its sim and the lap carries it in its
GameContext; a sim without one gets no estimate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple, Union


@dataclass(frozen=True, slots=True)
class AeroStallFromLoads:
    """The sim publishes a vertical load per corner (WheelData.load_n); `load_name` says which.

    `whole_contact_force` says whether the four loads add up to everything the road
    pushes on the car: then braking and accelerating only move load between axles.
    A suspension force does not, so its sum changes with the shift.
    """

    load_name: str
    whole_contact_force: bool


@dataclass(frozen=True, slots=True)
class AeroStallFromCompression:
    """The sim publishes no load: a stall is assumed where either axle's suspension travel passes a fixed mark.

    `travel_mm` holds (car class label, front mm, rear mm); a class without marks gets no estimate.
    """

    travel_mm: Tuple[Tuple[str, float, float], ...]

    def marks_for(self, class_label: str) -> Optional[Tuple[float, float]]:
        """(front mm, rear mm) for the car class, or None when the class has none."""
        for label, front_mm, rear_mm in self.travel_mm:
            if label == class_label:
                return front_mm, rear_mm
        return None


AeroStallSource = Union[AeroStallFromLoads, AeroStallFromCompression]
