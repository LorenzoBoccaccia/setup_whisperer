# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""What the simulator behind a lap does and does not model, in plain language.

A `GameQuirk` is one statement carried next to the game name describing which
conclusions the data can carry; connectors report those holding right now via
`TrackingConnector.game_context()`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from models.core.aero_stall_source import AeroStallSource


@dataclass(frozen=True, slots=True)
class GameQuirk:
    """One behaviour of a simulator that changes how its telemetry reads.

    `code` is the stable identifier; `description` is the sentence for the report.
    """

    code: str
    description: str


@dataclass(frozen=True, slots=True)
class GameContext:
    """Which game a lap came from, how it got here, and what to know about it.

    `connector` is the origin class that produced the frames; `aero_stall` is how
    this game's telemetry can tell how much normal downforce an axle had, or None.
    """

    game_name: str
    connector: str
    quirks: Tuple[GameQuirk, ...] = ()
    aero_stall: Optional[AeroStallSource] = None

    def codes(self) -> Tuple[str, ...]:
        return tuple(q.code for q in self.quirks)


# --- Shared quirk vocabulary -------------------------------------------------
# Connectors hitting the same limitation report the same code, so a consumer
# can branch on it without matching prose; sim-specific quirks live next to
# the connector that knows them.

TYRE_SURFACE_TEMPS_UNAVAILABLE = GameQuirk(
    code="tyre-surface-temps-unavailable",
    description=(
        "Reports no across-tread tyre temperatures: the inner, middle and outer "
        "figures here are all copies of the core reading, so the spread across "
        "the tread is zero by construction and says nothing about camber or "
        "pressure."
    ),
)

TYRE_CORE_TEMP_UNAVAILABLE = GameQuirk(
    code="tyre-core-temp-unavailable",
    description=(
        "Reports no tyre core or carcass temperature: the core figure here is "
        "the middle surface band standing in for it, so it swings faster and "
        "peaks higher than a real carcass reading would over a lap."
    ),
)

TYRE_TEMPS_NOT_MEASURED = GameQuirk(
    code="tyre-temps-not-measured",
    description=(
        "Is not running a tyre thermal model, so every tyre temperature here is "
        "a fixed placeholder rather than a measurement. Ignore tyre "
        "temperatures entirely for this lap."
    ),
)

DRIVER_AID_FLAGS_UNAVAILABLE = GameQuirk(
    code="driver-aid-flags-unavailable",
    description=(
        "Was not reporting live ABS/TC intervention while this lap ran, so a "
        "lap with no recorded intervention is not evidence that the aids stayed "
        "quiet."
    ),
)


def format_quirk_lines(context: Optional[GameContext]) -> List[str]:
    """The report block stating a lap's origin and caveats; empty when there is no context."""
    if context is None:
        return []

    lines = [f"Telemetry Source: {context.game_name} via {context.connector}"]
    if not context.quirks:
        # Say so explicitly: a missing block is ambiguous between "no caveats"
        # and "nobody asked".
        lines.append("Game Quirks: none reported for this simulator.")
        return lines

    lines.append(
        "Game Quirks (how this simulator's telemetry differs from a full model - "
        "weigh advice accordingly):"
    )
    for quirk in context.quirks:
        lines.append(f"  - {quirk.code}: {quirk.description}")
    return lines


class CapabilityLatch:
    """Remembers whether a sim was ever seen reporting something.

    Sims answer only once telemetry flows and one real frame settles it for
    good: a *yes* latches and never flips back. `resolved` is None until first
    observed, reported as neither present nor absent.
    """

    __slots__ = ("_seen_working", "_observed")

    def __init__(self) -> None:
        self._seen_working = False
        self._observed = False

    def observe(self, working: bool) -> None:
        self._observed = True
        if working:
            self._seen_working = True

    def reset(self) -> None:
        """Forget everything - for a connector restarting against a new game."""
        self._seen_working = False
        self._observed = False

    @property
    def resolved(self) -> Optional[bool]:
        if not self._observed:
            return None
        return self._seen_working

    @property
    def known_absent(self) -> bool:
        """True only once the sim has been observed and never delivered."""
        return self.resolved is False


def values_look_populated(values: Sequence[float]) -> bool:
    """Whether a batch of readings looks like data rather than an unfilled field.

    An unwritten shared-memory region reads back as exactly 0.0 on every wheel;
    non-finite values count as unpopulated.
    """
    return any(math.isfinite(value) and value != 0.0 for value in values)
