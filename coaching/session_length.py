# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Resolve session length from polymorphic TelemetrySession fields, None-safe.

``session_total`` and ``session_progress`` are seconds for TIME sessions and laps
for LAP sessions. Unknown lengths come back as None fields; callers wait for them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from models.session import RaceType


@dataclass(frozen=True)
class SessionLength:
    """Race distance in the single unit ``race_type`` uses; unknown fields are None.

    A lap session carries both total and remaining laps; a timed session carries
    remaining seconds (already net of progress).
    """

    race_type: RaceType
    total_laps: Optional[int]
    remaining_laps: Optional[int]
    remaining_seconds: Optional[float]

    @property
    def is_known(self) -> bool:
        """Whether any length has arrived; callers stay silent when False."""
        return self.total_laps is not None or self.remaining_seconds is not None


def effective_session_total(
    *, session_total: Optional[float], overloaded_total: Optional[float]
) -> Optional[float]:
    """Declared session total, user override first, in raw units (not remaining)."""
    return overloaded_total if overloaded_total is not None else session_total


def resolve_session_length(
    *,
    race_type: Optional[RaceType],
    session_total: Optional[float],
    overloaded_total: Optional[float],
    session_progress: Optional[float],
) -> SessionLength:
    """Resolve length from raw session fields, None-safe; override beats session_total.

    ``session_progress`` is a 1-based current lap on LAP sessions (the lap under way
    is added back) and seconds on TIME sessions; remainders clamp at 0. Raises
    ValueError when ``race_type`` is None.
    """
    total = effective_session_total(
        session_total=session_total, overloaded_total=overloaded_total
    )
    if race_type == RaceType.LAP:
        total_laps = int(total) if total is not None else None
        remaining_laps = (
            max(0, total_laps - max(0, int(session_progress) - 1))
            if total_laps is not None and session_progress is not None
            else None
        )
        return SessionLength(RaceType.LAP, total_laps, remaining_laps, None)
    if race_type == RaceType.TIME:
        remaining = (
            max(0.0, total - session_progress)
            if total is not None and session_progress is not None
            else None
        )
        return SessionLength(RaceType.TIME, None, None, remaining)
    raise ValueError("Race type not set, cannot determine race length")
