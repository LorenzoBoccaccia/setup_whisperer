# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Coaching view of session phase, distinct from the sim's own session status.

    NO_SESSION --SESSION_SEEN--> PRE --DRIVER_STARTED--> UNDER_WAY

Every session enters at PRE (even when the sim reports no pre stage); PRE ends
when the driver completes a lap. Pure and passive: no I/O, session objects or clock.
"""

from __future__ import annotations

from enum import Enum
from typing import Dict, Tuple


class PlannerPhase(str, Enum):
    """The planner's own view of the session."""

    #: No session is being coached.
    NO_SESSION = "NoSession"

    #: Garage: the driver has not begun and setup advice can still be acted on.
    PRE = "Pre"

    #: The driver has begun; setup advice is spent.
    UNDER_WAY = "UnderWay"

    #: The flag has fallen. Nothing forward-looking applies.
    CLOSED = "Closed"


class PlannerPhaseEvent(str, Enum):
    """What moves the phase."""

    #: A session is now being coached, whatever stage the sim claims.
    SESSION_SEEN = "SessionSeen"

    #: The driver completed a lap under our observation (not the sim's lap counter).
    DRIVER_STARTED = "DriverStarted"

    #: The flag fell.
    CHECKERED = "Checkered"

    #: The session is over and its state is being torn down.
    SESSION_ENDED = "SessionEnded"


#: Absent pairs are contradictions: :meth:`PlannerPhaseState.apply` raises on them.
_TRANSITIONS: Dict[Tuple[PlannerPhase, PlannerPhaseEvent], PlannerPhase] = {
    # Entering a session always lands in PRE (no NO_SESSION -> UNDER_WAY edge).
    (PlannerPhase.NO_SESSION, PlannerPhaseEvent.SESSION_SEEN): PlannerPhase.PRE,
    (PlannerPhase.NO_SESSION, PlannerPhaseEvent.SESSION_ENDED): PlannerPhase.NO_SESSION,
    (PlannerPhase.NO_SESSION, PlannerPhaseEvent.CHECKERED): PlannerPhase.NO_SESSION,

    # PRE: the garage.
    (PlannerPhase.PRE, PlannerPhaseEvent.SESSION_SEEN): PlannerPhase.PRE,
    (PlannerPhase.PRE, PlannerPhaseEvent.DRIVER_STARTED): PlannerPhase.UNDER_WAY,
    (PlannerPhase.PRE, PlannerPhaseEvent.CHECKERED): PlannerPhase.CLOSED,
    (PlannerPhase.PRE, PlannerPhaseEvent.SESSION_ENDED): PlannerPhase.NO_SESSION,

    # UNDER_WAY: driving. A further lap is not a new start.
    (PlannerPhase.UNDER_WAY, PlannerPhaseEvent.SESSION_SEEN): PlannerPhase.PRE,
    (PlannerPhase.UNDER_WAY, PlannerPhaseEvent.DRIVER_STARTED): PlannerPhase.UNDER_WAY,
    (PlannerPhase.UNDER_WAY, PlannerPhaseEvent.CHECKERED): PlannerPhase.CLOSED,
    (PlannerPhase.UNDER_WAY, PlannerPhaseEvent.SESSION_ENDED): PlannerPhase.NO_SESSION,

    # CLOSED: only a new session leaves; a post-flag lap does not reopen anything.
    (PlannerPhase.CLOSED, PlannerPhaseEvent.SESSION_SEEN): PlannerPhase.PRE,
    (PlannerPhase.CLOSED, PlannerPhaseEvent.DRIVER_STARTED): PlannerPhase.CLOSED,
    (PlannerPhase.CLOSED, PlannerPhaseEvent.CHECKERED): PlannerPhase.CLOSED,
    (PlannerPhase.CLOSED, PlannerPhaseEvent.SESSION_ENDED): PlannerPhase.NO_SESSION,
}


class PlannerPhaseState:
    """Mutable holder of one :class:`PlannerPhase`."""

    __slots__ = ("_phase",)

    def __init__(self) -> None:
        self._phase = PlannerPhase.NO_SESSION

    @property
    def phase(self) -> PlannerPhase:
        return self._phase

    @property
    def in_garage(self) -> bool:
        """Whether setup advice can still be acted on (the briefing and grid call)."""
        return self._phase is PlannerPhase.PRE

    @property
    def driver_has_started(self) -> bool:
        """Whether the driver has run any of this session."""
        return self._phase is PlannerPhase.UNDER_WAY

    def apply(self, event: PlannerPhaseEvent) -> PlannerPhase:
        """Advance the phase, or raise if the event is impossible here."""
        try:
            self._phase = _TRANSITIONS[(self._phase, event)]
        except KeyError:
            raise ValueError(
                f"{event.value} is not possible in phase {self._phase.value}. "
                "Either the caller's view of the session is wrong, or this "
                "transition is legitimate and belongs in the table."
            ) from None
        return self._phase

    def __repr__(self) -> str:  # pragma: no cover - diagnostics only
        return f"PlannerPhaseState({self._phase.value})"
