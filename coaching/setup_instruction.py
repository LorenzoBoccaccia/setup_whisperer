# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Lifecycle of the single-shot grid fuel-and-tyre setup instruction.

``is_owed`` drives the per-lap retry and ``shot_is_available`` guards the
announcement; the obligation is discharged only by ``SPOKEN``. Pure and passive.
"""

from __future__ import annotations

from enum import Enum
from typing import Dict, Tuple


class SetupInstructionState(str, Enum):
    """Where the setup instruction stands for the current session."""

    #: No live race, so no instruction is owed; initial state.
    NOT_APPLICABLE = "NotApplicable"

    #: A live race owes the instruction and it has not been given.
    OWED = "Owed"

    #: The instruction has been given; the shot is spent until re-armed.
    DELIVERED = "Delivered"

    #: The flag has fallen; the shot is gone. A new session starts at NOT_APPLICABLE.
    CLOSED = "Closed"


class SetupInstructionEvent(str, Enum):
    """What can happen to the obligation."""

    #: A live race owes its instruction; idempotent.
    ARM = "Arm"

    #: This session cannot owe an instruction (non-race or ended).
    NOT_A_RACE = "NotARace"

    #: The flag has fallen; forward-looking guidance stops.
    CHECKERED = "Checkered"

    #: The instruction was actually spoken; the only way to discharge the obligation.
    SPOKEN = "Spoken"

    #: Something invalidated a delivered instruction while the driver can still act
    #: (e.g. fuel or tyre multiplier changed in the garage).
    RE_ARM = "ReArm"


#: Absent pairs are contradictions: :meth:`SetupInstruction.apply` raises on them.
_TRANSITIONS: Dict[Tuple[SetupInstructionState, SetupInstructionEvent], SetupInstructionState] = {
    # NOT_APPLICABLE: only arming or staying put; never armed, so RE_ARM is a no-op.
    (SetupInstructionState.NOT_APPLICABLE, SetupInstructionEvent.ARM): SetupInstructionState.OWED,
    (SetupInstructionState.NOT_APPLICABLE, SetupInstructionEvent.NOT_A_RACE): SetupInstructionState.NOT_APPLICABLE,
    (SetupInstructionState.NOT_APPLICABLE, SetupInstructionEvent.CHECKERED): SetupInstructionState.NOT_APPLICABLE,
    (SetupInstructionState.NOT_APPLICABLE, SetupInstructionEvent.RE_ARM): SetupInstructionState.NOT_APPLICABLE,
    # No SPOKEN row: an instruction never owed cannot be given.

    # OWED: the obligation is live.
    (SetupInstructionState.OWED, SetupInstructionEvent.ARM): SetupInstructionState.OWED,
    (SetupInstructionState.OWED, SetupInstructionEvent.NOT_A_RACE): SetupInstructionState.NOT_APPLICABLE,
    (SetupInstructionState.OWED, SetupInstructionEvent.CHECKERED): SetupInstructionState.CLOSED,
    (SetupInstructionState.OWED, SetupInstructionEvent.SPOKEN): SetupInstructionState.DELIVERED,
    (SetupInstructionState.OWED, SetupInstructionEvent.RE_ARM): SetupInstructionState.OWED,

    # DELIVERED: spent; ARM is a no-op latch so a session update cannot un-say it.
    (SetupInstructionState.DELIVERED, SetupInstructionEvent.ARM): SetupInstructionState.DELIVERED,
    (SetupInstructionState.DELIVERED, SetupInstructionEvent.NOT_A_RACE): SetupInstructionState.NOT_APPLICABLE,
    (SetupInstructionState.DELIVERED, SetupInstructionEvent.CHECKERED): SetupInstructionState.CLOSED,
    (SetupInstructionState.DELIVERED, SetupInstructionEvent.RE_ARM): SetupInstructionState.OWED,

    # CLOSED: only a new session leaves.
    (SetupInstructionState.CLOSED, SetupInstructionEvent.ARM): SetupInstructionState.CLOSED,
    (SetupInstructionState.CLOSED, SetupInstructionEvent.NOT_A_RACE): SetupInstructionState.NOT_APPLICABLE,
    (SetupInstructionState.CLOSED, SetupInstructionEvent.CHECKERED): SetupInstructionState.CLOSED,
    (SetupInstructionState.CLOSED, SetupInstructionEvent.RE_ARM): SetupInstructionState.CLOSED,
}


class SetupInstruction:
    """Mutable holder of one :class:`SetupInstructionState`; only ``apply`` changes it."""

    __slots__ = ("_state",)

    def __init__(self) -> None:
        self._state = SetupInstructionState.NOT_APPLICABLE

    @property
    def state(self) -> SetupInstructionState:
        """The current state. Exposed for diagnostics and tests, not decisions."""
        return self._state

    @property
    def is_owed(self) -> bool:
        """Whether the driver is still owed the instruction (drives the per-lap retry)."""
        return self._state is SetupInstructionState.OWED

    @property
    def shot_is_available(self) -> bool:
        """Whether the single shot is still there to spend (guards the announcement)."""
        return self._state in (
            SetupInstructionState.NOT_APPLICABLE,
            SetupInstructionState.OWED,
        )

    def apply(self, event: SetupInstructionEvent) -> SetupInstructionState:
        """Advance the state, or raise ValueError if the event is impossible here."""
        try:
            self._state = _TRANSITIONS[(self._state, event)]
        except KeyError:
            raise ValueError(
                f"{event.value} is not possible in state {self._state.value}. "
                "Either the caller's view of the session is wrong, or this "
                "transition is legitimate and belongs in the table."
            ) from None
        return self._state

    def __repr__(self) -> str:  # pragma: no cover - diagnostics only
        return f"SetupInstruction({self._state.value})"
