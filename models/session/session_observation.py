# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""The connector <-> lifecycle interface: one reading in, one event report out.

Connectors report READINGS; SessionLifecycle draws every CONCLUSION. Keeping
this boundary narrow keeps lifecycle logic out of the connectors.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional
from uuid import UUID

from .session_models import SessionType
from .session_status import SessionFlag, SessionStatus


class SessionRunState(str, Enum):
    """What the sim says about whether this session is under way."""

    NOT_STARTED = "NotStarted"
    RUNNING = "Running"
    FINISHED = "Finished"


@dataclass(frozen=True)
class SessionObservation:
    """What a connector REPORTS about one frame.

    Every field is a reading, never computed from prior stage, lifecycle output
    or connector state written by a different callback.
    """

    # None => the sim has no session loaded (menus, replay, results screen).
    session_key: Optional[str]
    # None iff session_key is None.
    session_type: Optional[SessionType]
    # None => this frame carries no lifecycle information; hold the current
    # stage. Only LMU PausedOrHeartbeat, ACC PAUSED and AC AC_PAUSE produce it.
    run_state: Optional[SessionRunState]
    flag: SessionFlag
    session_clock_s: float
    # Highest completed lap anywhere in the field. Corroborates a clock rewind:
    # a real restart resets it, a benign garage-screen rebase does not.
    field_max_lap: int
    # Whether the player is in the cockpit for THIS session.
    player_present: bool
    # None => not resolvable yet. Absence, not an error.
    player_lap_number: Optional[int]
    # A literal pit reading, not the overlay switch (TelemetrySession.show_overlay).
    # A sim with no pit lane reports False here.
    player_in_pit: bool
    player_is_leader: bool
    # The server the session runs on, separate from session_key because a sim
    # can relabel it under a session that carries on (LMU blanks it before the
    # player leaves). None for a sim with no notion of a host.
    host_key: Optional[str] = None
    # LMU mFinishStatus. Carried and logged only: the vendor header and struct
    # comment disagree about the encoding, and a wrong read would end the
    # session early. Confirm against a captured race finish before wiring it in.
    player_finished: Optional[bool] = None


@dataclass(frozen=True)
class SessionSnapshot:
    """The return of ``observe()``: an event report, not a state object.

    ``ended_session_id`` and ``clock_rebase_s`` are meaningful on exactly one tick.
    """

    status: SessionStatus
    session_id: Optional[UUID]
    is_new_session: bool
    # Set on the single tick a session completes or is abandoned. The ONLY
    # producer of SessionEndEvent, so that event has exactly one source.
    ended_session_id: Optional[UUID] = None
    # Non-zero when a benign sim-side clock rewind was bridged rather than
    # treated as a restart; the connector applies the offset.
    clock_rebase_s: float = 0.0
