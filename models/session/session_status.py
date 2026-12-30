# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""The app's one canonical session lifecycle status.

``SessionStatus`` is the single stored lifecycle answer, with ``session_type``
and ``stage`` derived from it; ``SessionFlag`` is a separate orthogonal axis.
Passive types only: the driving rules live in SessionLifecycle.
"""

from __future__ import annotations

from enum import Enum
from typing import Dict, Tuple

from .session_models import SessionType


class SessionStage(str, Enum):
    """How far through a session of any discipline we are.

    A factor of :class:`SessionStatus`, never stored on its own.
    """

    PRE = "Pre"
    RUNNING = "Running"
    CHECKERED = "Checkered"


class SessionStatus(str, Enum):
    """The nine live lifecycle stages, plus the absence of a session.

    NO_SESSION is both the initial and terminal state, covering every "nothing
    to coach" case; PRE_* stages represent sessions loaded but not yet under way.
    """

    NO_SESSION = "NoSession"

    PRE_PRACTICE = "PrePractice"
    PRACTICE = "Practice"
    PRACTICE_CHECKERED = "PracticeCheckered"

    PRE_QUALIFYING = "PreQualifying"
    QUALIFYING = "Qualifying"
    QUALIFYING_CHECKERED = "QualifyingCheckered"

    PRE_RACE = "PreRace"
    RACE = "Race"
    RACE_CHECKERED = "RaceCheckered"

    @property
    def is_live(self) -> bool:
        """Whether a session exists at all. The guard for the two raising properties."""
        return self is not SessionStatus.NO_SESSION

    @property
    def session_type(self) -> SessionType:
        """The discipline this status belongs to.

        Raises on NO_SESSION; callers holding a bare status must check
        ``.is_live`` first. Safe on any status read off a TelemetrySession.
        """
        return self._composition[0]

    @property
    def stage(self) -> SessionStage:
        """How far through the session we are.

        Raises on NO_SESSION; carries the same ``.is_live`` guard as session_type.
        """
        return self._composition[1]

    @property
    def is_pre(self) -> bool:
        """Loaded but not under way: garage, grid, countdown."""
        return self.is_live and self.stage is SessionStage.PRE

    @property
    def is_running(self) -> bool:
        """Under way. Includes formation laps, full-course yellows and pauses."""
        return self.is_live and self.stage is SessionStage.RUNNING

    @property
    def is_checkered(self) -> bool:
        """Over for the field, player still circulating to the line or box.

        Deliberately live: telemetry, overlay, lap recording and stint close-out
        stay alive; only forward-looking guidance goes quiet.
        """
        return self.is_live and self.stage is SessionStage.CHECKERED

    @property
    def _composition(self) -> Tuple[SessionType, SessionStage]:
        composition = _COMPOSITION.get(self)
        if composition is None:
            raise ValueError(
                f"{self.value} has no session type or stage: it is the absence of a session. "
                "Guard with SessionStatus.is_live before reading .session_type / .stage."
            )
        return composition

    @staticmethod
    def of(session_type: SessionType, stage: SessionStage) -> "SessionStatus":
        """The status for a (discipline, stage) pair. Inverse of the composition table."""
        status = _BY_COMPOSITION.get((session_type, stage))
        if status is None:
            raise ValueError(f"No SessionStatus for session_type={session_type} stage={stage}")
        return status


# The ONE table relating status to its two factors. Everything else in this
# module — .session_type, .stage, .of() — is derived from it, so a new
# discipline is added here and nowhere else.
_COMPOSITION: Dict[SessionStatus, Tuple[SessionType, SessionStage]] = {
    SessionStatus.PRE_PRACTICE: (SessionType.PRACTICE, SessionStage.PRE),
    SessionStatus.PRACTICE: (SessionType.PRACTICE, SessionStage.RUNNING),
    SessionStatus.PRACTICE_CHECKERED: (SessionType.PRACTICE, SessionStage.CHECKERED),
    SessionStatus.PRE_QUALIFYING: (SessionType.QUALIFYING, SessionStage.PRE),
    SessionStatus.QUALIFYING: (SessionType.QUALIFYING, SessionStage.RUNNING),
    SessionStatus.QUALIFYING_CHECKERED: (SessionType.QUALIFYING, SessionStage.CHECKERED),
    SessionStatus.PRE_RACE: (SessionType.RACE, SessionStage.PRE),
    SessionStatus.RACE: (SessionType.RACE, SessionStage.RUNNING),
    SessionStatus.RACE_CHECKERED: (SessionType.RACE, SessionStage.CHECKERED),
}

_BY_COMPOSITION: Dict[Tuple[SessionType, SessionStage], SessionStatus] = {
    composition: status for status, composition in _COMPOSITION.items()
}


class SessionFlag(str, Enum):
    """Flag / sim-engine state, orthogonal to the lifecycle stage.

    NONE means no flag is being shown; PAUSED is a sim freeze that never
    changes the lifecycle stage (a paused race is still SessionStatus.RACE).
    """

    NONE = "None"
    GREEN = "Green"
    YELLOW = "Yellow"
    RED = "Red"
    PAUSED = "Paused"
