# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""The single owner of session lifecycle rules, shared by every connector.
A changed session key resets latches inside :meth:`SessionLifecycle.observe`."""

from __future__ import annotations

import logging
from typing import Optional, Tuple
from uuid import UUID, uuid4

from models.session.session_models import SessionType
from models.session.session_observation import (
    SessionObservation,
    SessionRunState,
    SessionSnapshot,
)
from models.session.session_status import SessionStage, SessionStatus

logger = logging.getLogger(__name__)

# Minimum backwards clock rewind worth classifying as a restart.
REWIND_TOLERANCE_S = 1.0

# Clock drift tolerated when a host reading changes under one running session.
CLOCK_CARRIES_ON_S = 1.0

# (session_key, host_key): what one session is known by.
_SessionIdentity = Tuple[str, Optional[str]]


class SessionLifecycle:
    """Turns per-frame readings into a session lifecycle; one instance per
    connector, living across session changes."""

    def __init__(self) -> None:
        self._status = SessionStatus.NO_SESSION
        self._session_id: Optional[UUID] = None
        self._active_key: Optional[str] = None
        self._active_host: Optional[str] = None
        self._active_type: Optional[SessionType] = None
        # Completed session identity; suppresses republishing until it goes
        # away or comes back under way.
        self._completed_identity: Optional[_SessionIdentity] = None
        self._clock_s: Optional[float] = None
        self._field_max_lap: int = 0
        # Latched so a pause or a full-course yellow cannot walk a started
        # session back to its pre stage.
        self._seen_under_way = False

    def observe(self, obs: SessionObservation) -> SessionSnapshot:
        """Fold one frame of readings into the lifecycle and report the result.
        Raises only on contradictory input, checked by :meth:`_validate`."""
        self._validate(obs)

        if obs.session_key is None or not obs.player_present:
            return self._end_session()

        if (obs.session_key, obs.host_key) == self._completed_identity:
            if obs.run_state is SessionRunState.FINISHED:
                # Stale frame from an already-completed session; report the
                # state the lifecycle actually holds.
                return self._unchanged_snapshot()
            # The key is under way again: treat as a restart/resume.
            logger.info("SessionLifecycle: session key %r is under way again after completion", obs.session_key)
            self._completed_identity = None

        if obs.session_key != self._active_key:
            return self._begin_session(obs)
        if obs.host_key != self._active_host:
            if not self._clock_carries_on(obs):
                return self._begin_session(obs)
            # Host relabelled under a continuing clock.
            logger.info(
                "SessionLifecycle: host of %r relabelled %r -> %r under a continuing clock",
                obs.session_key, self._active_host, obs.host_key,
            )
            self._active_host = obs.host_key

        rebase_s = self._reconcile_clock(obs)
        if rebase_s is None:
            logger.info("SessionLifecycle: uncorroborated rewind on %r, treating as restart", obs.session_key)
            return self._begin_session(obs)

        self._field_max_lap = max(self._field_max_lap, obs.field_max_lap)
        # A HOLD frame keeps the stage this session already reached.
        self._status = SessionStatus.of(
            self._active_type, self._next_stage(obs, self._status.stage)
        )
        return SessionSnapshot(
            status=self._status,
            session_id=self._session_id,
            is_new_session=False,
            clock_rebase_s=rebase_s,
        )

    def _validate(self, obs: SessionObservation) -> None:
        if obs.session_key is None:
            if obs.session_type is not None:
                raise ValueError(
                    "SessionObservation carries a session_type with no session_key: "
                    "a session that does not exist has no discipline"
                )
            return
        if obs.session_type is None:
            raise ValueError(
                f"SessionObservation for session_key={obs.session_key!r} carries no session_type"
            )
        if obs.session_key != self._active_key:
            return
        if self._active_type is not None and obs.session_type is not self._active_type:
            raise ValueError(
                f"SessionObservation session_type changed under an unchanged session_key "
                f"{obs.session_key!r}: {self._active_type} -> {obs.session_type}"
            )

    def _begin_session(self, obs: SessionObservation) -> SessionSnapshot:
        """Entry, handoff, or restart: mint a new session identity."""
        ended_session_id = self._session_id
        if ended_session_id is not None and self._active_key is not None:
            # Handoff with no intervening completion; the outgoing session still
            # gets its end event.
            self._completed_identity = (self._active_key, self._active_host)

        self._active_key = obs.session_key
        self._active_host = obs.host_key
        self._active_type = obs.session_type
        self._session_id = uuid4()
        self._seen_under_way = False
        self._clock_s = obs.session_clock_s
        self._field_max_lap = obs.field_max_lap

        # A first frame may be a HOLD (paused sim); open in PRE and let the
        # first informative frame correct it.
        self._status = SessionStatus.of(
            obs.session_type, self._next_stage(obs, SessionStage.PRE)
        )
        logger.info(
            "SessionLifecycle: new session %s key=%r host=%r status=%s",
            self._session_id,
            obs.session_key,
            obs.host_key,
            self._status.value,
        )
        return SessionSnapshot(
            status=self._status,
            session_id=self._session_id,
            is_new_session=True,
            ended_session_id=ended_session_id,
        )

    def _next_stage(self, obs: SessionObservation, held: SessionStage) -> SessionStage:
        """The stage this observation puts the session in; ``held`` is the
        fallback for a HOLD frame."""
        if obs.run_state is None:
            # HOLD: pause or heartbeat frame; keep the current stage.
            return held

        if obs.run_state is SessionRunState.RUNNING:
            self._seen_under_way = True
            return SessionStage.RUNNING

        if obs.run_state is SessionRunState.NOT_STARTED:
            # Latched: once under way, NOT_STARTED cannot walk the stage back.
            return SessionStage.RUNNING if self._seen_under_way else SessionStage.PRE

        return self._checkered_stage(obs)

    def _checkered_stage(self, obs: SessionObservation) -> SessionStage:
        """The checkered stage belongs to the session, not to the player's run,
        and lasts until the sim moves on."""
        return SessionStage.CHECKERED

    def _clock_carries_on(self, obs: SessionObservation) -> bool:
        return abs(obs.session_clock_s - self._clock_s) <= CLOCK_CARRIES_ON_S

    def _reconcile_clock(self, obs: SessionObservation) -> Optional[float]:
        """Bridge a benign clock rewind; report a restart as None. A rewind is
        benign while the session is not under way or the field still holds its
        completed laps."""
        previous = self._clock_s
        self._clock_s = obs.session_clock_s
        if previous is None:
            return 0.0
        delta = obs.session_clock_s - previous
        if delta >= -REWIND_TOLERANCE_S:
            return 0.0
        if self._seen_under_way and not 0 < self._field_max_lap <= obs.field_max_lap:
            return None
        # Benign rebase: stage unchanged, connector applies the offset.
        return -delta

    def _end_session(self) -> SessionSnapshot:
        """Abandon: the session went away; mints ``ended_session_id``."""
        ended_session_id = self._session_id
        if self._active_key is not None:
            # Record the abandoned key as completed so republishing cannot mint
            # a second identity; guard against empty repeat abandon frames.
            self._completed_identity = (self._active_key, self._active_host)
        self._active_key = None
        self._active_host = None
        self._active_type = None
        self._session_id = None
        self._seen_under_way = False
        self._clock_s = None
        self._field_max_lap = 0
        self._status = SessionStatus.NO_SESSION
        return SessionSnapshot(
            status=SessionStatus.NO_SESSION,
            session_id=None,
            is_new_session=False,
            ended_session_id=ended_session_id,
        )

    def _unchanged_snapshot(self) -> SessionSnapshot:
        """Report the current state without mutating anything."""
        return SessionSnapshot(
            status=self._status,
            session_id=self._session_id,
            is_new_session=False,
        )
