# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import json
import logging
import threading
from dataclasses import replace
from typing import TYPE_CHECKING, Optional
from uuid import UUID

from models.session import RaceType, SessionStatus, TelemetrySession
from models.telemetry import PlayerTelemetry, WheelCompoundData
from game_monitor.events.buckets import bucket_temperature, bucket_wetness
from models.events import WeatherInfo

if TYPE_CHECKING:
    from game_monitor.connectors.tracking_connector import TrackingConnector

logger = logging.getLogger(__name__)


class SessionStateManager:
    """Manages session and weather state, validating sessions and emitting changes."""


    def __init__(self, tracking_connector: Optional["TrackingConnector"] = None):
        self._tracking_connector = tracking_connector
        self._current_session: Optional[TelemetrySession] = None
        # Copy of the session as it was when stored. Change detection compares
        # against this, never against _current_session, which several owners
        # mutate in place between emits.
        self._stored_snapshot: Optional[TelemetrySession] = None
        self._current_weather: Optional["WeatherInfo"] = None
        self._state_lock = threading.RLock()
    
    def get_current_session(self) -> Optional[TelemetrySession]:
        with self._state_lock:
            return self._current_session

    def get_current_weather(self) -> Optional[WeatherInfo]:
        with self._state_lock:
            return self._current_weather

    def reset(self) -> None:
        with self._state_lock:
            self._current_session = None
            self._stored_snapshot = None
            self._current_weather = None

    def emit_session_end(
        self,
        ended_session_id: "UUID",
        tracking_connector: Optional["TrackingConnector"] = None,
    ) -> None:
        """Emit SessionEndEvent for a session the lifecycle reported as finished,
        driven exclusively by ``SessionSnapshot.ended_session_id``.
        """
        connector = tracking_connector or self._tracking_connector
        with self._state_lock:
            current = self._current_session
            if current is None or current.session_id != ended_session_id:
                return
            previous = replace(current)
        logger.info("Session ended: %s (%s)", ended_session_id, current.status.value)
        self._emit_session_end(
            current_session=current, previous_session=previous, connector=connector
        )
    
    def emit_session(
        self,
        session: TelemetrySession,
        player: Optional[PlayerTelemetry] = None,
        tracking_connector: Optional["TrackingConnector"] = None,
    ) -> None:
        """Emit a session change event if the session changed or was replaced."""
        
        connector = tracking_connector or self._tracking_connector
        
        logger.debug(
            "SessionStateManager.emit_session called: session_id=%s status=%s player=%s",
            session.session_id,
            session.status.value,
            bool(player),
        )
        if player:
            if not isinstance(player, PlayerTelemetry):
                raise TypeError(f"Session player telemetry must be PlayerTelemetry, got {type(player).__name__}")
            if not player.is_player:
                raise ValueError("Session player telemetry is not marked as player")
            if not player.car_name:
                raise ValueError("Session player telemetry missing car_name")
            if not player.driver_name:
                raise ValueError("Session player telemetry missing driver_name")
            if not player.class_label:
                raise ValueError("Session player telemetry missing class_label")
        
        player_car_name = session.player_car_name
        player_name = session.player_name
        player_car_class = session.player_car_class

        if player:
            player_car_name = player.car_name
            player_name = player.driver_name
            player_car_class = player.class_label
            session.player_car_name = player_car_name
            session.player_name = player_name
            session.player_car_class = player_car_class
            session.player_compound = self._extract_tyre_compound_from_wheel_compounds(player.wheel_compounds)

        # Pre-session frames can precede the player's car in scoring; skip them.
        missing = [
            name
            for name in ("player_car_name", "player_car_class", "player_name")
            if not getattr(session, name)
        ]
        if missing:
            logger.debug(
                "Skipping session emit: player identity not resolved yet (missing %s)",
                ", ".join(missing),
            )
            return

        self._validate_telemetry_session(session, player)

        # Compare against the store-time snapshot; the live session is mutated
        # in place by multiple owners.
        stored = self._stored_snapshot
        is_id_change = stored is None or session.session_id != stored.session_id

        # Update the cheap per-tick fields in place even without a re-emit, so
        # anyone holding a reference (e.g. TrackVisualizer) sees fresh values.
        if not is_id_change and self._current_session is not None:
            self._patch_in_place(session, player_name)

        changed_fields = [] if is_id_change else self._changed_watched_fields(stored, session)

        if not is_id_change and not changed_fields:
            return

        import traceback
        caller = traceback.extract_stack()[-2]
        if is_id_change:
            old_id = stored.session_id if stored else "None"
            reason = f"id_change ({old_id} -> {session.session_id})"
        else:
            reason = ", ".join(changed_fields)

        logger.info(f"Session emit triggered: {reason}. Caller: {caller.filename}:{caller.lineno}")

        # Pass the store-time snapshot so "previous" lacks the new values.
        self._handle_session_change(session, stored, reason, connector)

    # Fields whose change triggers a full re-emit rather than an in-place patch.
    # They must hold still while nothing happens; per-frame fields
    # (time_remaining_seconds, player_compound, flag) are patched in place.
    _WATCHED_FIELDS = (
        "status",
        "player_car_class",
        "race_type",
        "total_laps",
        "session_total",
    )

    @classmethod
    def _changed_watched_fields(
        cls, stored: Optional[TelemetrySession], session: TelemetrySession
    ) -> list[str]:
        if stored is None:
            return []
        changed = []
        for name in cls._WATCHED_FIELDS:
            old = getattr(stored, name)
            new = getattr(session, name)
            if old != new:
                changed.append(f"{name} ({old} -> {new})")
        return changed

    def _patch_in_place(self, session: TelemetrySession, player_name: str) -> None:
        current = self._current_session
        current.session_progress = session.session_progress
        current.session_total = session.session_total
        current.player_name = player_name
        current.flag = session.flag
        current.leader_lap = session.leader_lap
        current.driver_roster = session.driver_roster
        current.session_time_seconds = session.session_time_seconds
        current.time_remaining_seconds = session.time_remaining_seconds
        current.race_type = session.race_type
        current.total_laps = session.total_laps
        current.show_overlay = session.show_overlay
        current.cars_collide = session.cars_collide

    def emit_weather(
        self,
        track_wetness: int,
        air_temp: float,
        track_temp: float,
        tracking_connector: Optional["TrackingConnector"] = None,
    ) -> None:
        from models.events import SessionStateChange, WeatherChangedEvent
        
        connector = tracking_connector or self._tracking_connector
        
        w_bucket = bucket_wetness(track_wetness)
        t_bucket = bucket_temperature(track_temp)
        
        from models.events import WeatherInfo
        new_weather = WeatherInfo(
            track_wetness=track_wetness,
            air_temp_celsius=air_temp,
            track_temp_celsius=track_temp,
            wetness_bucket=w_bucket,
            temperature_bucket=t_bucket,
        )
        with self._state_lock:
            if not self._current_session:
                raise RuntimeError("No active session while emitting weather change")

            weather_changed = (
                self._current_weather is None
                or self._current_weather.wetness_bucket != new_weather.wetness_bucket
                or self._current_weather.temperature_bucket != new_weather.temperature_bucket
            )

            # Snapshot before in-place writes so previous_session describes the
            # state before this tick.
            previous_session = replace(self._current_session) if weather_changed else None

            # Refresh raw percent on every tick; it can change without a bucket
            # edge and is not a watched field.
            self._current_session.track_wetness_percent = float(track_wetness)

            if not weather_changed:
                self._current_weather = new_weather
                return

            import traceback
            caller = traceback.extract_stack()[-2]
            diffs = []
            if self._current_weather:
                if self._current_weather.wetness_bucket != new_weather.wetness_bucket:
                    diffs.append(
                        f"wet_bucket {self._current_weather.wetness_bucket}->{new_weather.wetness_bucket}"
                    )
                if self._current_weather.temperature_bucket != new_weather.temperature_bucket:
                    diffs.append(
                        f"temp_bucket {self._current_weather.temperature_bucket}->{new_weather.temperature_bucket}"
                    )
            else:
                diffs.append("initial weather set")
            
            logger.info(f"Weather bucket change detected: {', '.join(diffs)}. Caller: {caller.filename}:{caller.lineno}")
            
            self._current_weather = new_weather
            self._current_session.track_wetness_bucket = new_weather.wetness_bucket
            self._current_session.track_temp_bucket = new_weather.temperature_bucket

        if connector:
            connector._append_weather_changed(
                WeatherChangedEvent(
                    session_change=SessionStateChange(current=self._current_session, previous=previous_session)
                )
            )

    def emit_tyre_change(
        self,
        compound: str,
        current_age: float,
        previous_compound: Optional[str],
        previous_age: Optional[float],
        tracking_connector: Optional["TrackingConnector"] = None,
    ) -> None:
        from models.events import SessionStateChange, TyreChangedEvent
        
        connector = tracking_connector or self._tracking_connector
        
        if not self._current_session:
            raise RuntimeError("No active session while emitting tyre change")
        previous_session = replace(self._current_session) if previous_compound else None
        self._current_session.player_compound = compound

        if connector:
            connector._append_tyre_changed(
                TyreChangedEvent(
                    session_change=SessionStateChange(current=self._current_session, previous=previous_session)
                )
            )

    def _emit_session_end(
        self,
        current_session: TelemetrySession,
        previous_session: Optional[TelemetrySession],
        connector: Optional["TrackingConnector"],
    ) -> None:
        from models.events import SessionEndEvent
        if connector:
            connector._append_session_end(
                SessionEndEvent(
                    current_session=current_session,
                    previous_session=previous_session,
                )
            )
    
    def _handle_session_change(
        self,
        session: TelemetrySession,
        previous_session: Optional[TelemetrySession],
        reason: str,
        connector: Optional["TrackingConnector"],
    ) -> None:
        """Apply a validated session change and emit the event."""
        
        with self._state_lock:
            is_new_session = not self._current_session or session.session_id != self._current_session.session_id
            
            if is_new_session:
                logger.info(f"Session changed: {session.track_name} ({session.session_id})")
                self._current_weather = None

            self._current_session = session
            self._stored_snapshot = replace(session)

        if connector:
            from game_monitor.connectors.tracking_connector import SessionChangeEvent
            connector._append_session_change(
                SessionChangeEvent(
                    current_session=self._current_session,
                    previous_session=previous_session,
                    reason=reason,
                )
            )
    
    def _validate_telemetry_session(
        self, session: TelemetrySession, player: Optional[PlayerTelemetry] = None
    ) -> None:
        """Validate TelemetrySession invariants before a state transition."""
        # A stored session must never carry NO_SESSION; session_type is read
        # unconditionally.
        if session.status is SessionStatus.NO_SESSION:
            raise ValueError("TelemetrySession status must not be NO_SESSION")

        if not session.simulator_name:
            raise ValueError("TelemetrySession simulator_name is required and must not be empty")
        if not session.track_name:
            raise ValueError("TelemetrySession track_name is required and must not be empty")

        # player_compound is required only when player telemetry was supplied.
        if player is not None and not session.player_compound:
            raise ValueError("TelemetrySession player_compound is required when player telemetry is supplied")

        if session.track_length_meters <= 0:
            raise ValueError(
                f"TelemetrySession track_length_meters must be > 0, got {session.track_length_meters}"
            )
        if session.session_time_seconds < 0:
            raise ValueError(
                f"TelemetrySession session_time_seconds must be >= 0, got {session.session_time_seconds}"
            )
        
        if session.track_wetness_bucket < 0 or session.track_wetness_bucket > 3:
            raise ValueError(
                f"TelemetrySession track_wetness_bucket must be in range 0-3, got {session.track_wetness_bucket}"
            )
        
        # When present, track_wetness_percent must be 0-100, not a 0-1 fraction.
        if session.track_wetness_percent is not None and (
            session.track_wetness_percent < 0 or session.track_wetness_percent > 100
        ):
            raise ValueError(
                f"TelemetrySession track_wetness_percent must be in range 0-100 if set, "
                f"got {session.track_wetness_percent}"
            )

        if session.track_temp_bucket < 0 or session.track_temp_bucket > 2:
            raise ValueError(
                f"TelemetrySession track_temp_bucket must be in range 0-2, got {session.track_temp_bucket}"
            )
        
        if session.session_progress is not None and session.session_progress < 0:
            raise ValueError(
                f"TelemetrySession session_progress must be non-negative if set, got {session.session_progress}"
            )
        
        if session.session_total is not None and session.session_total < 0:
            raise ValueError(
                f"TelemetrySession session_total must be non-negative if set, got {session.session_total}"
            )
        
        # Progress legitimately exceeds total in a time-based race (progress is
        # time) and after the flag has flown (cool-down lap).
        is_time_race = session.race_type == RaceType.TIME
        is_post_race = session.status.is_checkered

        if (
            session.session_progress is not None
            and session.session_total is not None
            and session.session_progress > session.session_total
            and not is_time_race
            and not is_post_race
        ):
            raise ValueError(
                f"TelemetrySession session_progress ({session.session_progress}) "
                f"must be <= session_total ({session.session_total})"
            )
    
    @staticmethod
    def _extract_tyre_compound_from_wheel_compounds(
        wheel_compounds: Optional[list[WheelCompoundData]],
    ) -> str:
        if not wheel_compounds:
            raise ValueError("Telemetry missing wheel compound data for tyre compound extraction")
        if len(wheel_compounds) != 4:
            raise ValueError(f"Expected 4 wheel compounds, got {len(wheel_compounds)}")
        
        compounds = []
        for wheel in wheel_compounds:
            compound = getattr(wheel, "tyre_compound", None)
            if not compound:
                raise ValueError("Wheel compound data missing tyre_compound")
            compounds.append(compound)
        
        compound_map = {
            "fl": compounds[0],
            "fr": compounds[1],
            "rl": compounds[2],
            "rr": compounds[3],
        }
        return json.dumps(compound_map, sort_keys=True)
