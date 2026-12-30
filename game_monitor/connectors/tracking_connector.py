# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, Optional
from uuid import UUID
import dataclasses
import json
import logging
import threading
import time

from models.core import GameState
from models.core.aero_stall_source import AeroStallSource
from models.core.game_quirks import GameContext
from models.core.data_delegate import IDataDelegate
from models.events import (
    PlayerFrameUpdateEvent,
    PlayerCarChangedEvent,
    TyreChangedEvent,
    WeatherChangedEvent,
    SessionChangeEvent,
    SessionEndEvent,
    PitEntryEvent,
    PitExitEvent,
)
from game_monitor.tracking.session_state_manager import SessionStateManager
from game_monitor.tracking.session_lifecycle import SessionLifecycle
from models.session import SessionStatus, TelemetrySession
from models.telemetry import (
    DriverTelemetry,
    PlayerTelemetry,
    PlayerTelemetryLap,
    SCHEMA_FOR_DATACLASS,
    TelemetryLap,
)
from game_monitor.events.telemetry_receiver import TelemetryReceiver
from game_monitor.tracking.driver_registry import DriverRegistry
from storage.lap_recordings import LapRecordings
from voice.voice_client import VoiceClient
from utils.update_rates import TRACKING_LOOP_INTERVAL_S

logger = logging.getLogger(__name__)


class TrackingConnector(ABC):
    """Base connector for lap and session tracking.

    Subclasses feed telemetry frames via ingest_telemetry_frame().
    """

    # Dataclass types expected from each named source channel. LOADED -> ACTIVE
    # is blocked until every (source, type) pair has validated once in pre-flight.
    # An empty mapping disables the gate.
    _required_validations: Dict[str, set] = {}

    # Optional per-tick profiler; set by utils.frame_profiler.frame_profile_session
    # when running with SETUP_WHISPERER_FRAME_PROFILE=1.
    _frame_profiler = None

    # Game name and session-independent quirks; subclasses set both.
    GAME_NAME: str = ""
    STATIC_QUIRKS: tuple = ()
    # How this game's telemetry can tell how much of its normal downforce the car had; None where it cannot.
    AERO_STALL_SOURCE: Optional[AeroStallSource] = None

    def __init__(
        self,
        voice_client: VoiceClient,
        poll_interval_seconds: float = TRACKING_LOOP_INTERVAL_S,
        lap_recordings: Optional[LapRecordings] = None,
    ):
        """Initialize the tracking connector.

        Args:
            voice_client: Voice client for audio feedback.
            poll_interval_seconds: Polling interval for the connector loop.
            lap_recordings: Where the laps the player completes are recorded.
        """
        self._voice_client = voice_client
        self._lap_recordings = lap_recordings
        self._poll_interval_seconds = poll_interval_seconds
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._state_lock = threading.RLock()
        self._game_state = GameState.DISCONNECTED

        self._session_manager = SessionStateManager(tracking_connector=self)
        self._telemetry_receiver: Optional[TelemetryReceiver] = None
        # One lifecycle per connector; it remembers active and completed session
        # keys to suppress republished sessions across teardown.
        self._lifecycle = SessionLifecycle()

        self._last_cleanup_session_id: Optional[UUID] = None
        self._last_cleanup_session_time_s: Optional[float] = None
        self._last_player_frame_session_time_s: Optional[float] = None

        # Pre-flight validation gate state (see _preflight_check).
        self._validated_pairs: set = set()
        self._validated_packet: Dict[str, bool] = {
            source: False for source in self._required_validations
        }
        # Last missing-sources tuple that produced a refusal
        # warning. Used to suppress duplicate per-tick refusal log lines.
        self._last_refusal_key: Optional[tuple] = None

    def game_quirks(self) -> tuple:
        """Quirks true of this game now, including those observed from live telemetry."""
        return tuple(self.STATIC_QUIRKS)

    def game_context(self) -> GameContext:
        """Name, origin and caveats, for whoever reads a lap from this connector."""
        return GameContext(
            game_name=self.GAME_NAME or type(self).__name__,
            connector=type(self).__name__,
            quirks=self.game_quirks(),
            aero_stall=self.AERO_STALL_SOURCE,
        )

    @abstractmethod
    def update_state(self) -> None:
        """Read game data and feed telemetry frames, session and weather changes."""
        pass

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def stop(self) -> None:
        logger.info(f"{self.__class__.__name__}: Stopping connector...")
        self._stop_event.set()
        if self._thread:
            if self._thread is threading.current_thread():
                return
            self._thread.join(timeout=5)

    def _run(self) -> None:
        # perf_counter: time.monotonic ticks every 15.6 ms on Windows, coarser than the poll interval.
        while not self._stop_event.is_set():
            start_ts = time.perf_counter()
            try:
                profiler = TrackingConnector._frame_profiler
                if profiler is not None:
                    with profiler.capture():
                        self.update_state()
                else:
                    self.update_state()

                if self._telemetry_receiver is not None:
                    self._telemetry_receiver.flush_deferred_logs()
            except Exception as exc:
                self._stop_event.set()
                raise

            elapsed = time.perf_counter() - start_ts
            remaining = self._poll_interval_seconds - elapsed
            if remaining > 0:
                self._stop_event.wait(remaining)
            else:
                ms_over = (elapsed - self._poll_interval_seconds) * 1000.0
                missed_frames = int((elapsed - self._poll_interval_seconds) / self._poll_interval_seconds)
                logger.warning(
                    f"TRACKING CONNECTOR RUNNING SLOW (+{ms_over:.1f}ms, missed {missed_frames} frames)"
                )

    def _maybe_create_telemetry_receiver(self, track_length_m: float) -> None:
        if self._telemetry_receiver is not None:
            return
        # The connector is the authority on the game its frames come from, so
        # it is what a retained lap asks for its origin and quirks.
        self._telemetry_receiver = TelemetryReceiver(
            track_length_m=track_length_m,
            voice_client=self._voice_client,
            session_manager=self._session_manager,
            game_context=self.game_context,
            lap_recordings=self._lap_recordings,
        )
        logger.info("TelemetryReceiver created (state=%s)", self._game_state.value)
        # The receiver is created before the first emit_session, so publish the
        # status accumulated while it was absent.
        self._publish_session_status()

    def _stop_telemetry_receiver(self) -> None:
        if self._telemetry_receiver is None:
            return
        logger.info("TelemetryReceiver stopped (state=%s)", self._game_state.value)
        self._telemetry_receiver.close()
        self._telemetry_receiver = None

    def reset_session_state(self) -> None:
        """Reset all session-scoped state including the telemetry receiver.

        Runs under the state lock so the receiver and session are cleared as
        one unit.
        """
        with self._state_lock:
            self._stop_telemetry_receiver()
            self._session_manager.reset()
            self._on_session_reset()

    def _on_session_reset(self) -> None:
        pass

    def _require_receiver(self, event_name: str) -> TelemetryReceiver:
        if self._telemetry_receiver is None:
            raise RuntimeError(
                f"Cannot emit {event_name}: TelemetryReceiver not active "
                f"(game_state={self._game_state.value})"
            )
        return self._telemetry_receiver

    def _append_session_change(self, event: SessionChangeEvent) -> None:
        self._require_receiver("SessionChangeEvent").on_session_change(event)

    def _append_session_end(self, event: SessionEndEvent) -> None:
        self._require_receiver("SessionEndEvent").on_session_end(event)

    def _append_weather_changed(self, event: WeatherChangedEvent) -> None:
        self._require_receiver("WeatherChangedEvent").on_weather_changed(event)

    def _append_tyre_changed(self, event: TyreChangedEvent) -> None:
        self._require_receiver("TyreChangedEvent").on_tyre_changed(event)

    def _append_player_car_changed(self, event: PlayerCarChangedEvent) -> None:
        self._require_receiver("PlayerCarChangedEvent").on_player_car_changed(event)

    def _append_player_frame_update(self, event: PlayerFrameUpdateEvent) -> None:
        self._require_receiver("PlayerFrameUpdateEvent").on_player_frame_update(event)

    def _append_pit_entry(self, event: PitEntryEvent) -> None:
        self._require_receiver("PitEntryEvent").on_pit_entry(event)

    def _append_pit_exit(self, event: PitExitEvent) -> None:
        self._require_receiver("PitExitEvent").on_pit_exit(event)




    def ingest_telemetry_frame(
        self,
        telemetry: DriverTelemetry | PlayerTelemetry,
        *,
        flag_yellow: bool = False,
        flag_other: bool = False,
        lap_time_seconds: Optional[float] = None,
    ) -> None:
        """Validate and route a telemetry frame to the driver's lap buffer.

        A lap completes when the frame's lap number differs from the buffered
        frames' lap number. No-op without a telemetry receiver.
        """
        if self._telemetry_receiver is None:
            return

        with self._state_lock:
            session = self._session_manager.get_current_session()
            if isinstance(telemetry, PlayerTelemetry) and not telemetry.is_player:
                raise TypeError(
                    "PlayerTelemetry must have is_player=True (connector state/ready mismatch)"
                )
            player_id = self._telemetry_receiver.get_player_id()
            if (
                player_id is not None
                and telemetry.driver_id == player_id
                and not telemetry.is_player
            ):
                raise TypeError(
                    f"Player telemetry flag mismatch for driver_id={telemetry.driver_id} "
                    "(connector state/ready mismatch)"
                )

            if not self._is_telemetry_ready_for_ingest(telemetry=telemetry, session=session):
                return

            is_player = telemetry.is_player

            if is_player:
                if not isinstance(telemetry, PlayerTelemetry):
                    raise TypeError(
                        f"Player telemetry must be PlayerTelemetry, got {type(telemetry).__name__}"
                    )
                self._ingest_player_frame(
                    telemetry=telemetry,
                    flag_yellow=flag_yellow,
                    flag_other=flag_other,
                    lap_time_seconds=lap_time_seconds,
                    session=session,
                    session_state_manager=self._session_manager,
                )
            else:
                self._ingest_driver_frame(
                    telemetry=telemetry,
                    flag_yellow=flag_yellow,
                    flag_other=flag_other,
                    lap_time_seconds=lap_time_seconds,
                    session=session,
                )

    def _is_telemetry_ready_for_ingest(
        self,
        *,
        telemetry: DriverTelemetry | PlayerTelemetry,
        session: Optional[TelemetrySession],
    ) -> bool:
        if session is None:
            logger.debug(
                "Dropping telemetry frame: driver=%s state=%s reason=no_active_session",
                telemetry.driver_id,
                self._game_state.value,
            )
            return False

        weather = self._session_manager.get_current_weather()
        if weather is None:
            logger.debug(
                "Dropping telemetry frame: driver=%s state=%s reason=weather_not_initialized",
                telemetry.driver_id,
                self._game_state.value,
            )
            return False

        receiver = self._telemetry_receiver
        if receiver is None:
            logger.debug(
                "Dropping telemetry frame: driver=%s state=%s reason=telemetry_receiver_missing",
                telemetry.driver_id,
                self._game_state.value,
            )
            return False

        if receiver.race_engineer.trackInfo is None:
            logger.debug(
                "Dropping telemetry frame: driver=%s state=%s reason=track_info_not_initialized",
                telemetry.driver_id,
                self._game_state.value,
            )
            return False

        return True

    def _should_drop_boundary_frame(self, telemetry: DriverTelemetry | PlayerTelemetry) -> bool:
        """Drop frames with a negative lap distance at the start/finish boundary.

        A sim can stamp a boundary frame with the new lap number and a negative
        distance, which floors to segment index -1 and corrupts lap accounting.
        """
        if telemetry.lap_distance_meters >= 0:
            return False
        logger.debug(
            "Dropping S/F boundary frame (negative lap distance): driver=%s lap=%s dist=%.2fm",
            telemetry.driver_id,
            telemetry.lap_number,
            telemetry.lap_distance_meters,
        )
        return True

    def _ingest_player_frame(
        self,
        *,
        telemetry: PlayerTelemetry,
        flag_yellow: bool,
        flag_other: bool,
        lap_time_seconds: Optional[float],
        session: Optional[TelemetrySession],
        session_state_manager: SessionStateManager,
    ) -> None:
        if self._should_drop_boundary_frame(telemetry):
            return
        self._cleanup_stale_drivers(telemetry.session_time_s)

        self._telemetry_receiver.ingest_player_frame(
            telemetry=telemetry,
            flag_yellow=flag_yellow,
            flag_other=flag_other,
            lap_time_seconds=lap_time_seconds,
            session=session,
            session_state_manager=self._session_manager,
            game_state=self._game_state,
            tracking_connector=self,
        )

        if session is None:
            raise RuntimeError("No active session while emitting segment")
        self._telemetry_receiver.maybe_emit_segment(telemetry, session, self)

    def _ingest_driver_frame(
        self,
        *,
        telemetry: DriverTelemetry,
        flag_yellow: bool,
        flag_other: bool,
        lap_time_seconds: Optional[float],
        session: Optional[TelemetrySession],
    ) -> None:
        if self._should_drop_boundary_frame(telemetry):
            return
        if not session:
            raise RuntimeError("No active session while ingesting driver frame")
        weather = self._session_manager.get_current_weather()
        if weather is None:
            raise RuntimeError("No weather info while ingesting driver frame")
        self._telemetry_receiver.ingest_driver_frame(
            telemetry=telemetry,
            flag_yellow=flag_yellow,
            flag_other=flag_other,
            lap_time_seconds=lap_time_seconds,
            session=session,
            weather=weather,
            session_info=session,
            game_state=self._game_state,
            tracking_connector=self,
        )

    def _cleanup_stale_drivers(self, current_session_time_s: float) -> None:
        """Remove drivers whose session_time_s is more than 10 seconds behind current time (disconnected)."""
        cleanup_interval_s = 10.0
        player_feed_gap_limit_s = 2.0

        session = self._session_manager.get_current_session()
        if not session:
            return

        if self._last_cleanup_session_id != session.session_id:
            self._last_cleanup_session_id = session.session_id
            self._last_cleanup_session_time_s = None
            self._last_player_frame_session_time_s = None

        previous_frame_time_s = self._last_player_frame_session_time_s
        self._last_player_frame_session_time_s = current_session_time_s

        # Only run cleanup once the session is under way: on the grid the field
        # is stationary and its frames are sparse, which reads as a mass
        # disconnect.
        if session.status.is_pre:
            self._last_cleanup_session_time_s = current_session_time_s
            return

        # A jump or rewind between consecutive player frames means the feed
        # stalled or its clock was rebased (e.g. LMU's pit-stop screen). Re-arm
        # the window so trailing drivers are not mistaken for disconnects.
        if previous_frame_time_s is not None:
            frame_gap_s = current_session_time_s - previous_frame_time_s
            if frame_gap_s < 0 or frame_gap_s > player_feed_gap_limit_s:
                logger.info(
                    "Player feed gap of %.3fs detected; re-arming stale driver cleanup",
                    frame_gap_s,
                )
                self._last_cleanup_session_time_s = current_session_time_s
                return

        if self._last_cleanup_session_time_s is not None:
            time_since_last_cleanup = current_session_time_s - self._last_cleanup_session_time_s
            if time_since_last_cleanup < cleanup_interval_s:
                return
        
        self._last_cleanup_session_time_s = current_session_time_s

        if self._telemetry_receiver is None:
            return
        player_id = self._telemetry_receiver.get_player_id()
        stale_ids = self._telemetry_receiver.cleanup_stale_drivers(
            current_session_time_s,
            player_id,
            stale_threshold_s=10.0
        )
        
        for driver_id in stale_ids:
            self._on_driver_removed(driver_id)

    def _on_driver_removed(self, driver_id: str) -> None:
        return
    
    def emit_session(self, session: TelemetrySession, player: Optional[PlayerTelemetry] = None) -> None:
        with self._state_lock:
            current_session = self._session_manager.get_current_session()
            is_new_session = not current_session or session.session_id != current_session.session_id
            
        if is_new_session:
            session_dict = {
                "session_id": str(session.session_id),
                "simulator_name": session.simulator_name,
                "track_name": session.track_name,
                "track_length_meters": session.track_length_meters,
                "status": session.status.value,
                "flag": session.flag.value,
                "session_time_seconds": session.session_time_seconds,
                "track_wetness_bucket": session.track_wetness_bucket,
                "track_wetness_percent": session.track_wetness_percent,
                "track_temp_bucket": session.track_temp_bucket,
                "player_car_name": session.player_car_name,
                "player_car_class": session.player_car_class,
                "player_name": session.player_name,
                "total_laps": session.total_laps,
                "time_remaining_seconds": session.time_remaining_seconds,
                "leader_lap": session.leader_lap,
                "player_compound": session.player_compound,
                "race_type": session.race_type.value if session.race_type else None,
                "session_progress": session.session_progress,
                "session_total": session.session_total,
            }
            logger.info(f"Session changed: {session.track_name} ({session.session_id})")
            logger.info(f"Full TelemetrySession data: {json.dumps(session_dict, sort_keys=True)}")
            self._clear_lap_buffers()
            # Receiver is created by _maybe_create_telemetry_receiver before the first emit_session.
        self._publish_session_status(session_hint=session)
        self._session_manager.emit_session(session, player, self)

    def emit_weather(self, track_wetness: int, air_temp: float, track_temp: float) -> None:
        self._session_manager.emit_weather(track_wetness, air_temp, track_temp, self)

    def _clear_lap_buffers(self) -> None:
        if self._telemetry_receiver is not None:
            self._telemetry_receiver.clear_tracking()

    def _publish_session_status(self, session_hint: Optional[TelemetrySession] = None) -> None:
        """Publish the current lifecycle status and game state to the registry."""
        receiver = self._telemetry_receiver
        if receiver is None:
            return
        receiver.registry.set_session_status(self._resolve_session_status(session_hint))
        receiver.registry.set_game_state(self._game_state)

    def _resolve_session_status(
        self, session_hint: Optional[TelemetrySession] = None
    ) -> SessionStatus:
        if self._game_state in (GameState.DISCONNECTED, GameState.IDLE):
            return SessionStatus.NO_SESSION
        session = session_hint or self._session_manager.get_current_session()
        if session is None:
            return SessionStatus.NO_SESSION
        return session.status

    def _preflight_check(self, source: str, instance: object) -> None:
        """Validate the first sample of each declared type produced for ``source``.

        Runs the matching Pydantic schema on ``dataclasses.asdict(instance)``
        once per ``(source, type)`` while in LOADED; later calls are O(1).
        When every declared pair has validated, the source flips to validated
        and unblocks LOADED -> ACTIVE.

        Raises:
            ValueError: ``source`` or its type has no declared validation.
            RuntimeError: schema validation failed.
        """
        # Only accumulate while LOADED: earlier states lack complete session data.
        if self._game_state != GameState.LOADED:
            return
        if not self._required_validations:
            return
        required = self._required_validations.get(source)
        if required is None:
            raise ValueError(
                f"Pre-flight: connector {type(self).__name__} called "
                f"_preflight_check with undeclared source {source!r}"
            )
        # Match on the most-derived declared type: PlayerTelemetry subclasses
        # DriverTelemetry, and an exact-type test would miss that.
        instance_type = self._declared_type_for(instance, required)
        if instance_type is None:
            return
        key = (source, instance_type)
        if key in self._validated_pairs:
            return

        # Validate outside the state lock so slow schema checks do not block
        # readers; re-check membership under the lock before recording.
        schema = SCHEMA_FOR_DATACLASS.get(instance_type)
        if schema is None:
            raise ValueError(
                f"Pre-flight: no validation schema registered for "
                f"{instance_type.__name__} (source={source!r}). Either add it "
                f"to SCHEMA_FOR_DATACLASS or remove it from "
                f"{type(self).__name__}._required_validations."
            )
        try:
            schema.model_validate(dataclasses.asdict(instance))
        except Exception as exc:
            raise RuntimeError(
                f"Pre-flight validation failed for source={source!r} "
                f"type={instance_type.__name__}: {exc}"
            ) from exc

        with self._state_lock:
            if key in self._validated_pairs:
                return
            self._validated_pairs.add(key)
            if all((source, t) in self._validated_pairs for t in required):
                if not self._validated_packet.get(source, False):
                    self._validated_packet[source] = True
                    # Refusal reason set shrank; allow the next refusal to log.
                    self._last_refusal_key = None
                    logger.info(
                        "Pre-flight validation complete for source %r (types: %s)",
                        source,
                        sorted(t.__name__ for t in required),
                    )

    @staticmethod
    def _declared_type_for(instance: object, required: set) -> Optional[type]:
        """Most-derived declared type matching ``instance``, or None."""
        matches = [t for t in required if isinstance(instance, t)]
        if not matches:
            return None
        return max(matches, key=lambda t: len(t.__mro__))

    def _reset_validation_state(self) -> None:
        self._validated_pairs.clear()
        self._validated_packet = {source: False for source in self._required_validations}
        self._last_refusal_key = None

    def _all_packets_validated(self) -> bool:
        """True when every declared packet has validated."""
        if not self._required_validations:
            return True
        return all(self._validated_packet.values())

    def transition_to_game_state(self, new_state: GameState, reason: str) -> None:
        """Transition to a new game state.

        Refuses LOADED -> ACTIVE while pre-flight validation is incomplete; stays
        in LOADED so the connector keeps producing frames until every declared
        source has been validated. Resets the gate on transitions back to
        DISCONNECTED/IDLE so a game restart triggers a fresh validation pass.

        Args:
            new_state: The target game state to transition to.
            reason: The reason for this transition.
        """
        with self._state_lock:
            old_state = self._game_state
            if new_state == GameState.ACTIVE and not self._all_packets_validated():
                missing_sources = tuple(sorted(
                    source for source, ok in self._validated_packet.items() if not ok
                ))
                # Retries fire at the polling rate; log only when the reason changes.
                refusal_key = missing_sources
                if refusal_key != self._last_refusal_key:
                    logger.warning(
                        "Refusing transition to ACTIVE: pre-flight incomplete "
                        "(missing_sources=%s attempted_reason=%s)",
                        list(missing_sources),
                        reason,
                    )
                    self._last_refusal_key = refusal_key
                return
            if new_state in (GameState.DISCONNECTED, GameState.IDLE):
                self._reset_validation_state()
            if old_state != new_state:
                logger.info(
                    "Game state transition: %s -> %s (reason: %s)",
                    old_state.value,
                    new_state.value,
                    reason,
                )
                self._last_refusal_key = None
            self._game_state = new_state
            self._publish_session_status()

    def get_game_state(self) -> GameState:
        """Return the current game state."""
        with self._state_lock:
            return self._game_state


    def get_player_current_lap(self, driver_id: str) -> Optional[TelemetryLap | PlayerTelemetryLap]:
        with self._state_lock:
            if self._telemetry_receiver is None:
                return None
            return self._telemetry_receiver.get_player_current_lap(driver_id)

    def get_player_previous_lap(self) -> Optional[PlayerTelemetryLap]:
        with self._state_lock:
            if self._telemetry_receiver is None:
                return None
            return self._telemetry_receiver.get_player_previous_lap()

    def get_driver_index(self) -> DriverRegistry:
        """Return the shared driver registry; raises when the receiver is inactive."""
        with self._state_lock:
            if self._telemetry_receiver is None:
                raise RuntimeError("Telemetry receiver not active - cannot access driver index")
            return self._telemetry_receiver.registry

    @property
    def race_engineer(self) -> Optional["RaceEngineer"]:
        """Return the RaceEngineer, or None when no telemetry receiver is active."""
        receiver = self._telemetry_receiver
        if receiver is not None:
            return receiver.race_engineer
        return None

    @property
    def data_delegate(self) -> Optional[IDataDelegate]:
        if self._telemetry_receiver is None:
            return None
        return self._telemetry_receiver.data_delegate


    def get_player_id(self) -> Optional[str]:
        with self._state_lock:
            if self._telemetry_receiver is None:
                return None
            return self._telemetry_receiver.get_player_id()

    def get_session_info(self) -> Optional[TelemetrySession]:
        return self._session_manager.get_current_session()

    def get_session_status(self) -> SessionStatus:
        """The current lifecycle status. NO_SESSION when nothing is loaded.

        The single source of truth the controller and UI branch on.
        """
        with self._state_lock:
            return self._resolve_session_status()
