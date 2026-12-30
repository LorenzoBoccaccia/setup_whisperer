# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations
from typing import Callable, Dict, List, Optional

from models.core import GameState
from models.core.game_quirks import GameContext
from coaching.pit_planner import RaceStrategy
from collections.abc import Mapping
from dataclasses import dataclass

from storage.database import DatabaseManager
from storage.lap_recordings import LapRecordings

from coaching.stint_logger import PlayerStintLogger
from coaching.pit_planner import PitPlanner
from coaching.gatekeeper_coach import GatekeeperCoach
from coaching.solid_cars_gate import SolidCarsGate
from models.track import SegmentedTrack, SegmentedLap
from coaching.traffic_manager import TrafficCoach
from coaching.awareness_manager import AwarenessCoach
from coaching.track_limit_manager import TrackLimitCoach
from coaching.telemetry_coach import TelemetryCoach
from coaching.rejoin_helper import RejoinHelper
from coaching.coach_base import ICoachBase, CoachLapSnapshot


from models.events import (
    SessionStateChange,
    SegmentData,
    PlayerCarInfo,
    TyreChangeInfo,
    PitEntryData,
    PitExitData,
)
from models.session import TelemetrySession
from models.telemetry import DriverTelemetry, PlayerTelemetry, PlayerTelemetryLap, TelemetryLap
from models.core.tick_with_driver import DriverInfo, ITickWithDriver
from game_monitor.tracking.lap_bucket_store import LapBucketStore
from game_monitor.tracking.lap_processing import (
    BucketReference,
    BucketReferenceLoad,
    LapForProcessing,
    ProcessedLap,
)
from models.tracking import LapBucketKey, LapBucketSnapshot

from voice.voice_client import VoiceClient

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from game_monitor.tracking.driver_registry import DriverRegistry

import logging
import json

from utils.voice_manager import VoiceManager
from utils.support_mode_manager import SupportModeManager
from utils.background_worker import BackgroundWorker
from utils.pit_strategy_coordinator import PitStrategyCoordinator

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class UxSnapshot:
    track_info: SegmentedTrack
    session: TelemetrySession
    drivers: DriverInfo
    player_driver: PlayerTelemetry
    player_current_lap: PlayerTelemetryLap
    player_previous_lap: Optional[PlayerTelemetryLap]


class RaceEngineer(ITickWithDriver):
    """Orchestrates session, driver, and track state and coordinates coaches;
    reads data only through ControllerDataAccess getters."""

    def __init__(
        self,
        connector_manager,
        voice_client: VoiceClient,
        data_access: DriverRegistry = None,
        game_context_provider: Optional[Callable[[], GameContext]] = None,
        lap_recordings: Optional[LapRecordings] = None,
    ):
        if voice_client is None:
            raise ValueError("voice_client is required")
        if data_access is None:
            raise ValueError("data_access is required")
        if lap_recordings is not None and game_context_provider is None:
            raise ValueError("game_context_provider is required to record laps: a recording names its game")
        self.connector_manager = connector_manager
        self._game_context_provider = game_context_provider
        self._lap_recordings = lap_recordings
        self._data_access = data_access
        self._track_info: Optional[SegmentedTrack] = None
        self._session_info_for_shutdown: Optional[TelemetrySession] = None
        self._reference_laps_by_compound: Dict[str, SegmentedLap] = {}

        self._db_manager = DatabaseManager.get_instance()

        self._voice_manager = VoiceManager(voice_client, self._db_manager)

        self._support_mode_manager = SupportModeManager(self._voice_manager)

        self._coaches: List[ICoachBase] = self._initialize_coaches()

        self._track_limit_coach: TrackLimitCoach = next(c for c in self._coaches if isinstance(c, TrackLimitCoach))
        self._telemetry_coach: TelemetryCoach = next(c for c in self._coaches if isinstance(c, TelemetryCoach))

        self._pit_strategy_coordinator = PitStrategyCoordinator(self._pit_planner, self._db_manager)

        self._player_stint_logger: Optional[PlayerStintLogger] = next(
            (c for c in self._coaches if isinstance(c, PlayerStintLogger)), None
        )

        self._fatal_error_message: Optional[str] = None
        self._fatal_error: Optional[Exception | str] = None
        self._pending_player_car: Optional[str] = None
        self._current_player_car: Optional[str] = None
        self._current_compound: Optional[str] = None
        # The bucket whose reference lap is wanted. A loaded reference is
        # installed only while its bucket is still the one wanted.
        self._requested_bucket_key: Optional[LapBucketKey] = None
        self.lap_store = LapBucketStore(top_n=1)
        # Off-thread lap finalization: the capture loop submits completed laps
        # here; the worker persists and segments them, and results are drained
        # on the connector thread in on_player_frame_update.
        self._lap_worker: BackgroundWorker[
            LapForProcessing | BucketReferenceLoad, ProcessedLap | BucketReference
        ] = BackgroundWorker(self._process_job, name="lap-processing")
        self._lap_worker.start()
        self._latest_ux_snapshot: Optional[UxSnapshot] = None
        self._latest_drivers_snapshot: DriverInfo = {}

    def _initialize_coaches(self) -> List[ICoachBase]:
        pit_planner = PitPlanner(self._voice_manager)
        self._pit_planner = pit_planner

        gatekeeper = GatekeeperCoach([pit_planner])

        player_stint_logger = PlayerStintLogger()

        # Everything said about the other cars on track is said only where they
        # can touch the player's.
        traffic_calls = SolidCarsGate([
            TrafficCoach(self._voice_manager),
            AwarenessCoach(self._voice_manager),
            RejoinHelper(self._voice_manager),
        ])

        return [
            traffic_calls,
            TrackLimitCoach(self._voice_manager),
            player_stint_logger,
            gatekeeper,
            TelemetryCoach(game_context_provider=self._game_context_provider),
        ]

    @property
    def telemetry_coach(self) -> TelemetryCoach:
        return self._telemetry_coach

    @property
    def pit_strategy(self) -> Optional[RaceStrategy]:
        return self._pit_strategy_coordinator.current_strategy

    def recalculate_pit_strategy_from_ui(self, session: TelemetrySession) -> Optional[RaceStrategy]:
        if session is None:
            raise ValueError("session is required to recalculate pit strategy from UI")
        return self._pit_strategy_coordinator.recalculate_from_ui(session)

    @property
    def trackInfo(self) -> Optional[SegmentedTrack]:
        return self._track_info

    @property
    def fuel_multiplier(self) -> float:
        return self._pit_strategy_coordinator.fuel_multiplier

    @property
    def tire_multiplier(self) -> float:
        return self._pit_strategy_coordinator.tire_multiplier

    def set_fuel_multiplier(self, value: float) -> None:
        self._pit_strategy_coordinator.set_fuel_multiplier(value)
        if self._player_stint_logger:
            self._player_stint_logger.set_multipliers(
                self._pit_strategy_coordinator.fuel_multiplier,
                self._pit_strategy_coordinator.tire_multiplier,
            )

    def set_tire_multiplier(self, value: float) -> None:
        self._pit_strategy_coordinator.set_tire_multiplier(value)
        if self._player_stint_logger:
            self._player_stint_logger.set_multipliers(
                self._pit_strategy_coordinator.fuel_multiplier,
                self._pit_strategy_coordinator.tire_multiplier,
            )

    @property
    def available_voices(self) -> Dict[str, Dict]:
        return self._voice_manager.available_voices

    @property
    def current_voice_key(self) -> Optional[str]:
        return self._voice_manager.current_voice_key

    def set_voice(self, voice_key: str, announce: bool = False) -> None:
        """Change the active TTS voice; announces when ``announce`` is True."""
        self._voice_manager.set_voice(voice_key, announce=announce)

    def speak(self, text: str, **kwargs) -> None:
        self._voice_manager.speak(text, **kwargs)

    def alert(self, text: str, **kwargs) -> None:
        self._voice_manager.alert(text, **kwargs)

    def on_session_change(
        self,
        current_session: TelemetrySession,
        reason: str,
        previous_session: Optional[TelemetrySession] = None,
    ) -> None:
        """Handle session change event."""
        # Read GameState directly; a UI-state round trip can downgrade ACTIVE.
        game_state = self._data_access.get_game_state()

        logger.info(
            "RE - on_session_change called: session_id=%s status=%s game_state=%s reason=%s",
            current_session.session_id,
            current_session.status.value,
            game_state.value if game_state else None,
            reason,
        )

        if not self._is_session_ready():
            logger.info("RE - on_session_change: Skipping - not in LOADED/ACTIVE state")
            return

        current = current_session
        logger.info(f"RE - Session changed: {current.track_name} - {current.session_type.value}")
        self._latest_ux_snapshot = None

        if not current.player_car_name:
            raise ValueError("Session state missing player_car_name")
        player_car = current.player_car_name
        player_compound = current.player_compound

        # ACTIVE means the connector has validated player telemetry, so a
        # missing compound there is contradictory data, not absence.
        if game_state == GameState.ACTIVE and not player_compound:
            raise ValueError("Session state missing player_compound")

        previous_session = previous_session or self._session_info_for_shutdown

        if previous_session is None:
            is_same_session = False
        else:
            is_same_session = str(previous_session.session_id) == str(current.session_id)

        is_new_track = not previous_session or previous_session.track_name != current.track_name
        is_new_session_type = not previous_session or previous_session.session_type != current.session_type

        # SessionLifecycle is the single owner of restart detection and reports
        # it as a new session_id, already visible in is_same_session.
        if is_same_session and not is_new_track and not is_new_session_type:
            # Same session: skip the expensive rebuild but still forward the
            # update to coaches so flag and race-length changes are seen.
            logger.info(
                "RE - Session update: %s status=%s reason=%s",
                current.session_id,
                current.status.value,
                reason,
            )
            self._current_player_car = player_car
            if self._track_info is None:
                raise RuntimeError("trackInfo not initialized for session update")
            if player_compound:
                self._current_compound = player_compound
                self._load_bucket_context(car_name=player_car, tyre_compound=player_compound, session=current)
            elif current.status.is_pre:
                self._maybe_inject_strategy_compound(current)
            self._session_info_for_shutdown = current
            for coach in self._coaches:
                coach.on_session_update(current, self._track_info, reason)
            return

        if previous_session and self._track_info:
            logger.info("Session ending - closing stints before session transition")
            for coach in self._coaches:
                coach.on_session_end(previous_session, self._track_info, None)
            self._db_manager.clear_caches()

        logger.info(f"RE - New session: {current.track_name} - {current.session_type.value}")
        if self.lap_store:
            self.lap_store.clear_cache()
        self._session_info_for_shutdown = current
        self._track_info = SegmentedTrack(current.simulator_name, current.track_name, current.track_length_meters)
        self._data_access.set_track_info(self._track_info)
        self._reference_laps_by_compound.clear()
        # Reference laps just got cleared, so the next bucket request must load
        # even when its key matches the one requested before.
        self._requested_bucket_key = None
        self._current_player_car = player_car
        if player_compound:
            self._current_compound = player_compound

        self._voice_manager.speak(
            f"Setting up for the {current.session_type.value} session at {current.track_name}."
        )

        if current.track_wetness_bucket is None:
            raise ValueError("track_wetness_bucket missing from session state")
        if current.track_temp_bucket is None:
            raise ValueError("track_temp_bucket missing from session state")

        if player_compound:
            self._update_track_info_for_compound(player_compound, current)
        elif current.status.is_pre:
            self._maybe_inject_strategy_compound(current)

        for coach in self._coaches:
            coach.on_session_change(current, self._track_info, reason, previous_session)

        player = self.get_player_driver()
        strategy = self._pit_strategy_coordinator.request_initial_strategy(player)
        # Pre-session is a lifecycle question, not connector readiness.
        if current.status.is_pre and current.player_compound is None:
            self._maybe_inject_strategy_compound(current, strategy=strategy)

        if self._pending_player_car:
            try:
                self.on_player_car_changed(PlayerCarInfo(car_name=self._pending_player_car), current)
            except Exception:
                logger.exception("Failed to apply pending player car after session change")
                raise
            finally:
                self._pending_player_car = None

    def _maybe_inject_strategy_compound(
        self,
        session: TelemetrySession,
        *,
        strategy: Optional[RaceStrategy] = None,
    ) -> None:
        if session is None:
            raise ValueError("session is required to inject strategy compound")
        if session.player_compound:
            return
        if self._track_info is None:
            raise RuntimeError("trackInfo not initialized while injecting strategy compound")
        if not self._current_player_car:
            raise RuntimeError("player car not initialized while injecting strategy compound")

        resolved_strategy = strategy if strategy is not None else self.pit_strategy
        if resolved_strategy is None:
            return
        if not resolved_strategy.stints:
            raise ValueError("Pit strategy missing stints while injecting compound")

        compound_label = resolved_strategy.stints[0].compound
        if not compound_label:
            raise ValueError("Pit strategy stint missing compound")
        compound_map = {
            "fl": compound_label,
            "fr": compound_label,
            "rl": compound_label,
            "rr": compound_label,
        }
        session.player_compound = json.dumps(compound_map, sort_keys=True)
        self._current_compound = session.player_compound
        self._update_track_info_for_compound(session.player_compound, session)

    def on_session_end(self, current_session: TelemetrySession, previous_session: Optional[TelemetrySession] = None) -> None:
        """Handle session end event."""
        if not self._track_info:
            logger.warning("RE - on_session_end called but trackInfo not initialized")
            return

        logger.info("Calling on_session_end for all coaches")
        # Let coach exceptions propagate: a failure at the session boundary is
        # a bug in that coach.
        for coach in self._coaches:
            coach.on_session_end(current_session, self._track_info, previous_session)

    def on_weather_changed(self, session_change: SessionStateChange) -> None:
        """Handle weather changed event."""
        if not self._is_session_ready():
            logger.debug("RE - on_weather_changed: Skipping - not in LOADED/ACTIVE state")
            return
        self._apply_weather_change(session_change)

    def _apply_weather_change(self, session_change: SessionStateChange) -> None:
        current = session_change.current
        previous = session_change.previous

        if self._track_info is None:
            raise RuntimeError("trackInfo not initialized while handling weather change")
        if previous is None:
            raise RuntimeError("previous session state missing while handling weather change")
        if current.track_wetness_bucket is None:
            raise ValueError("track_wetness_bucket missing from session state")
        if current.track_temp_bucket is None:
            raise ValueError("track_temp_bucket missing from session state")
        if previous.track_wetness_bucket is None:
            raise ValueError("previous track_wetness_bucket missing from session state")
        if previous.track_temp_bucket is None:
            raise ValueError("previous track_temp_bucket missing from session state")
        if not current.player_car_name:
            raise ValueError("player_car_name missing from session state")

        logger.info(
            "RE - Weather changed: wet_bucket=%s temp_bucket=%s",
            current.track_wetness_bucket,
            current.track_temp_bucket,
        )

        announcements: list[str] = []
        if current.track_temp_bucket > previous.track_temp_bucket:
            announcements.append("Getting warmer.")
        elif current.track_temp_bucket < previous.track_temp_bucket:
            announcements.append("Getting colder.")
        if current.track_wetness_bucket > previous.track_wetness_bucket:
            announcements.append("Rain increasing.")
        elif current.track_wetness_bucket < previous.track_wetness_bucket:
            announcements.append("Drying up.")

        for announcement in announcements:
            self._voice_manager.speak(announcement)

        self._current_player_car = current.player_car_name

        if current.player_compound:
            self._current_compound = current.player_compound
            self._load_bucket_context(
                car_name=current.player_car_name,
                tyre_compound=current.player_compound,
                session=current,
            )

        for coach in self._coaches:
            coach.on_weather_change(current.track_temp_bucket, current.track_wetness_bucket, current)

    def on_tyre_changed(self, session_change: SessionStateChange) -> None:
        """Handle tyre changed event."""
        if not self._is_session_ready():
            logger.debug("RE - on_tyre_changed: Skipping - not in LOADED/ACTIVE state")
            return

        current = session_change.current
        if not current.player_compound:
            raise ValueError("Tyre change event missing player_compound")
        if not current.player_car_name:
            raise ValueError("Tyre change event missing player_car_name")

        if self._track_info is None:
            logger.debug(
                "RE - Skipping tyre change event (track not initialized yet): compound=%s",
                current.player_compound,
            )
            return

        previous_compound = session_change.previous.player_compound if session_change.previous else None
        compound = current.player_compound

        if previous_compound != compound:
            if previous_compound:
                logger.info("RE - Tyre compound changed: %s -> %s", previous_compound, compound)
            else:
                logger.info("RE - Tyre compound set to: %s", compound)
        else:
            logger.info("RE - Tyre change detected (same compound): %s", compound)

        self._current_player_car = current.player_car_name
        self._current_compound = compound
        self._update_track_info_for_compound(compound, current)
        change = TyreChangeInfo(compound=compound, previous_compound=previous_compound)
        for coach in self._coaches:
            coach.on_tyre_changed(change, current)

    def on_player_car_changed(self, player_car: PlayerCarInfo, session: TelemetrySession) -> None:
        """Handle player car changed event."""
        if not self._is_session_ready():
            logger.debug(
                "RE - on_player_car_changed: Skipping - not in LOADED/ACTIVE state, deferring car_name=%s",
                player_car.car_name,
            )
            self._pending_player_car = player_car.car_name
            return
        self._apply_player_car_change(player_car, session=session)

    def _apply_player_car_change(self, player_car: PlayerCarInfo, session: TelemetrySession) -> None:
        car_name = player_car.car_name
        if not car_name:
            raise ValueError("player car change event missing car_name")
        if not self._track_info:
            logger.debug(
                "RE - _apply_player_car_change: Deferring - track not initialized yet, car_name=%s",
                car_name,
            )
            self._pending_player_car = car_name
            return
        logger.info(f"RE - Player car update: {car_name}")
        self._current_player_car = car_name
        if session and session.player_compound:
            self._load_bucket_context(car_name=car_name, tyre_compound=session.player_compound, session=session)

    def on_player_frame_update(
        self,
        drivers: DriverInfo,
        player: PlayerTelemetry,
        player_current_lap: PlayerTelemetryLap,
        player_previous_lap: Optional[PlayerTelemetryLap],
        session: TelemetrySession,
    ) -> None:
        """Handle player frame update event."""
        if not self._is_player_telemetry_ready():
            logger.debug("RE - on_player_frame_update: Skipping - not in ACTIVE state")
            return

        if not drivers:
            raise ValueError("Player frame update missing drivers snapshot")
        if player is None:
            raise ValueError("Player frame update missing player telemetry")
        if player_current_lap is None:
            raise ValueError("Player frame update missing player current lap")
        if player_previous_lap is not None and not isinstance(player_previous_lap, PlayerTelemetryLap):
            raise TypeError(
                f"Expected PlayerTelemetryLap for player_previous_lap, got {type(player_previous_lap).__name__}"
            )

        self._process_driver_data(player)

        if self._track_info is None:
            raise RuntimeError("trackInfo not initialized for player frame update")

        # Install laps finished by the worker before coaches read references;
        # non-blocking.
        self._drain_processed_laps()

        lap_snapshot = self._build_coach_lap_snapshot()
        for coach in self._coaches:
            coach.before_graphic_update(
                self._track_info,
                lap_snapshot,
                drivers,
                player,
                player_current_lap,
                player_previous_lap,
                session,
            )

        if not isinstance(player, PlayerTelemetry):
            raise TypeError(f"Expected PlayerTelemetry for player, got {type(player).__name__}")

        for coach in self._coaches:
            coach.on_player_telemetry_update(self._track_info, player, drivers, session)

    def _build_coach_lap_snapshot(self) -> CoachLapSnapshot:
        if self._track_info is None:
            raise RuntimeError("trackInfo not initialized for coach snapshot")
        return CoachLapSnapshot(
            reference_lap=self._track_info.reference_lap,
            last_player_lap=self._track_info.last_player_lap,
            live_player_lap=None,
        )

    def on_segment_completed(self, data: SegmentData, session: TelemetrySession) -> None:
        """Handle segment completed event."""
        if not self._is_player_telemetry_ready():
            logger.debug("RE - on_segment_completed: Skipping - not in ACTIVE state")
            return

        if not data.player or not data.player_driver_id:
            raise ValueError("Segment data missing player telemetry")

        self._process_driver_data(data.player)

        if not self._track_info or not self._track_info.reference_lap:
            logger.debug("RE - on_segment_completed: trackInfo or reference_lap missing")
            return

        benchmark = self._track_info.reference_lap.get_sector_benchmark(data.segment_index)
        if benchmark:
            drivers = data.drivers

            if not isinstance(data.player, PlayerTelemetry):
                raise TypeError(f"Expected PlayerTelemetry for player in segment data, got {type(data.player).__name__}")

            for coach in self._coaches:
                coach.on_sector_change(self._track_info, benchmark, data.player, drivers, session)

    def on_pit_entry(self, data: PitEntryData, session: TelemetrySession) -> None:
        """Handle pit entry event."""
        if not self._is_player_telemetry_ready():
            logger.debug("RE - on_pit_entry: Skipping - not in ACTIVE state")
            return

        if self._track_info is None:
            logger.warning("RE - Pit entry received but trackInfo not initialized")
            return

        logger.info(f"RE - Pit entry detected for player: {data.player.car_name}, is_teleport={data.is_teleport}")

        for coach in self._coaches:
            coach.on_pit_entry(
                session_info=session,
                track_info=self._track_info,
                player=data.player,
                is_teleport=data.is_teleport,
            )

    def on_pit_exit(self, data: PitExitData, session: TelemetrySession) -> None:
        """Handle pit exit event."""
        if not self._is_player_telemetry_ready():
            logger.debug("RE - on_pit_exit: Skipping - not in ACTIVE state")
            return

        if self._track_info is None:
            logger.warning("RE - Pit exit received but trackInfo not initialized")
            return

        logger.info(f"RE - Pit exit detected for player: {data.player.car_name}")

        for coach in self._coaches:
            coach.on_pit_exit(
                session_info=session,
                track_info=self._track_info,
                player=data.player,
            )

    def on_lap_recorded(
        self,
        driver: PlayerTelemetry | DriverTelemetry,
        drivers: DriverInfo,
        completed_lap_telemetry: PlayerTelemetryLap | TelemetryLap,
        session: TelemetrySession,
    ) -> None:
        """Finalize a lap using the frames emitted by the tracking connector."""
        if completed_lap_telemetry.is_player and not self._is_player_telemetry_ready():
            logger.debug("RE - on_lap_recorded: Skipping player lap - not in ACTIVE state")
            return

        if completed_lap_telemetry is None:
            raise ValueError("Completed lap telemetry payload is missing")
        if not isinstance(completed_lap_telemetry, (TelemetryLap, PlayerTelemetryLap)):
            raise TypeError(
                "Unexpected lap payload type: "
                f"{type(completed_lap_telemetry).__name__}"
            )
        if not completed_lap_telemetry.frames:
            raise ValueError(
                f"Completed lap frames missing for uuid {completed_lap_telemetry.lap_uuid}"
            )
        if driver is None:
            raise ValueError("Lap recorded missing driver telemetry")
        if not isinstance(driver, DriverTelemetry):
            raise TypeError(
                f"Lap recorded driver telemetry must be DriverTelemetry, got {type(driver).__name__}"
            )
        if drivers is None:
            raise ValueError("Lap recorded missing drivers index")
        if driver.driver_id != completed_lap_telemetry.driver_id:
            raise ValueError(
                "Lap recorded driver_id mismatch "
                f"(driver={driver.driver_id}, lap={completed_lap_telemetry.driver_id})"
            )
        if completed_lap_telemetry.is_player and not isinstance(driver, PlayerTelemetry):
            raise TypeError(
                "Player lap driver telemetry must be PlayerTelemetry, "
                f"got {type(driver).__name__}"
            )

        self._intake_lap(
            completed_lap_telemetry,
            driver=driver,
            session=session,
        )

    def _intake_lap(
        self,
        completed_lap_telemetry: PlayerTelemetryLap | TelemetryLap,
        *,
        driver: PlayerTelemetry | DriverTelemetry,
        session: Optional[TelemetrySession] = None,
    ) -> None:
        """Connector-thread entry: refresh compound context, then hand the lap
        to the off-thread worker for persistence and segmentation.
        """
        lap = completed_lap_telemetry
        if not self._track_info:
            raise RuntimeError("trackInfo not initialized while finalizing lap")
        if not session:
            raise RuntimeError("session not initialized while finalizing lap")

        if lap.session_id != session.session_id:
            logger.warning(
                "RE - Rejecting lap from previous session: lap_session=%s current_session=%s lap_number=%s driver=%s",
                lap.session_id,
                session.session_id,
                lap.lap_number,
                driver.driver_id,
            )
            return

        is_player = lap.is_player
        lap_car_name = lap.car_name
        if not lap_car_name:
            raise ValueError("Telemetry lap missing car_name")

        if not lap.is_valid and not is_player:
            return

        if is_player and self._lap_recordings is not None:
            self._lap_recordings.record(lap, session, self._game_context_provider())

        if is_player:
            tyre_compound = self._extract_compound_from_lap(lap)
            self._current_player_car = lap_car_name
            if lap.is_valid:
                self._current_compound = tyre_compound
                self._load_bucket_context(car_name=lap_car_name, tyre_compound=tyre_compound, session=session)
            else:
                session_compound = session.player_compound
                if session_compound != tyre_compound:
                    logger.info(
                        "RE - Skipping compound reload for invalid player lap (lap_compound=%s session_compound=%s)",
                        tyre_compound,
                        session_compound,
                    )

        self._lap_worker.submit(
            LapForProcessing(lap=lap, session=session, driver=driver, player_car=self._current_player_car)
        )

    def _process_job(self, job: LapForProcessing | BucketReferenceLoad) -> Optional[ProcessedLap | BucketReference]:
        match job:
            case BucketReferenceLoad(key=key):
                return BucketReference(key, self._segmented_reference(self.lap_store.get_snapshot(key), key))
            case LapForProcessing():
                return self.process_lap(job)
            case _:
                raise TypeError(f"Lap worker job must be a lap or a bucket reference load, got {type(job).__name__}")

    def process_lap(self, item: LapForProcessing) -> Optional[ProcessedLap]:
        """Worker-thread persistence and segmentation; returns a self-describing
        ``ProcessedLap`` for the connector thread to install. Non-player laps
        that did not move the reference return ``None``."""
        lap = item.lap
        session = item.session
        track_info = self._track_info
        if track_info is None:
            return None

        tyre_compound = self._extract_compound_from_lap(lap)
        key = self._compute_bucket_key(car_name=lap.car_name, tyre_compound=tyre_compound, session=session)
        if not key:
            raise ValueError("No bucket key computed for telemetry lap")

        if lap.is_valid:
            logger.info(
                "RE - Storing valid lap %s for %s (time=%.3fs) in LapStore",
                lap.lap_number,
                lap.car_name,
                lap.lap_time_seconds,
            )
            self.lap_store.store_completed_lap(key, lap)
        else:
            logger.info("RE - Lap %s not valid, skipping LapStore", lap.lap_number)

        # Build the just-completed player lap's segmentation (player only).
        last_lap_segmented: Optional[SegmentedLap] = None
        last_lap_ready = False
        if lap.is_player:
            if not isinstance(lap, PlayerTelemetryLap):
                raise TypeError(
                    f"Player lap telemetry must be PlayerTelemetryLap, got {type(lap).__name__}"
                )
            last_lap_segmented = SegmentedLap(
                track_info.layoutLength, tyre_compound=tyre_compound, is_player_lap=True
            )
            last_lap_ready = True
            # Only a lap recorded from the line to the line has a lap clock to segment by.
            if not lap.is_full_coverage:
                logger.info(
                    "Skipping player segmented lap %s: not one whole lap (%s)",
                    lap.lap_number,
                    lap.validation_cause,
                )
                last_lap_ready = False
            else:
                try:
                    last_lap_segmented.put_data(lap)
                except ValueError as exc:
                    if self._is_input_estimation_insufficient(exc) or self._is_segment_data_insufficient(exc):
                        logger.warning(
                            "Skipping player segmented lap due to insufficient lap data: %s",
                            exc,
                        )
                        last_lap_ready = False
                    else:
                        raise

        # Rebuild the reference when the lap matches the player's car, including
        # an AI sharing the model.
        reference_segmented: Optional[SegmentedLap] = None
        is_fastest = False
        if lap.is_valid and item.player_car is not None and lap.car_name == item.player_car:
            snapshot = self.lap_store.get_snapshot(key)
            if snapshot and snapshot.top_laps:
                is_fastest = snapshot.top_laps[0].lap_uuid == lap.lap_uuid
            reference_segmented = self._segmented_reference(snapshot, key)

        # A non-player lap only matters here if it moved the reference.
        if not lap.is_player and reference_segmented is None:
            return None

        return ProcessedLap(
            lap=lap,
            driver=item.driver,
            session=session,
            compound=tyre_compound,
            last_lap_segmented=last_lap_segmented,
            last_lap_ready=last_lap_ready,
            reference_segmented=reference_segmented,
            is_fastest_player_lap=is_fastest,
        )

    def flush_pending_laps(self, *, timeout: float = 5.0) -> None:
        """Block until queued laps are processed, installed, and their stint
        rows written."""
        self._lap_worker.wait_until_idle(timeout=timeout)
        self._drain_processed_laps()
        if self._player_stint_logger:
            self._player_stint_logger.flush(timeout=timeout)

    def _drain_processed_laps(self) -> None:
        """Install worker results on the connector thread. Non-blocking."""
        # Install failures indicate a pipeline/coach mismatch; let them surface.
        for result in self._lap_worker.poll_results():
            match result:
                case BucketReference():
                    self._apply_bucket_reference(result)
                case ProcessedLap():
                    self.apply_processed_lap(result)

    def _apply_bucket_reference(self, loaded: BucketReference) -> None:
        if loaded.key != self._requested_bucket_key:
            return
        self._store_compound_laps(loaded.key.tyre_compound, loaded.reference)

    def apply_processed_lap(self, processed: ProcessedLap) -> None:
        """Install a worker result atomically and route it to the coaches,
        dropping results from a superseded session."""
        lap = processed.lap
        if self._track_info is None:
            return
        # Rollover guard: drop if a new session began while the lap was in the
        # worker.
        current = self.get_session()
        if current is not None and current.session_id != lap.session_id:
            logger.warning(
                "RE - Dropping processed lap from previous session: lap_session=%s current_session=%s lap=%s",
                lap.session_id,
                current.session_id,
                lap.lap_number,
            )
            return
        session = processed.session
        drivers = self._data_access

        # Last-lap publish + coach emission is player-only. A non-player lap
        # (an AI in the player's car) still reaches here to move the benchmark.
        if processed.is_player:
            driver = processed.driver
            if not isinstance(driver, PlayerTelemetry):
                raise TypeError(
                    f"Player lap driver telemetry must be PlayerTelemetry, got {type(driver).__name__}"
                )
            self._track_info.last_player_lap_telemetry = lap
            if processed.last_lap_ready and (lap.is_valid or lap.is_full_coverage):
                # Atomic publish: the fully-built SegmentedLap replaces the old
                # one by a single reference assignment; readers (UI, coaches)
                # never see a half-built lap.
                self._track_info.last_player_lap = processed.last_lap_segmented
                self._emit_player_lap_completed(
                    processed.last_lap_segmented,
                    player=driver,
                    drivers=drivers,
                    last_lap_telemetry=lap,
                    session=session,
                )
            elif not processed.last_lap_ready and self._player_stint_logger:
                self._player_stint_logger.on_player_lap_completed(
                    self._track_info,
                    processed.last_lap_segmented,
                    driver,
                    drivers,
                    lap,
                    session,
                )

        # Publish the refreshed reference, guarding against a car swap since
        # capture. Runs for player and AI-in-player-car laps alike.
        if processed.reference_segmented is not None and self._current_player_car == lap.car_name:
            if processed.is_fastest_player_lap:
                logger.info("RE - New fastest lap %s in player car; reference updated", lap.lap_number)
            self._store_compound_laps(processed.compound, processed.reference_segmented)

    @staticmethod
    def _is_input_estimation_insufficient(exc: ValueError) -> bool:
        message = str(exc)
        return any(
            token in message
            for token in (
                "Not enough braking buckets for estimation",
                "Not enough points for throttle/brake estimation",
                "No valid data points for throttle estimation",
                "Insufficient speed range",
            )
        )

    @staticmethod
    def _is_segment_data_insufficient(exc: ValueError) -> bool:
        return any(
            isinstance(arg, str) and "INVALID LAP" in arg
            for arg in exc.args
        )

    def _emit_player_lap_completed(
        self,
        last_lap: SegmentedLap,
        *,
        player: PlayerTelemetry,
        drivers: DriverInfo,
        last_lap_telemetry: PlayerTelemetryLap,
        session: Optional[TelemetrySession] = None,
    ) -> None:
        if self._track_info is None:
            raise RuntimeError("trackInfo not initialized while emitting player lap completion")
        if drivers is None:
            raise ValueError("Drivers index missing while emitting player lap completion")
        if not drivers:
            raise ValueError("Drivers index empty while emitting player lap completion")
        if not isinstance(last_lap_telemetry, PlayerTelemetryLap):
            raise TypeError(
                "Player previous lap telemetry must be PlayerTelemetryLap, "
                f"got {type(last_lap_telemetry).__name__}"
            )
        if not last_lap_telemetry.is_player:
            raise ValueError("Player lap telemetry flagged as non-player")
        if player is None:
            raise ValueError("Player telemetry missing while emitting player lap completion")
        if not isinstance(player, PlayerTelemetry):
            raise TypeError(f"Expected PlayerTelemetry for player, got {type(player).__name__}")
        if player.driver_id != last_lap_telemetry.driver_id:
            raise ValueError(
                "Player lap telemetry driver_id mismatch "
                f"(driver={player.driver_id}, lap={last_lap_telemetry.driver_id})"
            )

        for coach in self._coaches:
            coach.on_player_lap_completed(
                self._track_info,
                last_lap,
                player,
                drivers,
                last_lap_telemetry,
                session,
            )

    def _process_driver_data(self, driver_data: DriverTelemetry) -> None:
        if driver_data.is_player:
            if driver_data.car_name:
                self._current_player_car = driver_data.car_name

    def get_player_driver(self) -> Optional[DriverTelemetry]:
        drivers = self._latest_drivers_snapshot
        if not drivers:
            return None
        for d in drivers.values():
            if d.is_player:
                return d
        return None

    def get_session(self) -> Optional[TelemetrySession]:
        return self._data_access.get_session_info()

    def _is_player_telemetry_ready(self) -> bool:
        """Whether validated player telemetry is flowing (GameState.ACTIVE)."""
        return self._data_access.get_game_state() == GameState.ACTIVE

    def _is_session_ready(self) -> bool:
        return self._data_access.get_session_status().is_live



    def tick_with_driver_info(self, driver_info: DriverInfo, current_session: TelemetrySession) -> None:
        if driver_info is None:
            raise ValueError("driver_info is required")
        if not isinstance(driver_info, Mapping):
            raise TypeError("driver_info must be a mapping of driver telemetry")
        self._tick_with_drivers(driver_info, current_session=current_session)

    def tick(self, drivers_snapshot: DriverInfo, current_session: Optional[TelemetrySession] = None) -> None:
        if drivers_snapshot is None:
            raise ValueError("drivers_snapshot is required")
        if not isinstance(drivers_snapshot, Mapping):
            raise TypeError("drivers_snapshot must be a mapping of driver telemetry")
        self._tick_with_drivers(drivers_snapshot, current_session=current_session)

    def _tick_with_drivers(
        self, drivers: DriverInfo, current_session: Optional[TelemetrySession] = None
    ) -> None:
        if self._fatal_error_message:
            return

        self._latest_drivers_snapshot = drivers



        if not self._track_info:
            logger.debug("RE - Tick: Waiting for track info from connector")
            return

        if not drivers:
            return

        player_driver = None
        for d in drivers.values():
            if d.is_player:
                player_driver = d
                break

        if player_driver is None:
            logger.debug("RE - Tick: Player driver not resolved yet")
            return

        lap_snapshot = self._data_access.get_last_lap_data()
        player_current_lap = lap_snapshot.player_current_lap
        player_previous_lap = lap_snapshot.player_previous_lap

        if player_current_lap is not None and not isinstance(player_current_lap, PlayerTelemetryLap):
            raise TypeError(
                f"Expected PlayerTelemetryLap for player_current_lap, got {type(player_current_lap).__name__}"
            )
        if player_previous_lap is not None and not isinstance(player_previous_lap, PlayerTelemetryLap):
            raise TypeError(
                f"Expected PlayerTelemetryLap for player_previous_lap, got {type(player_previous_lap).__name__}"
            )

        if current_session is None:
            session = self.get_session()
        else:
            session = self._session_info_for_shutdown
            if session is None:
                session = self.get_session()
        if session is None:
            raise RuntimeError("TelemetrySession not initialized while ticking")

        self._on_ux_tick(
            self._track_info,
            session,
            drivers,
            player_driver,
            player_current_lap,
            player_previous_lap,
        )

    def _on_ux_tick(
        self,
        track_info: SegmentedTrack,
        session: TelemetrySession,
        drivers: DriverInfo,
        player_driver: PlayerTelemetry,
        player_current_lap: PlayerTelemetryLap,
        player_previous_lap: Optional[PlayerTelemetryLap],
    ) -> None:
        if track_info is None:
            return
        if session is None:
            return
        if not drivers:
            return
        if player_driver is None:
            return
        if player_current_lap is None:
            return
        if not isinstance(player_driver, PlayerTelemetry):
            return

        if not self._support_mode_manager.is_mode_set_by_player:
            last_lap = track_info.last_player_lap
            ref_lap = track_info.reference_lap
            self._support_mode_manager.maybe_auto_set_mode(
                session.status.session_type,
                last_lap.session_best_time if last_lap else None,
                ref_lap.session_best_time if ref_lap else None,
            )

        self._latest_ux_snapshot = UxSnapshot(
            track_info=track_info,
            session=session,
            drivers=drivers,
            player_driver=player_driver,
            player_current_lap=player_current_lap,
            player_previous_lap=player_previous_lap,
        )

    def on_fatal_error(self, error: Exception | str) -> None:
        if self._fatal_error_message:
            return
        self._fatal_error = error
        message = str(error) if error is not None else "unknown connector error"
        self._fatal_error_message = message
        if isinstance(error, BaseException):
            logger.error(
                "RE - Fatal connector error: %s. Initiating shutdown.",
                message,
                exc_info=(type(error), error, error.__traceback__),
            )
        else:
            logger.error(f"RE - Fatal connector error: {self._fatal_error_message}. Initiating shutdown.")
        try:
            self.shutdown()
        except Exception as e:
            logger.error(f"RE - Error during shutdown after fatal connector error: {e}", exc_info=True)

    def has_fatal_error(self) -> bool:
        return self._fatal_error_message is not None

    def fatal_error_message(self) -> Optional[str]:
        return self._fatal_error_message

    def fatal_error_exception(self) -> Optional[BaseException]:
        if isinstance(self._fatal_error, BaseException):
            return self._fatal_error
        return None

    def get_latest_ux_snapshot(self) -> Optional[UxSnapshot]:
        return self._latest_ux_snapshot

    def switch_support_mode(self) -> None:
        """Advance the engineer's support mode to the next one."""
        self._support_mode_manager.switch_mode()

    def close(self) -> None:
        """Release this engineer's threads; already-queued laps are persisted."""
        self._lap_worker.close()
        self._pit_planner.close()
        if self._player_stint_logger:
            self._player_stint_logger.close()

    def shutdown(self, session: Optional[TelemetrySession] = None) -> None:
        """Shutdown the race engineer and all connectors."""
        logger.info("RE - Shutting down race engineer...")

        # Drain the lap worker so in-flight laps are persisted and applied
        # before teardown.
        self.flush_pending_laps(timeout=10.0)
        self.close()

        session_to_end = session or self._session_info_for_shutdown

        if session_to_end and self._track_info and self._coaches:
            logger.info("Calling on_session_end for all coaches on shutdown")
            for coach in self._coaches:
                coach.on_session_end(session_to_end, self._track_info, None)

        if self.connector_manager:
            self.connector_manager.stop()
        self._voice_manager.shutdown()
        logger.info("RE - Race engineer shutdown complete")

    def _extract_compound_from_wheel_compounds(
        self,
        wheel_compounds: Optional[List[object]],
        *,
        context: str,
    ) -> str:
        if not wheel_compounds:
            raise ValueError(f"{context} has no wheel compound data")
        if len(wheel_compounds) != 4:
            raise ValueError(f"{context} wheel compound data expected 4 entries, got {len(wheel_compounds)}")

        compounds = []
        for wheel in wheel_compounds:
            compound = getattr(wheel, "tyre_compound", None)
            if not compound:
                raise ValueError(f"{context} has wheel compound without tyre_compound")
            compounds.append(compound)

        compound_map = {
            "fl": compounds[0],
            "fr": compounds[1],
            "rl": compounds[2],
            "rr": compounds[3],
        }
        return json.dumps(compound_map, sort_keys=True)

    def _extract_compound_from_lap(self, lap: TelemetryLap) -> str:
        if not lap.frames:
            raise ValueError(f"Lap {lap.lap_number} has no frames for tyre compound extraction")
        first_frame = lap.frames[0]
        wheel_compounds = getattr(first_frame, "wheel_compounds", None)
        return self._extract_compound_from_wheel_compounds(
            wheel_compounds,
            context=f"Lap {lap.lap_number}",
        )

    def _compute_bucket_key(
        self,
        car_name: Optional[str],
        tyre_compound: str,
        session: TelemetrySession,
    ) -> Optional[LapBucketKey]:
        if not self._track_info:
            return None
        if session.track_wetness_bucket is None:
            raise ValueError("Track wetness bucket missing while computing bucket key")
        if session.track_temp_bucket is None:
            raise ValueError("Track temperature bucket missing while computing bucket key")
        if not tyre_compound:
            raise ValueError("Tyre compound missing while computing bucket key")
        resolved_car = car_name or self._current_player_car
        if not resolved_car:
            raise ValueError("Player car missing while computing bucket key")
        return LapBucketKey(
            simulator=session.simulator_name,
            track=session.track_name,
            layout_length_m=session.track_length_meters,
            car=resolved_car,
            wetness_bucket=session.track_wetness_bucket,
            temperature_bucket=session.track_temp_bucket,
            tyre_compound=tyre_compound,
        )

    def _segmented_reference(
        self, snapshot: Optional[LapBucketSnapshot], key: LapBucketKey
    ) -> Optional["SegmentedLap"]:
        if not snapshot:
            return None
        return self._build_segmented_from_laps(snapshot.top_laps, key.layout_length_m, key.tyre_compound)

    def _build_segmented_from_laps(
        self,
        laps: List[TelemetryLap | PlayerTelemetryLap],
        layout_length: float,
        tyre_compound: str,
    ) -> Optional["SegmentedLap"]:
        if not laps:
            return None

        # Force use of only the single fastest lap (top_n=1) to avoid averaging artifacts
        target_laps = laps[:1]

        if not tyre_compound:
            raise ValueError("tyre_compound is required to build segmented lap")
        segmented = SegmentedLap(layout_length, tyre_compound=tyre_compound)
        for lap in target_laps:
            try:
                segmented.put_data(lap)
            except ValueError as exc:
                if self._is_input_estimation_insufficient(exc):
                    logger.warning(
                        "Skipping segmented lap build due to insufficient input data: %s",
                        exc,
                    )
                    return None
                raise
        return segmented

    def _store_compound_laps(
        self,
        compound: str,
        reference: Optional[SegmentedLap],
    ) -> None:
        if not compound:
            raise ValueError("compound is required to store laps")
        if reference:
            self._reference_laps_by_compound[compound] = reference
        else:
            self._reference_laps_by_compound.pop(compound, None)
        self._apply_compound_view(compound)

    def _apply_compound_view(self, compound: str) -> None:
        if not self._track_info:
            return
        if self._current_compound != compound:
            return
        reference = self._reference_laps_by_compound.get(compound)
        self._track_info.reference_lap = reference

    def _clear_compound_laps(self, compound: str) -> None:
        self._store_compound_laps(compound, None)

    def _update_track_info_for_compound(self, compound: str, session: TelemetrySession) -> None:
        if not compound:
            raise ValueError("tyre compound is required for track info update")
        if self._track_info is None:
            raise RuntimeError("trackInfo not initialized while updating compound")
        if not self._current_player_car:
            raise RuntimeError("player car not initialized while updating compound")
        self._current_compound = compound
        self._load_bucket_context(car_name=self._current_player_car, tyre_compound=compound, session=session)
        self._apply_compound_view(compound)

    def _load_bucket_context(
        self,
        car_name: Optional[str],
        tyre_compound: Optional[str] = None,
        session: TelemetrySession = None,
    ) -> None:
        if not session:
            raise ValueError("session is required for _load_bucket_context")
        if not tyre_compound:
            raise ValueError("tyre_compound is required for _load_bucket_context")
        if not car_name and not self._current_player_car:
            self._requested_bucket_key = None
            self._clear_compound_laps(tyre_compound)
            return
        key = self._compute_bucket_key(car_name, tyre_compound, session)
        if not key or key == self._requested_bucket_key:
            return
        # The DB read runs on the lap worker; until it lands, no reference is
        # shown rather than one for a different car or conditions.
        self._requested_bucket_key = key
        self._clear_compound_laps(tyre_compound)
        self._lap_worker.submit(BucketReferenceLoad(key))
