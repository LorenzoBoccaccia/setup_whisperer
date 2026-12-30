# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

import ctypes

from models.core import GameState
import mmap
import math
import logging
import time
from typing import Optional, TypedDict
from uuid import NAMESPACE_DNS, UUID, uuid5

from game_monitor.connectors.tracking_connector import TrackingConnector
from storage.lap_recordings import LapRecordings
from voice.voice_client import VoiceClient
from game_monitor.connectors.assetto_corsa.car_class_mapping import get_car_info
from game_monitor.connectors.assetto_corsa.csp_conditions import CspConditions
from game_monitor.connectors.assetto_corsa.remote_telemetry import ACRemoteTelemetryClient
from game_monitor.connectors.assetto_corsa.tyre_temps import read_tyre_temps
from game_monitor.connectors.shared_memory import PublishedPage
from models.session import (
    RaceType,
    SessionDriverEntry,
    SessionFlag,
    SessionObservation,
    SessionRunState,
    SessionType,
    TelemetrySession,
)
from models.core.aero_stall_source import AeroStallFromLoads
from models.core.game_quirks import (
    DRIVER_AID_FLAGS_UNAVAILABLE,
    TYRE_SURFACE_TEMPS_UNAVAILABLE,
    CapabilityLatch,
    GameQuirk,
)
from models.telemetry import (
    DriverTelemetry,
    PlayerTelemetry,
    WheelCompoundData,
    WheelData,
)
from models.telemetry.car_axes import angle_off_nose, axis_angle_off_nose
from models.telemetry.kunos import clutch_from_kunos, describes_a_car, gear_from_kunos
from game_monitor.events.buckets import bucket_temperature, bucket_wetness
from .memory_layout import (
    ACPhysics,
    ACGraphics,
    ACStatic,
    SmShared,
    AcStatus,
    AcSessionType,
    AcFlagType
)
from utils.update_rates import TRACKING_LOOP_INTERVAL_S
from utils.constants import SEGMENT_LENGTH_M

logger = logging.getLogger(__name__)

PSI_TO_KPA = 6.894757
RAD_PER_REV = 2.0 * math.pi
HEADING_X_SIGN = -1.0
MIN_SESSION_TOTAL_SECONDS = 300.0


def _ctypes_to_builtin(value):
    """Convert ctypes structs/arrays into serializable Python builtins for logging."""
    import ctypes as _ctypes  # local import to avoid polluting module namespace

    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, bytes):
        try:
            return value.decode("utf-8", errors="ignore").rstrip("\x00")
        except Exception:
            return value
    if isinstance(value, _ctypes.Array):
        try:
            return value.value
        except Exception:
            return [_ctypes_to_builtin(v) for v in value]
    if hasattr(value, "_fields_"):
        return {name: _ctypes_to_builtin(getattr(value, name)) for name, _ in value._fields_}
    return value


class AssettoCorsa:
    PROCESS_NAME = "acs.exe"
    STEAM_INSTALL_DIR = "assettocorsa"
    PHYSICS_MAP = "acpmf_physics"
    GRAPHICS_MAP = "acpmf_graphics"
    STATIC_MAP = "acpmf_static"
    SECOND_MONITOR_MAP = "acpmf_secondMonitor"


class ACRawReadings(TypedDict):
    """Raw data extracted from AC shared memory (validation happens later)."""
    speed_kph: float
    road_temp: float
    air_temp: float
    heading: float
    fuel_liters: float

    session_type_id: int
    status_id: int
    session_time_left: float
    distance_traveled: float
    normalized_car_position: float
    completed_laps: int
    total_laps: int
    race_position: int
    current_time_ms: int
    last_time_ms: int
    car_coordinates: list[float]
    is_in_pit: bool
    is_in_pit_lane: bool
    flag_id: int

    track_spline_length: float
    track_name: str
    track_config: str
    car_model: str


# AC has no wetness channel; only CSP (via Setup Whisperer's CSP app) relays it. Without
# the app live, a dry reading is not a weather judgement.
AC_NO_WETNESS = GameQuirk(
    code="no-wetness-signal",
    description=(
        "Was not publishing track wetness (that needs Custom Shaders Patch and "
        "Setup Whisperer's CSP app), so this lap records a dry track whatever the "
        "weather actually was."
    ),
)


class AssettoCorsaConnector(TrackingConnector):
    GAME_NAME = "Assetto Corsa"
    AERO_STALL_SOURCE = AeroStallFromLoads(load_name="tyre load", whole_contact_force=True)

    # Pre-flight validation gate (TrackingConnector._preflight_check). SecondMonitor
    # is declared dynamically once opponents are observed, since it is optional.
    _required_validations = {
        "shared_memory": {PlayerTelemetry, WheelCompoundData, WheelData},
    }

    def __init__(
        self,
        voice_client: VoiceClient,
        poll_interval_seconds: float = TRACKING_LOOP_INTERVAL_S,
        lap_recordings: Optional[LapRecordings] = None,
    ):
        super().__init__(voice_client, poll_interval_seconds, lap_recordings)
        self._physics_map = None
        self._graphics_map = None
        self._static_map = None
        self._second_monitor = PublishedPage(AssettoCorsa.SECOND_MONITOR_MAP, SmShared)
        self._csp_conditions = CspConditions()
        self._last_lap_number = 0
        self._second_monitor_last_lap: dict[str, int] = {}
        self._second_monitor_prev: dict[str, tuple[float, float, float, float, float, float]] = {}
        self._leader_lap: int | None = None
        self._session_elapsed_time: float = 0.0
        self._last_update_time: Optional[float] = None
        self._initial_session_total_time: Optional[float] = None
        self._current_tyre_age_laps: float = 0.0
        # tyreTempI/M/O may be unwritten (zeroed) depending on the build; latch
        # from readings rather than assuming.
        self._surface_temps = CapabilityLatch()
        # Live ABS/TC booleans only exist on the UDP feed; latch whether it was seen.
        self._aid_flags = CapabilityLatch()
        self._last_tyre_wear: list[float] = [0.0] * 4
        self._last_distance_traveled: float = 0.0
        self._second_monitor_start_logged = False
        self._pending_session: Optional[TelemetrySession] = None
        self._last_player_compound: Optional[str] = None
        self._class_uuid_cache: dict[str, UUID] = {}
        self._car_info_cache: dict[str, tuple[str, str]] = {}
        self._wheel_compound_cache: dict[str, list[WheelCompoundData]] = {}
        self._roster_cache: Optional[list[SessionDriverEntry]] = None
        self._roster_basis: Optional[tuple] = None
        self._last_tyres_out: int = 0
        self._last_player_lap_distance: Optional[float] = None
        self._last_player_lap_progress: Optional[float] = None
        self._last_player_lap_number: Optional[int] = None
        self._last_player_completed_laps: Optional[int] = None
        self._last_player_raw_time_ms: Optional[int] = None
        self._last_player_adjusted_time_ms: Optional[int] = None
        self._player_lap_max_raw_time_ms: Optional[int] = None
        self._player_time_offset_ms: Optional[int] = None
        self._player_time_offset_lap_number: Optional[int] = None
        self._under_way_latched = False
        self._session_time_left_at_entry: Optional[float] = None
        # Session key the tracking fields above belong to (see _track_session_scope).
        self._tracked_session_key: Optional[str] = None
        self._last_player_raw_readings: Optional[ACRawReadings] = None
        self._remote_telemetry: Optional[ACRemoteTelemetryClient] = None
        self._invalid_track_length_logged = False

    def game_quirks(self) -> tuple:
        quirks = list(self.STATIC_QUIRKS)
        if self._csp_conditions.known_absent:
            quirks.append(AC_NO_WETNESS)
        if self._surface_temps.known_absent:
            quirks.append(TYRE_SURFACE_TEMPS_UNAVAILABLE)
        if self._aid_flags.known_absent:
            quirks.append(DRIVER_AID_FLAGS_UNAVAILABLE)
        return tuple(quirks)

    def _get_car_info_cached(self, car_model: str) -> tuple[str, str]:
        """Memoized get_car_info so each car model resolves once, not per frame."""
        info = self._car_info_cache.get(car_model)
        if info is None:
            info = get_car_info(car_model)
            self._car_info_cache[car_model] = info
        return info

    def _get_class_uuid(self, car_model: str) -> UUID:
        cached = self._class_uuid_cache.get(car_model)
        if cached is not None:
            return cached
        _, class_label = self._get_car_info_cached(car_model)
        class_uuid = uuid5(NAMESPACE_DNS, f"ac_class_{class_label}")
        self._class_uuid_cache[car_model] = class_uuid
        return class_uuid

    def _get_wheel_compounds(self, tyre_compound: str) -> list[WheelCompoundData]:
        cached = self._wheel_compound_cache.get(tyre_compound)
        if cached is not None:
            return cached
        wheel_compounds = [
            WheelCompoundData(index=i, tyre_compound=tyre_compound) for i in range(4)
        ]
        self._wheel_compound_cache[tyre_compound] = wheel_compounds
        return wheel_compounds

    def _build_driver_roster(self, static: ACStatic, shared: Optional[SmShared]) -> list[SessionDriverEntry] | None:
        if shared is None:
            return None
        num = max(0, min(shared.numVehicles, 64))
        if num == 0:
            return None
        focus_index = int(shared.focusVehicle)
        player_name = self._normalize_ac_string(static.playerName)
        # Rebuild only when connected-car set, names or focus change.
        basis = (
            focus_index,
            player_name,
            tuple(
                (idx, shared.vehicleInfo[idx].carId, shared.vehicleInfo[idx].driverName, shared.vehicleInfo[idx].carModel)
                for idx in range(num)
                if shared.vehicleInfo[idx].carId >= 0 and shared.vehicleInfo[idx].isConnected != 0
            ),
        )
        if self._roster_cache is not None and self._roster_basis == basis:
            return self._roster_cache
        entries: list[SessionDriverEntry] = []
        if focus_index >= 0 and focus_index < num and not player_name:
            raise ValueError("AC connector: playerName missing for roster")
        for idx in range(num):
            car = shared.vehicleInfo[idx]
            if car.carId < 0 or car.isConnected == 0:
                continue
            driver_name_raw = self._normalize_ac_string(car.driverName)
            car_model = self._normalize_ac_string(car.carModel)
            if not driver_name_raw:
                raise ValueError(f"AC connector: driverName missing for roster index={idx}")
            if not car_model:
                raise ValueError(f"AC connector: carModel missing for roster index={idx}")
            is_player = idx == focus_index
            driver_name = player_name if is_player else driver_name_raw
            car_name, class_label = self._get_car_info_cached(car_model)
            race_position = int(car.carRealTimeLeaderboardPosition)
            if race_position <= 0:
                race_position = int(car.carLeaderboardPosition)
            if race_position <= 0:
                raise ValueError(
                    f"AC connector: invalid race position for roster index={idx} carId={car.carId}"
                )
            entries.append(
                SessionDriverEntry(
                    driver_id="player" if is_player else str(car.carId),
                    driver_name=driver_name,
                    car_name=car_name,
                    class_uuid=self._get_class_uuid(car_model),
                    class_label=class_label,
                    race_position=race_position,
                    is_player=is_player,
                )
            )
        self._roster_basis = basis
        self._roster_cache = entries
        return entries

    @staticmethod
    def _parse_status(status_value: int) -> Optional[AcStatus]:
        """Parse the raw graphics status; None when the value is not a known status."""
        try:
            return AcStatus(status_value)
        except ValueError:
            return None

    def _check_readiness(self, graphics: ACGraphics, static: ACStatic, _physics: ACPhysics, shared: Optional[SmShared]) -> tuple[bool, str]:
        """Check if all required data is available for telemetry ingestion."""
        status = self._parse_status(graphics.status)
        if status is None:
            return False, f"status invalid: {graphics.status}"
        if status == AcStatus.AC_OFF:
            # OFF while loading a session or after exit; other fields hold leftovers.
            return False, "no session running"
        if status == AcStatus.AC_REPLAY:
            # Replay is a normal environmental condition: hold IDLE until it ends.
            return False, "replay active"

        tyre_compound = str(graphics.tyreCompound).strip()
        if not tyre_compound:
            return False, "tyreCompound empty"

        track_name = str(static.track).strip()
        if not track_name:
            return False, "track name empty"

        car_model = self._resolve_player_car_model(static, shared, require=False)
        if not car_model:
            return False, "carModel empty"

        if static.trackSPlineLength <= 0:
            return False, f"trackSPlineLength invalid: {static.trackSPlineLength}"

        return True, "all signals valid"

    @staticmethod
    def _normalize_ac_string(value: bytes | str) -> str:
        if isinstance(value, bytes):
            value = value.decode(errors="ignore")
        return str(value).rstrip("\x00").strip()

    def _read_second_monitor_player_car_model(self, shared: Optional[SmShared]) -> Optional[str]:
        if shared is None:
            return None
        focus_idx = int(shared.focusVehicle)
        max_idx = len(shared.vehicleInfo)
        if focus_idx < 0 or focus_idx >= max_idx:
            raise ValueError(f"SecondMonitor focusVehicle out of range: {focus_idx}/{max_idx}")
        car = shared.vehicleInfo[focus_idx]
        if car.carId < 0 or car.isConnected == 0:
            return None
        car_model = self._normalize_ac_string(car.carModel)
        if not car_model or car_model == "0":
            return None
        return car_model

    def _resolve_player_car_model(self, static: ACStatic, shared: Optional[SmShared], *, require: bool) -> Optional[str]:
        static_model = self._normalize_ac_string(static.carModel)
        if static_model and static_model != "0":
            return static_model
        sm_model = self._read_second_monitor_player_car_model(shared)
        if sm_model:
            return sm_model
        if require:
            raise ValueError("AC connector missing player car_model from static and SecondMonitor")
        return None

    def start(self) -> None:
        logger.info("AC Connector: Opening shared memory maps")
        self._physics_map = mmap.mmap(-1, ctypes.sizeof(ACPhysics), AssettoCorsa.PHYSICS_MAP)
        self._graphics_map = mmap.mmap(-1, ctypes.sizeof(ACGraphics), AssettoCorsa.GRAPHICS_MAP)
        self._static_map = mmap.mmap(-1, ctypes.sizeof(ACStatic), AssettoCorsa.STATIC_MAP)
        self._remote_telemetry = ACRemoteTelemetryClient()
        logger.info("AC Connector: Maps opened successfully")
        self.transition_to_game_state(GameState.IDLE, "maps opened")
        super().start()

    def stop(self) -> None:
        logger.info("AC Connector: Stopping and closing maps...")
        # Stop the poll thread first (sets the stop event and joins); only then
        # is it safe to close the maps it reads from.
        super().stop()
        self._close_maps()
        if self._remote_telemetry is not None:
            self._remote_telemetry.close()
            self._remote_telemetry = None
        self.transition_to_game_state(GameState.DISCONNECTED, "stop")
        logger.info("AC Connector: Stopped successfully")

    def _close_maps(self):
        # The poll thread is joined before this is called, so no reads are in
        # flight; a close failure here is a real bug and must crash loudly.
        for m in [self._physics_map, self._graphics_map, self._static_map]:
            if m:
                m.close()
        self._second_monitor.close()
        self._csp_conditions.close()
        self._physics_map = None
        self._graphics_map = None
        self._static_map = None

    def _read_shared_memory(self) -> tuple[ACGraphics, ACStatic, ACPhysics]:
        graphics = ACGraphics.from_buffer_copy(self._graphics_map)
        static = ACStatic.from_buffer_copy(self._static_map)
        physics = ACPhysics.from_buffer_copy(self._physics_map)
        return graphics, static, physics

    def _read_second_monitor_shared(self) -> Optional[SmShared]:
        """Copy the SecondMonitor page once per tick; None while the plugin is not publishing."""
        shared = self._second_monitor.read()
        if shared is None:
            logger.warning(
                "AC Connector: SecondMonitor is not publishing - opponents "
                "will not be visible. Enable the SecondMonitor app in AC, and "
                "check Documents/Assetto Corsa/logs/log.txt for "
                "'ERROR LOADING MODULE' against apps/python/SecondMonitor."
            )
        return shared

    def _log_readiness_frame(self, physics: ACPhysics, graphics: ACGraphics, static: ACStatic) -> None:
        vel_x = float(physics.velocity[0])
        vel_z = float(physics.velocity[2])
        vel_mag = math.hypot(vel_x, vel_z)
        world_vel_norm = None if vel_mag == 0.0 else (vel_x / vel_mag, vel_z / vel_mag)
        raw_dump = {
            "physics": _ctypes_to_builtin(physics),
            "graphics": _ctypes_to_builtin(graphics),
            "static": _ctypes_to_builtin(static),
        }
        logger.info(
            "AC Connector: Readiness vectors world_vel_norm=%s world_vel=(%.3f, %.3f) vel_mag=%.3f",
            world_vel_norm,
            vel_x,
            vel_z,
            vel_mag,
        )
        logger.info("AC Connector: Readiness telemetry frame: %s", raw_dump)

    def _advance_connection_state(self, graphics: ACGraphics, static: ACStatic, physics: ACPhysics, shared: Optional[SmShared]) -> GameState | None:
        state = self.get_game_state()
        if state == GameState.DISCONNECTED:
            logger.info(
                "AC Connector: Transitioning DISCONNECTED->IDLE. Graphics status=%s, Static track=%s carModel=%s playerName=%s",
                graphics.status,
                str(static.track).strip() if static.track else None,
                str(static.carModel).strip() if static.carModel else None,
                str(static.playerName).strip() if static.playerName else None,
            )
            self.transition_to_game_state(GameState.IDLE, "maps available")
            return None

        if state == GameState.IDLE:
            is_ready, reason = self._check_readiness(graphics, static, physics, shared)
            if is_ready:
                self._log_readiness_frame(physics, graphics, static)
                logger.info(
                    "AC Connector: Transitioning IDLE->LOADED. Track=%s-%s carModel=%s playerName=%s tyreCompound=%s",
                    str(static.track).strip() if static.track else None,
                    str(static.trackConfiguration).strip() if static.trackConfiguration else None,
                    str(static.carModel).strip() if static.carModel else None,
                    str(static.playerName).strip() if static.playerName else None,
                    str(graphics.tyreCompound).strip() if graphics.tyreCompound else None,
                )
                self.transition_to_game_state(GameState.LOADED, "all readiness signals valid")
                return None
            else:
                logger.debug("AC Connector: Not ready yet: %s", reason)
                return None
        return state

    def _resolve_status(self, graphics: ACGraphics, state: GameState) -> AcStatus | None:
        status = self._parse_status(graphics.status)
        if status is None:
            self.transition_to_game_state(GameState.DISCONNECTED, "status invalid")
            return None

        if status == AcStatus.AC_OFF and state != GameState.IDLE:
            self.transition_to_game_state(GameState.DISCONNECTED, "session off")
            return None

        return status

    def _sync_state_with_status(self, state: GameState, status: AcStatus) -> GameState | None:
        if state == GameState.LOADED:
            if status == AcStatus.AC_PAUSE:
                # Fast-path to ACTIVE only if a session was already emitted.
                if self._session_manager.get_current_session() is not None:
                    self.transition_to_game_state(GameState.ACTIVE, "session paused before first telemetry")
                    state = self.get_game_state()
            elif status == AcStatus.AC_REPLAY:
                # Replay is normal, not a disconnect: hold IDLE until it ends.
                self.transition_to_game_state(GameState.IDLE, "replay active")
                return None
            elif status != AcStatus.AC_LIVE:
                self.transition_to_game_state(GameState.DISCONNECTED, f"unexpected status {status.value}")
                return None

        return state

    def _build_raw_readings(self, physics: ACPhysics, graphics: ACGraphics, static: ACStatic, shared: Optional[SmShared]) -> ACRawReadings:
        return {
            "speed_kph": float(physics.speedKmh),
            "road_temp": float(physics.roadTemp),
            "air_temp": float(physics.airTemp),
            "heading": float(physics.heading),
            "fuel_liters": float(physics.fuel),
            "session_type_id": int(graphics.session),
            "status_id": int(graphics.status),
            "session_time_left": float(graphics.sessionTimeLeft) / 1000.0,
            "distance_traveled": float(graphics.distanceTraveled),
            "normalized_car_position": float(graphics.normalizedCarPosition),
            "completed_laps": int(graphics.completedLaps),
            "total_laps": int(graphics.numberOfLaps),
            "race_position": int(graphics.position),
            "current_time_ms": int(graphics.iCurrentTime),
            "last_time_ms": int(graphics.iLastTime),
            "car_coordinates": [
                float(graphics.carCoordinates[0]),
                float(graphics.carCoordinates[1]),
                float(graphics.carCoordinates[2]),
            ],
            "is_in_pit": bool(graphics.isInPit),
            "is_in_pit_lane": bool(graphics.isInPitLane),
            "flag_id": int(graphics.flag),
            "track_spline_length": float(static.trackSPlineLength),
            "track_name": str(static.track),
            "track_config": str(static.trackConfiguration),
            "car_model": self._resolve_player_car_model(static, shared, require=True),
        }

    def _update_session_timer(self, status_id: int) -> float:
        now = time.perf_counter()
        if self._last_update_time is not None:
            if status_id == AcStatus.AC_LIVE:
                dt = now - self._last_update_time
                self._session_elapsed_time += dt
        self._last_update_time = now
        return now

    def _infer_under_way(self, raw: ACRawReadings) -> bool:
        """Infer whether the session is under way: AC only publishes OFF/REPLAY/LIVE/PAUSE.

        Latched monotone: one true pins RUNNING, so stationary stops do not re-announce.
        Other sims publish a real signal and must not copy this heuristic.
        """
        if self._under_way_latched:
            return True
        session_time_left = raw["session_time_left"]
        started_counting_down = (
            self._session_time_left_at_entry is not None
            and math.isfinite(session_time_left)
            and session_time_left < self._session_time_left_at_entry - 1.0
        )
        under_way = (
            raw["completed_laps"] > 0
            or started_counting_down
            or raw["speed_kph"] > 0.0
        )
        if under_way:
            self._under_way_latched = True
        elif self._session_time_left_at_entry is None and math.isfinite(session_time_left):
            self._session_time_left_at_entry = session_time_left
        return under_way

    def _map_run_state(self, raw: ACRawReadings) -> Optional[SessionRunState]:
        """AcStatus + the checkered flag -> whether the session is under way."""
        status = AcStatus(raw["status_id"])
        if status == AcStatus.AC_PAUSE:
            # HOLD: a pause carries no lifecycle information.
            return None
        if raw["flag_id"] == AcFlagType.AC_CHECKERED_FLAG:
            return SessionRunState.FINISHED
        return (
            SessionRunState.RUNNING
            if self._infer_under_way(raw)
            else SessionRunState.NOT_STARTED
        )

    @staticmethod
    def _map_flag(raw: ACRawReadings) -> SessionFlag:
        """graphics.flag + AcStatus -> flag shown, independent of the stage."""
        if AcStatus(raw["status_id"]) == AcStatus.AC_PAUSE:
            return SessionFlag.PAUSED
        if raw["flag_id"] == AcFlagType.AC_YELLOW_FLAG:
            return SessionFlag.YELLOW
        if AcStatus(raw["status_id"]) == AcStatus.AC_LIVE:
            return SessionFlag.GREEN
        return SessionFlag.NONE

    def _compute_player_lap_timing(
        self,
        raw: ACRawReadings,
        track_length: float,
        lap_progress: float,
        lap_distance: float,
        lap_number: int,
    ) -> tuple[int, int]:
        prev_lap_number = self._last_player_lap_number
        prev_distance = self._last_player_lap_distance
        prev_progress = self._last_player_lap_progress
        prev_time_ms = self._last_player_raw_time_ms
        prev_adjusted_ms = self._last_player_adjusted_time_ms
        prev_completed_laps = self._last_player_completed_laps
        lap_changed = prev_lap_number is not None and lap_number != prev_lap_number
        if lap_changed:
            self._player_lap_max_raw_time_ms = None
            self._player_time_offset_ms = 0
            self._player_time_offset_lap_number = lap_number
            self._last_player_adjusted_time_ms = None
            prev_time_ms = None
            prev_adjusted_ms = None
        if self._player_time_offset_lap_number is None:
            self._player_time_offset_ms = 0
            self._player_time_offset_lap_number = lap_number
        elif lap_number != self._player_time_offset_lap_number:
            self._player_time_offset_ms = 0
            self._player_time_offset_lap_number = lap_number
            self._last_player_adjusted_time_ms = None
            prev_time_ms = None
            prev_adjusted_ms = None
        raw_time_ms = raw["current_time_ms"]
        if (
            prev_lap_number is not None
            and prev_distance is not None
            and prev_lap_number == lap_number
        ):
            distance_drop = prev_distance - lap_distance
            if distance_drop > track_length * 0.5:
                logger.warning(
                    "AC connector: lap distance wrap with same lap_number. "
                    "track_length=%.3fm prev_lap=%s cur_lap=%s prev_dist=%.3fm cur_dist=%.3fm "
                    "prev_prog=%.6f cur_prog=%.6f prev_time_ms=%s cur_time_ms=%s "
                    "prev_completed=%s cur_completed=%s raw_norm_pos=%.6f raw_distance_traveled=%.3f fuel_liters=%.3f",
                    track_length,
                    prev_lap_number,
                    lap_number,
                    prev_distance,
                    lap_distance,
                    prev_progress if prev_progress is not None else float("nan"),
                    lap_progress,
                    prev_time_ms,
                    raw_time_ms,
                    prev_completed_laps,
                    raw["completed_laps"],
                    raw["normalized_car_position"],
                    raw["distance_traveled"],
                    raw["fuel_liters"],
                )
        lap_max_raw = self._player_lap_max_raw_time_ms
        if lap_max_raw is None:
            lap_max_raw = raw_time_ms
        if prev_time_ms is not None and raw_time_ms < prev_time_ms:
            prev_lap_max = lap_max_raw
            offset_ms = self._player_time_offset_ms or 0
            offset_ms += prev_lap_max
            self._player_time_offset_ms = offset_ms
            self._player_time_offset_lap_number = lap_number
            logger.info(
                "AC connector: lap time regressed with same lap_number. "
                "prev_time_ms=%s cur_time_ms=%s lap=%s raw_max_ms=%s offset_ms=%s "
                "prev_dist=%.3fm cur_dist=%.3fm prev_prog=%.6f cur_prog=%.6f "
                "prev_completed=%s cur_completed=%s",
                prev_time_ms,
                raw_time_ms,
                lap_number,
                prev_lap_max,
                offset_ms,
                prev_distance if prev_distance is not None else float("nan"),
                lap_distance,
                prev_progress if prev_progress is not None else float("nan"),
                lap_progress,
                prev_completed_laps,
                raw["completed_laps"],
            )
            lap_max_raw = raw_time_ms
        if raw_time_ms > lap_max_raw:
            lap_max_raw = raw_time_ms
        self._player_lap_max_raw_time_ms = lap_max_raw
        offset_ms = self._player_time_offset_ms or 0
        adjusted_time_ms = raw_time_ms + offset_ms
        if prev_adjusted_ms is not None and adjusted_time_ms < prev_adjusted_ms:
            raise ValueError(
                "AC connector: adjusted lap time regressed. "
                f"prev_adjusted_ms={prev_adjusted_ms} cur_adjusted_ms={adjusted_time_ms} "
                f"prev_raw_ms={prev_time_ms} cur_raw_ms={raw_time_ms} "
                f"offset_ms={offset_ms} lap={lap_number}"
            )
        self._last_player_adjusted_time_ms = adjusted_time_ms
        return raw_time_ms, adjusted_time_ms

    @staticmethod
    def _suspension_compression_mm(raw_travel_m: float) -> float:
        return raw_travel_m * 1000.0

    def _build_player_telemetry(
        self,
        raw: ACRawReadings,
        physics: ACPhysics,
        static: ACStatic,
        graphics: ACGraphics,
        lap_progress: float,
        lap_distance: float,
        lap_number: int,
        adjusted_time_ms: int,
        session_time_s: float,
        session_time_remaining_s: float | None,
        in_pit_now: bool,
        out_track_limit: bool,
    ) -> PlayerTelemetry:
        tyre_compound = str(graphics.tyreCompound).strip()
        if not tyre_compound:
            raise ValueError("AC connector: tyre_compound is empty")
        self._last_player_compound = tyre_compound
        wheel_compounds = self._get_wheel_compounds(tyre_compound)
        pos_x = raw["car_coordinates"][0]
        pos_y = raw["car_coordinates"][1]
        pos_z = raw["car_coordinates"][2]
        vel_x = float(physics.velocity[0])
        vel_y = float(physics.velocity[1])
        vel_z = float(physics.velocity[2])
        speed_world = math.hypot(vel_x, vel_z)

        # Car forward direction in the same world XZ frame as velocity_x/velocity_z:
        # forward = (sin(theta), cos(theta)) with theta = heading * HEADING_X_SIGN.
        heading_angle = float(physics.heading) * HEADING_X_SIGN
        heading_x = math.sin(heading_angle)
        heading_z = math.cos(heading_angle)

        # The contact heading lies along the tyre without saying which way
        # round, so only the line it lies on is the wheel's.
        steer_angles = [
            axis_angle_off_nose(
                heading_x, heading_z, physics.tyreContactHeading[i].x, physics.tyreContactHeading[i].z
            )
            for i in range(4)
        ]
        if speed_world < 0.1:
            slip_angles = [0.0] * 4
            slip_ratios = [0.0] * 4
        else:
            # An estimate: where the car is going against where each wheel
            # points, from the car's velocity rather than each axle's.
            travel = angle_off_nose(heading_x, heading_z, vel_x, vel_z)
            slip_angles = [math.remainder(travel - steer, math.tau) for steer in steer_angles]
            slip_ratios = [float(physics.wheelSlip[i]) for i in range(4)]

        car_name, class_label = self._get_car_info_cached(raw["car_model"])

        aid_flags = (
            self._remote_telemetry.poll_aid_flags(time.perf_counter())
            if self._remote_telemetry is not None
            else None
        )

        player_name = self._normalize_ac_string(static.playerName)
        if not player_name:
            raise ValueError("AC connector: playerName is empty in ACStatic")

        wheel_temps = read_tyre_temps(physics, self._surface_temps)
        self._aid_flags.observe(aid_flags is not None)

        wheels = [
            WheelData(
                index=i,
                tyre_overall_temp_celsius=float(physics.tyreCoreTemperature[i]),
                brake_temp_celsius=float(physics.brakeTemp[i]),
                tyre_pressure_kpa=float(physics.wheelsPressure[i]) * PSI_TO_KPA,
                suspension_travel_mm=self._suspension_compression_mm(
                    raw_travel_m=float(physics.suspensionTravel[i]),
                ),
                rps=abs(float(physics.wheelAngularSpeed[i]) / RAD_PER_REV),
                slip_ratio=slip_ratios[i],
                slip_angle_rad=slip_angles[i],
                tyre_temp_inner_celsius=wheel_temps[i].inner,
                tyre_temp_middle_celsius=wheel_temps[i].middle,
                tyre_temp_outer_celsius=wheel_temps[i].outer,
                tyre_temp_core_celsius=wheel_temps[i].core,
                steer_angle_rad=steer_angles[i],
                load_n=float(physics.wheelLoad[i]),
            ) for i in range(4)
        ]

        player_telemetry = PlayerTelemetry(
            driver_id="player",
            driver_name=player_name,
            is_player=True,
            car_name=car_name,
            class_uuid=self._get_class_uuid(raw["car_model"]),
            class_label=class_label,
            position_x=pos_x,
            position_y=pos_y,
            position_z=pos_z,
            speed_kph=raw["speed_kph"],
            lap_progress=lap_progress,
            lap_distance_meters=lap_distance,
            lap_number=lap_number,
            is_valid_lap=(not out_track_limit)  ,
            is_in_pit=in_pit_now,
            time_from_lap_start_ms=float(adjusted_time_ms),
            session_time_s=session_time_s,
            session_time_remaining_s=session_time_remaining_s,
            velocity_x=vel_x,
            velocity_y=vel_y,
            velocity_z=vel_z,
            fuel_liters=physics.fuel,
            fuel_capacity_liters=static.maxFuel,
            race_position=raw["race_position"],
            current_tyre_age_laps=self._current_tyre_age_laps,
            out_track_limit=out_track_limit,
            wheel_compounds=wheel_compounds,
            throttle=float(physics.gas),
            brake=float(physics.brake),
            # Live intervention flags come from the UDP stream (None until it is up).
            abs_active=None if aid_flags is None else aid_flags[0],
            tc_active=None if aid_flags is None else aid_flags[1],
            clutch=clutch_from_kunos(float(physics.clutch)),
            rpm=max(0, int(physics.rpms)),
            gear=gear_from_kunos(int(physics.gear)),
            ride_height_front_mm=float(physics.rideHeight[0]) * 1000.0,
            ride_height_rear_mm=float(physics.rideHeight[1]) * 1000.0,
            heading_x=heading_x,
            heading_z=heading_z,
            wheels=wheels,
            # accG is in the car's frame: [0] + towards its left, [1] + upward, [2] + accelerating.
            longitudinal_g=float(physics.accG[2]),
            lateral_g=float(physics.accG[0]),
            vertical_g=float(physics.accG[1]),
            # localAngularVel[1] is the yaw, + turning left; [0] the pitch, + nose down.
            yaw_rate_rad_s=float(physics.localAngularVel[1]),
            pitch_rate_rad_s=-float(physics.localAngularVel[0]),
            # pitch is the nose's angle above the horizon, + nose up.
            pitch_rad=float(physics.pitch),
        )
        if self.get_game_state() == GameState.LOADED:
            # Pre-flight validation: validate first samples before LOADED -> ACTIVE.
            self._preflight_check("shared_memory", wheel_compounds[0])
            self._preflight_check("shared_memory", wheels[0])
            self._preflight_check("shared_memory", player_telemetry)
        return player_telemetry

    def update_state(self) -> None:
        if self._stop_event.is_set():
            return
        with self._state_lock:
            if not self._graphics_map or not self._static_map or not self._physics_map:
                self.transition_to_game_state(GameState.DISCONNECTED, "maps not available")
                return

            graphics, static, physics = self._read_shared_memory()
            sm_shared = self._read_second_monitor_shared()

            state = self._advance_connection_state(graphics, static, physics, sm_shared)
            if state is None:
                return

            status = self._resolve_status(graphics, state)
            if status is None:
                return

            state = self._sync_state_with_status(state, status)
            if state is None:
                return

            if state not in (
                GameState.LOADED,
                GameState.ACTIVE,
            ):
                return

            raw = self._build_raw_readings(physics, graphics, static, sm_shared)
            self._last_player_raw_readings = raw

            if raw["track_spline_length"] <= 0:
                if not self._invalid_track_length_logged:
                    logger.error(
                        "AC Connector: track_spline_length invalid (%s) in state %s after readiness validated it positive; skipping telemetry",
                        raw["track_spline_length"],
                        state,
                    )
                    self._invalid_track_length_logged = True
                return
            self._invalid_track_length_logged = False

        now = self._update_session_timer(raw["status_id"])

        track_length = self._normalize_track_length(raw["track_spline_length"])
        # We rely on normalized length for segmentation.
        # If track_spline_length is invalid, telemetry validation will reject it.

        self._maybe_create_telemetry_receiver(track_length)

        # Pre-flight gate: once connected opponents are visible, their frames
        # must validate too before LOADED -> ACTIVE.
        if state == GameState.LOADED:
            self._maybe_declare_second_monitor_source(sm_shared)

        full_track_name = f"{raw['track_name']} - {raw['track_config']}" if raw["track_config"] else raw["track_name"]
        session_key = f"ac_{raw['track_name']}_{raw['track_config']}_{int(track_length)}_{raw['session_type_id']}"

        self._track_session_scope(session_key, now)

        # AC's session key carries no session index: a restarted practice reuses
        # the same key and is reported as a continuation (clock never rewinds).
        observation = self._build_observation(raw, session_key)
        snapshot = self._lifecycle.observe(observation)

        if snapshot.ended_session_id is not None:
            self._session_manager.emit_session_end(snapshot.ended_session_id, self)

        if snapshot.is_new_session:
            logger.info(
                "AC session change detected: session_key=%s status=%s",
                session_key,
                snapshot.status.value,
            )
            # Reset is idempotent within one frame.
            self._reset_session_tracking(now, session_key)

        if not snapshot.status.is_live:
            if self.get_game_state() in (GameState.ACTIVE, GameState.LOADED):
                self.transition_to_game_state(GameState.IDLE, "session no longer live")
            # Drop the scope so re-entering this key starts clean.
            self._track_session_scope(None, now)
            return

        if not describes_a_car(physics):
            return

        session_id = snapshot.session_id

        csp_wetness = self._csp_conditions.track_wetness()
        # With no live CSP app AC knows no weather at all: it reports dry, and
        # game_quirks marks the lap with AC_NO_WETNESS so nobody reads that as fact.
        track_wetness_percent = 0.0 if csp_wetness is None else csp_wetness * 100.0
        wet_bucket = bucket_wetness(int(track_wetness_percent))
        temp_bucket = bucket_temperature(raw["road_temp"])

        if raw["race_position"] == 1:
            self._leader_lap = raw["completed_laps"] + 1

        current_wears = [physics.tyreWear[i] for i in range(4)]
        if raw["is_in_pit"]:
            # AC tyreWear is wear (0 is new); a drop while in the pit means new tyres.
            change_detected = False
            for i in range(4):
                if self._last_tyre_wear[i] > 0 and current_wears[i] < self._last_tyre_wear[i] - 5.0:  # Threshold 5 units
                    change_detected = True
                    break
            if change_detected:
                logger.info("AC Connector: Tyre change detected (Pit), resetting tyre age.")
                self._current_tyre_age_laps = 0.0
        self._last_tyre_wear = current_wears

        dist_delta = 0.0
        if raw["distance_traveled"] > self._last_distance_traveled:
            dist_delta = raw["distance_traveled"] - self._last_distance_traveled
        self._last_distance_traveled = raw["distance_traveled"]

        if track_length > 0:
            self._current_tyre_age_laps += dist_delta / track_length

        # Prioritize TIME when both conditions are true (time-based races can have lap limits)
        if raw["session_time_left"] > 0 and math.isfinite(raw["session_time_left"]):
            race_type = RaceType.TIME
        elif raw["total_laps"] > 0:
            race_type = RaceType.LAP
        else:
            race_type = RaceType.TIME

        if race_type == RaceType.LAP:
            session_total = float(raw["total_laps"])
        else:
            # Fix the total at session start.
            if self._initial_session_total_time is None:
                initial_total = raw["session_time_left"] + self._session_elapsed_time
                if initial_total < 0.0:
                    initial_total = 0.0
                if 0.0 < initial_total < MIN_SESSION_TOTAL_SECONDS:
                    initial_total = MIN_SESSION_TOTAL_SECONDS
                self._initial_session_total_time = initial_total
            session_total = self._initial_session_total_time

        if race_type == RaceType.LAP:
            session_progress = float(raw["completed_laps"] + 1)
        else:
            session_progress = self._session_elapsed_time

        # Use spline position for consistency with opponents (SecondMonitor spLineLength).
        if raw["normalized_car_position"] < 0:
            raise ValueError("normalizedCarPosition missing for player telemetry")
        lap_progress = max(0.0, min(1.0, raw["normalized_car_position"]))
        lap_distance = lap_progress * track_length
        
        lap_number = raw["completed_laps"] + 1
        raw_time_ms, adjusted_time_ms = self._compute_player_lap_timing(
            raw,
            track_length,
            lap_progress,
            lap_distance,
            lap_number,
        )

        in_pit_now = (raw["is_in_pit_lane"] or raw["is_in_pit"])
        session_time_s = self._session_elapsed_time
        session_time_remaining_s = raw["session_time_left"] if raw["session_time_left"] >= 0 else None

        flag_yellow = (raw["flag_id"] == AcFlagType.AC_YELLOW_FLAG)
        flag_other = (raw["flag_id"] not in (AcFlagType.AC_NO_FLAG, AcFlagType.AC_YELLOW_FLAG))
        out_track_limit = physics.numberOfTyresOut >= 4

        lap_completed = raw["completed_laps"] > self._last_lap_number and raw["last_time_ms"] > 0
        lap_time_hint = raw["last_time_ms"] / 1000.0 if lap_completed else None
        if lap_completed:
            logger.info(
                "AC connector: lap completed raw_completed_laps=%s lap_number=%s iCurrentTime=%sms iLastTime=%sms "
                "session_time_s=%.3f fuel_liters=%.3f raw_norm_pos=%.6f",
                raw["completed_laps"],
                lap_number,
                raw["current_time_ms"],
                raw["last_time_ms"],
                session_time_s,
                raw["fuel_liters"],
                raw["normalized_car_position"],
            )
        
        player_telemetry = self._build_player_telemetry(
            raw=raw,
            physics=physics,
            static=static,
            graphics=graphics,
            lap_progress=lap_progress,
            lap_distance=lap_distance,
            lap_number=lap_number,
            adjusted_time_ms=adjusted_time_ms,
            session_time_s=session_time_s,
            session_time_remaining_s=session_time_remaining_s,
            in_pit_now=in_pit_now,
            out_track_limit=out_track_limit,
        )

        player_car_name = player_telemetry.car_name
        player_car_class = player_telemetry.class_label
        player_name = player_telemetry.driver_name

        session = TelemetrySession(
            session_id=session_id,
            simulator_name=self.GAME_NAME,
            track_name=full_track_name,
            track_length_meters=float(track_length),
            status=snapshot.status,
            flag=self._map_flag(raw),
            session_time_seconds=self._session_elapsed_time,
            track_wetness_bucket=wet_bucket,
            track_wetness_percent=track_wetness_percent,
            track_temp_bucket=temp_bucket,
            player_car_name=player_car_name,
            player_car_class=player_car_class,
            player_name=player_name,
            driver_roster=self._build_driver_roster(static, sm_shared),
            total_laps=raw["total_laps"],
            leader_lap=self._leader_lap,
            race_type=race_type,
            session_progress=session_progress,
            session_total=session_total,
            # AC has a pit lane; the flag covers the garage too.
            show_overlay=not observation.player_in_pit,
            # No ghost-session switch in shared memory: every car is solid.
            cars_collide=True,
        )

        state = self.get_game_state()
        current_session = self._session_manager.get_current_session()
        is_new_session = not current_session or session.session_id != current_session.session_id
        if is_new_session:
            logger.info(
                "AC session change detected: raw=%s session_key=%s",
                raw,
                session_key,
            )
        
        if is_new_session and state == GameState.LOADED:
            self._pending_session = session
        
        if is_new_session and state == GameState.ACTIVE:
            # Session changed during active gameplay - reset and wait for player telemetry
            self._pending_session = session
            self.reset_session_state()
            self.transition_to_game_state(GameState.IDLE, "session changed, waiting for player telemetry")
            return

        current_session = self._session_manager.get_current_session()
        if not current_session:
            state = self.get_game_state()
            if not (state == GameState.LOADED and self._pending_session):
                return

        # If we have a pending session, emit it now that we have validated player telemetry
        state = self.get_game_state()
        if state == GameState.LOADED and self._pending_session:
            self._emit_session_and_weather(self._pending_session, player_telemetry, raw)
            self._pending_session = None

        # Not a new session, just emit it normally (phase changes, etc)
        if not is_new_session:
            self._emit_session_and_weather(session, player_telemetry, raw)

        # Promote once a session is emitted and live/paused; retried until validation passes.
        if state == GameState.LOADED and raw["status_id"] in (AcStatus.AC_LIVE, AcStatus.AC_PAUSE):
            reason = (
                "player telemetry validated, session live"
                if raw["status_id"] == AcStatus.AC_LIVE
                else "player telemetry validated, session paused"
            )
            self.transition_to_game_state(GameState.ACTIVE, reason)

        self.ingest_telemetry_frame(
            player_telemetry,
            flag_yellow=flag_yellow,
            flag_other=flag_other,
            lap_time_seconds=lap_time_hint,
        )

        # Latch the completed-lap count so the next tick's lap_completed comparison is against this lap.
        if lap_completed:
            self._last_lap_number = raw["completed_laps"]
        self._last_player_lap_distance = lap_distance
        self._last_player_lap_progress = lap_progress
        self._last_player_lap_number = lap_number
        self._last_player_completed_laps = raw["completed_laps"]
        self._last_player_raw_time_ms = raw_time_ms

        self._read_second_monitor(track_length, session_time_s, session_time_remaining_s, physics, sm_shared)


    def _reset_session_tracking(self, now: float | None, session_key: Optional[str] = None) -> None:
        """Reset session-scoped tracking fields; ``session_key`` None means no session."""
        self._tracked_session_key = session_key
        self._session_elapsed_time = 0.0
        self._last_update_time = now
        self._initial_session_total_time = None
        # Clear the monotone under-way latch so a restarted grid is not RUNNING.
        self._under_way_latched = False
        self._session_time_left_at_entry: Optional[float] = None
        self._second_monitor_start_logged = False
        self._last_lap_number = 0
        self._current_tyre_age_laps = 0.0
        self._last_tyre_wear = [0.0] * 4
        self._last_distance_traveled = 0.0
        self._last_tyres_out = 0
        self._leader_lap = None
        self._second_monitor_last_lap.clear()
        self._second_monitor_prev.clear()
        self._roster_cache = None
        self._roster_basis = None
        self._last_player_lap_distance = None
        self._last_player_lap_progress = None
        self._last_player_lap_number = None
        self._last_player_completed_laps = None
        self._last_player_raw_time_ms = None
        self._last_player_adjusted_time_ms = None
        self._player_lap_max_raw_time_ms = None
        self._player_time_offset_ms = None
        self._player_time_offset_lap_number = None

    def _on_session_reset(self) -> None:
        self._reset_session_tracking(None)

    def _track_session_scope(self, session_key: Optional[str], now: float | None) -> None:
        """Scope session-local tracking fields to ``session_key``.

        Done before lifecycle observation, since latches folded into a new
        session's first observation would mark it RUNNING from frame one.
        """
        if session_key == self._tracked_session_key:
            return
        self._reset_session_tracking(now, session_key)

    def _build_observation(self, raw: ACRawReadings, session_key: str) -> SessionObservation:
        """Read one AC frame into the lifecycle's input type; OFF/REPLAY mean no session."""
        status = AcStatus(raw["status_id"])
        session_type = self._map_session_type(raw["session_type_id"])
        no_session = (
            self.get_game_state() == GameState.DISCONNECTED
            or status in (AcStatus.AC_OFF, AcStatus.AC_REPLAY)
            or session_type is None
        )
        if no_session:
            return SessionObservation(
                session_key=None,
                session_type=None,
                run_state=None,
                flag=SessionFlag.NONE,
                session_clock_s=self._session_elapsed_time,
                field_max_lap=0,
                player_present=False,
                player_lap_number=None,
                player_in_pit=False,
                player_is_leader=False,
            )
        completed_laps = raw["completed_laps"]
        return SessionObservation(
            session_key=session_key,
            session_type=session_type,
            run_state=self._map_run_state(raw),
            flag=self._map_flag(raw),
            session_clock_s=self._session_elapsed_time,
            # No field-wide lap count; player laps corroborate a clock rewind.
            field_max_lap=max(completed_laps, self._leader_lap or 0),
            player_present=True,
            player_lap_number=completed_laps,
            player_in_pit=bool(raw["is_in_pit"] or raw["is_in_pit_lane"]),
            player_is_leader=raw["race_position"] == 1,
        )

    def _normalize_track_length(self, length_m: float) -> float:
        """Round down to the nearest segment length to align with segmentation."""
        segment = SEGMENT_LENGTH_M
        if length_m <= 0:
            return segment
        return math.floor(length_m / segment) * segment

    # Open running modes map to PRACTICE; listed explicitly so unknown ordinals raise.
    _SESSION_TYPES = {
        AcSessionType.AC_PRACTICE: SessionType.PRACTICE,
        AcSessionType.AC_QUALIFY: SessionType.QUALIFYING,
        AcSessionType.AC_RACE: SessionType.RACE,
        AcSessionType.AC_HOT_LAP: SessionType.PRACTICE,
        AcSessionType.AC_TIME_ATTACK: SessionType.PRACTICE,
        AcSessionType.AC_DRIFT: SessionType.PRACTICE,
        AcSessionType.AC_DRAG: SessionType.PRACTICE,
    }

    def _map_session_type(self, session_value: int) -> Optional[SessionType]:
        """AcSessionType -> discipline. None when AC reports no session at all."""
        session = AcSessionType(session_value)
        if session == AcSessionType.AC_UNKNOWN:
            return None
        mapped = self._SESSION_TYPES.get(session)
        if mapped is None:
            raise ValueError(f"AC unknown session type: {session_value}")
        return mapped

    def _emit_session_and_weather(
        self,
        session: TelemetrySession,
        player_telemetry: PlayerTelemetry,
        raw: ACRawReadings,
    ) -> None:
        """Emit the session and current weather (deduped downstream by bucket)."""
        self.emit_session(session, player_telemetry)
        self.emit_weather(
            track_wetness=int(session.track_wetness_percent),
            air_temp=raw["air_temp"],
            track_temp=raw["road_temp"],
        )

    def _maybe_declare_second_monitor_source(self, shared: Optional[SmShared]) -> None:
        """Require opponent validation once opponents exist (optional in solo sessions)."""
        if "second_monitor" in self._required_validations:
            return
        if shared is None:
            return
        num = max(0, min(shared.numVehicles, 64))
        focus_index = int(shared.focusVehicle)
        has_opponents = any(
            shared.vehicleInfo[idx].carId >= 0
            and shared.vehicleInfo[idx].isConnected != 0
            and idx != focus_index
            for idx in range(num)
        )
        if not has_opponents:
            return
        # Instance-level copy so the class-level declaration stays untouched.
        self._required_validations = {
            **self._required_validations,
            "second_monitor": {DriverTelemetry},
        }
        self._validated_packet["second_monitor"] = False

    def _reset_validation_state(self) -> None:
        # Drop second_monitor so the gate re-arms per session.
        self._required_validations = {
            source: types
            for source, types in self._required_validations.items()
            if source != "second_monitor"
        }
        super()._reset_validation_state()

    def _on_driver_removed(self, driver_id: str) -> None:
        self._second_monitor_prev.pop(driver_id, None)
        self._second_monitor_last_lap.pop(driver_id, None)

    def _collect_second_monitor_telemetry(
        self,
        shared: SmShared,
        track_length: float,
        session_time_s: float,
        session_time_remaining_s: float | None, 
        physics: ACPhysics,
        wheel_compounds: list[WheelCompoundData],
        num: int,
    ) -> tuple[list[tuple[DriverTelemetry, float | None]], tuple[int, int, int, int, int | None, int | None]]:

        connected = 0
        not_connected = 0
        invalid_id = 0
        zero_lap_ms = 0
        min_lap_ms = None
        max_lap_ms = None

        telemetry_batch = []
        unplaced: list[str] = []
        focus_index = int(shared.focusVehicle)

        for idx in range(num):
            car = shared.vehicleInfo[idx]
            if car.carId < 0 or car.isConnected == 0:
                if car.carId < 0:
                    invalid_id += 1
                else:
                    not_connected += 1
                continue
            connected += 1
            if car.currentLapTimeMS <= 0:
                zero_lap_ms += 1
            if min_lap_ms is None or car.currentLapTimeMS < min_lap_ms:
                min_lap_ms = car.currentLapTimeMS
            if max_lap_ms is None or car.currentLapTimeMS > max_lap_ms:
                max_lap_ms = car.currentLapTimeMS

            is_player = idx == focus_index
            if is_player:
                current_tyres_out = physics.numberOfTyresOut
                if current_tyres_out != self._last_tyres_out:
                    self._last_tyres_out = current_tyres_out
                continue

            driver_name = self._normalize_ac_string(car.driverName) or f"car_{car.carId}"
            car_model = self._normalize_ac_string(car.carModel) or "unknown"
            driver_id = str(car.carId)
            class_uuid = self._get_class_uuid(car_model)
            completed_laps = max(0, int(car.lapCount))
            current_lap = completed_laps + 1

            if int(car.carRealTimeLeaderboardPosition) == 1:
                self._leader_lap = current_lap

            last_count = self._second_monitor_last_lap.get(driver_id, 0)
            lap_completed = completed_laps > last_count and car.lastLapTimeMS > 0
            lap_time_hint = car.lastLapTimeMS / 1000.0 if lap_completed else None
            if lap_completed:
                self._second_monitor_last_lap[driver_id] = completed_laps

            lap_progress = max(0.0, min(1.0, float(car.spLineLength)))
            lap_distance = lap_progress * track_length
            speed_kph = max(0.0, float(car.speedMS) * 3.6)
            pos_x = float(car.worldPosition.x)
            pos_y = float(car.worldPosition.y)
            pos_z = float(car.worldPosition.z)
            if not all(map(math.isfinite, (pos_x, pos_y, pos_z))):
                # NaN coordinates mean a car whose physics is not running (unplaced).
                unplaced.append(driver_id)
                self._second_monitor_prev.pop(driver_id, None)
                continue

            sample = (
                pos_x,
                pos_y,
                pos_z,
                float(car.currentLapTimeMS),
                session_time_s,
                speed_kph,
            )
            prev_sample = self._second_monitor_prev.get(driver_id)
            if prev_sample is None:
                self._second_monitor_prev[driver_id] = sample
                continue
            
        
            prev_x, prev_y, prev_z, prev_lap_time_ms, prev_session_time_s, prev_speed_kph = prev_sample
            if prev_speed_kph > 10 and speed_kph > (prev_speed_kph * 1.5):
                logger.info(
                    "AC SecondMonitor: drop speed spike driver=%s speed=%.1f prev=%.1f",
                    driver_id,
                    speed_kph,
                    prev_speed_kph,
                )
                continue
            
            dt = (float(car.currentLapTimeMS) - prev_lap_time_ms) / 1000.0
            if dt <= 0:
                dt_session = session_time_s - prev_session_time_s
                if dt_session <= 0:
                    self._second_monitor_prev[driver_id] = sample
                    continue
                dt = dt_session
            
            vel_x = (pos_x - prev_x) / dt
            vel_y = (pos_y - prev_y) / dt
            vel_z = (pos_z - prev_z) / dt
            self._second_monitor_prev[driver_id] = sample

            car_name_display, class_label = self._get_car_info_cached(car_model)

            telemetry = DriverTelemetry(
                driver_id=driver_id,
                driver_name=driver_name,
                is_player=is_player,
                car_name=car_name_display,
                class_uuid=class_uuid,
                class_label=class_label,
                position_x=pos_x,
                position_y=pos_y,
                position_z=pos_z,
                speed_kph=speed_kph,
                lap_progress=lap_progress,
                lap_distance_meters=min(lap_distance, track_length),
                lap_number=current_lap,
                is_valid_lap=(car.currentLapInvalid == 0),
                is_in_pit=(car.isCarInPit == 1 or car.isCarInPitline == 1),
                time_from_lap_start_ms=float(car.currentLapTimeMS),
                session_time_s=session_time_s,
                session_time_remaining_s=session_time_remaining_s,
                wheel_compounds=wheel_compounds,
                velocity_x=vel_x,
                velocity_y=vel_y,
                velocity_z=vel_z,
                race_position=int(car.carRealTimeLeaderboardPosition)
            )
            if self.get_game_state() == GameState.LOADED:
                # Pre-flight validation gate for the opponent source.
                self._maybe_declare_second_monitor_source(shared)
                self._preflight_check("second_monitor", telemetry)
            telemetry_batch.append((telemetry, lap_time_hint))

        if unplaced:
            logger.warning("AC SecondMonitor: no world position for drivers %s; not tracked", unplaced)

        return telemetry_batch, (connected, not_connected, invalid_id, zero_lap_ms, min_lap_ms, max_lap_ms)

    def _read_second_monitor(self, track_length: float, session_time_s: float, session_time_remaining_s: float | None, physics: ACPhysics, shared: Optional[SmShared]):
        if shared is None:
            return

        num = max(0, min(shared.numVehicles, 64))
        if not self._last_player_compound:
            raise ValueError("AC connector: player tyre_compound missing for opponent telemetry")
        wheel_compounds = self._get_wheel_compounds(self._last_player_compound)

        telemetry_batch, stats = self._collect_second_monitor_telemetry(
            shared=shared,
            track_length=track_length,
            session_time_s=session_time_s,
            session_time_remaining_s=session_time_remaining_s,
            physics=physics,
            wheel_compounds=wheel_compounds,
            num=num,
        )
        connected, not_connected, invalid_id, zero_lap_ms, min_lap_ms, max_lap_ms = stats

        # Batch ingest under one lock acquisition (RLock).
        if telemetry_batch:
            with self._state_lock:
                for telemetry, lap_time_hint in telemetry_batch:
                    self.ingest_telemetry_frame(
                        telemetry,
                        flag_yellow=False,
                        flag_other=False,
                        lap_time_seconds=lap_time_hint,
                    )

        if not self._second_monitor_start_logged:
            lap_range = "n/a" if min_lap_ms is None else f"{min_lap_ms}-{max_lap_ms}"
            logger.info(
                "AC SecondMonitor start num=%d connected=%d not_connected=%d invalid_id=%d "
                "zero_current_lap_ms=%d lap_ms_range=%s focus_vehicle=%d",
                num,
                connected,
                not_connected,
                invalid_id,
                zero_lap_ms,
                lap_range,
                shared.focusVehicle,
            )
            self._second_monitor_start_logged = True
