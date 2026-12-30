# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from models.core import GameState



import mmap
import ctypes
import logging
import math
import time
from dataclasses import dataclass
from typing import Optional, Dict, Any
from uuid import uuid3, NAMESPACE_DNS, UUID

from game_monitor.connectors.tracking_connector import TrackingConnector
from game_monitor.connectors.shared_memory import named_mapping_exists
from utils.constants import HALF_CAR_WIDTH_METERS, SEGMENT_LENGTH_M, STANDARD_GRAVITY_MS2
from storage.lap_recordings import LapRecordings
from voice.voice_client import VoiceClient
from models.session import (
    RaceType,
    SessionDriverEntry,
    SessionFlag,
    SessionObservation,
    SessionRunState,
    SessionStatus,
    SessionType,
    TelemetrySession,
)
from models.core.aero_stall_source import AeroStallFromLoads
from models.core.game_quirks import GameQuirk
from models.telemetry import (
    DriverTelemetry,
    PlayerTelemetry,
    WheelCompoundData,
    WheelData,
    resolve_tyre_temps,
)
from game_monitor.events.buckets import bucket_temperature, bucket_wetness
from .rfactor2_shared_memory import (
    rFactor2Constants,
    rF2Telemetry,
    rF2Scoring,
    rF2ScoringInfo,
    rF2GamePhase,
    rF2Control,
    rF2YellowFlagState,
    rF2Vec3,
    rF2Wheel,
    rF2VehicleTelemetry,
    rF2VehicleScoring,
)
from .car_mapping import CarCatalog
from .lmu_rest import (
    CarsCollideProbe,
    ScheduledSessionLengthProbe,
    car_packages_by_livery,
    fetch_installed_cars,
)

logger = logging.getLogger(__name__)

KELVIN_OFFSET = 273.15
RAD_PER_REV = 2.0 * math.pi
MIN_SESSION_TOTAL_SECONDS = 300.0
NO_END_TIME_SENTINEL_S = 1e9
UNLIMITED_LAPS_THRESHOLD = 1000

# How long the scoring buffer must stay stalled before the session ends.
# LMU leaves the last scoring frame readable after leaving for the menus, so
# phases and clocks still look live; the grace window absorbs momentary stalls.
SESSION_DETACHED_GRACE_S = 5.0

# The plugin rewrites the telemetry buffer in one burst per 50 Hz sim frame.
# Tear duration is typically ~135 us, occasionally up to 10 ms.
TORN_WRITE_WAIT_S = 0.012
TORN_WRITE_POLL_S = 0.0005

# LMU publishes 0.0 or -1.0 as a lap start for a lap it never timed.
def _is_timed_lap_start(sim_lap_start_et: float) -> bool:
    return sim_lap_start_et > 0.0

_class_uuid_cache: Dict[str, UUID] = {}


def _class_uuid_for(vehicle_class: str) -> UUID:
    cached = _class_uuid_cache.get(vehicle_class)
    if cached is not None:
        return cached
    value = uuid3(NAMESPACE_DNS, f"lmu_class_{vehicle_class}")
    _class_uuid_cache[vehicle_class] = value
    return value


def _exceeds_track_limits(s_veh) -> bool:
    """Whether all four wheels are past the track edge.

    mPathLateral and mTrackEdge are signed metres; garage stalls publish a stub
    edge (0.025 m), which reads as off-track, so pit stalls return False.
    """
    if s_veh.mInPits:
        return False
    return abs(s_veh.mPathLateral) - HALF_CAR_WIDTH_METERS > abs(s_veh.mTrackEdge)


class LeMansUltimate:
    PROCESS_NAMES = ("Le Mans Ultimate.exe", "Le Mans Ultimate")


@dataclass
class DriverMetadataCache:
    vehicle_class: str
    car_name: str
    class_uuid: UUID


@dataclass(frozen=True)
class _LapObservation:
    moved_on: bool
    time_into_lap_s: float


@dataclass
class _DriverRuntimeCache:
    vehicle_id: int
    metadata_pitstops: int = -1
    metadata: Optional[DriverMetadataCache] = None
    front_compound_index: int = -1
    rear_compound_index: int = -1
    wheel_compounds: Optional[list[WheelCompoundData]] = None
    last_scoring_lap_dist: Optional[float] = None
    last_interpolated_lap_dist: Optional[float] = None
    last_session_time: Optional[float] = None
    last_lap_number: Optional[int] = None
    # The sim's start of the current lap, None on a lap it never timed.
    timed_lap_start_et: Optional[float] = None
    # Where the current lap's clock runs from: its timed start, or the first
    # frame seen of a lap the sim never timed.
    lap_clock_origin_et: Optional[float] = None
    # Duration of the lap before the one being run, None until one is timed end to end.
    previous_lap_time_s: Optional[float] = None

    def observe_lap(self, lap_number: int, sim_lap_start_et: float, elapsed_s: float) -> _LapObservation:
        """Record the lap a frame belongs to and how far into it the frame is.

        A single lap advance is timed from the two telemetry-buffer lap starts,
        since scoring's mLastLapTime lags behind lap-number changes.
        """
        moved_on = self.last_lap_number is not None and lap_number != self.last_lap_number
        timed_start = sim_lap_start_et if _is_timed_lap_start(sim_lap_start_et) else None
        if moved_on:
            completed_one_lap = (
                lap_number == self.last_lap_number + 1
                and self.timed_lap_start_et is not None
                and timed_start is not None
                and timed_start > self.timed_lap_start_et
            )
            self.previous_lap_time_s = timed_start - self.timed_lap_start_et if completed_one_lap else None
        if timed_start is not None:
            self.lap_clock_origin_et = timed_start
        elif moved_on or self.lap_clock_origin_et is None:
            self.lap_clock_origin_et = elapsed_s
        self.timed_lap_start_et = timed_start
        self.last_lap_number = lap_number
        return _LapObservation(moved_on, max(0.0, elapsed_s - self.lap_clock_origin_et))


# rFactor2's wheel struct reports tread bands left/centre/right in vehicle
# coordinates; this connector relabels them inner/middle/outer per wheel.
LMU_TREAD_BANDS_ARE_SIDE_RESOLVED = GameQuirk(
    code="tread-bands-side-resolved",
    description=(
        "Publishes tread temperatures as left/centre/right in car coordinates; "
        "they are re-labelled inner/middle/outer per wheel here, so the inner "
        "column is the inboard edge on all four corners."
    ),
)


# mSuspForce is what the corner's suspension carries; the tyre carries that plus
# the wheel's own weight and inertia.
LMU_LOAD_IS_SUSPENSION_FORCE = GameQuirk(
    code="load-is-suspension-force",
    description=(
        "Publishes the force each corner's suspension carries rather than the "
        "tyre's load, so the wheels' own weight and inertia are not in it, and the "
        "suspension links carry part of what braking and accelerating shift: the "
        "four corners' sum drops about 700 N per g of braking. The aero map fits "
        "that shift on the whole car's load too."
    ),
)


class LMUConnector(TrackingConnector):
    GAME_NAME = "Le Mans Ultimate"
    STATIC_QUIRKS = (LMU_TREAD_BANDS_ARE_SIDE_RESOLVED, LMU_LOAD_IS_SUSPENSION_FORCE)
    AERO_STALL_SOURCE = AeroStallFromLoads(load_name="suspension force", whole_contact_force=False)

    # Gate ACTIVE on both buffers producing every declared type once.
    _required_validations = {
        "scoring": {DriverTelemetry},
        "telemetry": {PlayerTelemetry, WheelCompoundData, WheelData},
    }

    def __init__(
        self,
        voice_client: VoiceClient,
        car_catalog: Optional[CarCatalog] = None,
        lap_recordings: Optional[LapRecordings] = None,
    ):
        super().__init__(voice_client, lap_recordings=lap_recordings)
        # Absent means read from the sim on start; tests can supply one.
        self._car_catalog = car_catalog
        self._telemetry_map: Optional[mmap.mmap] = None
        self._scoring_map: Optional[mmap.mmap] = None
        self._telemetry_struct: Optional[rF2Telemetry] = None
        self._scoring_struct: Optional[rF2Scoring] = None

        self._connection_failed_logged = False
        # The identity minted by SessionLifecycle for the session currently
        # being published. None while nothing is live.
        self._session_id: Optional[UUID] = None
        self._no_track_length_logged = False
        self._empty_scoring_logged = False
        self._pending_session: Optional[TelemetrySession] = None
        self._last_player_telemetry: Optional[PlayerTelemetry] = None
        self._last_known_player_id: Optional[str] = None
        self._missing_player_telemetry_logged = False
        self._missing_player_info_from_scoring_logged = False
        self._last_missing_player_info_from_scoring_error: Optional[str] = None
        self._player_identity_debug_logged = False
        self._player_base_payload_debug_logged = False
        self._consecutive_read_failures = 0
        self._driver_cache_by_id: Dict[str, _DriverRuntimeCache] = {}
        # vehicle mID -> (raw mDriverName bytes, decoded driver name)
        self._vehicle_driver_identity: Dict[int, tuple[bytes, str]] = {}
        # Connection-scoped: _on_session_reset must not clear it.
        self._detached_since: Optional[float] = None
        self._detach_version_cursor: Optional[int] = None
        # Session-scoped accumulators (tyre age, leader lap, buffer-version
        # cursors, ...) are defined and reset in one place.
        self._on_session_reset()

    def start(self) -> None:
        """Fetch the installed-car catalogue, then start polling.

        The fetch runs on the manager's thread so the poll loop never blocks on
        HTTP. A missing catalogue defers the start; the manager retries.
        """
        if self._car_catalog is None:
            payload = fetch_installed_cars()
            if payload is None:
                logger.warning(
                    "LMU: installed-car list not served yet; deferring connector start"
                )
                return
            self._car_catalog = CarCatalog(car_packages_by_livery(payload))
            logger.info(
                "LMU: installed-car list read, %d liveries",
                self._car_catalog.livery_count,
            )
        super().start()

    def _on_session_reset(self) -> None:
        """Reset per-session tracking accumulators and buffer-version cursors."""
        self._current_tyre_age_laps: float = 0.0
        self._last_tyre_wear: list[float] = [0.0] * 4
        self._last_lap_dist: float = 0.0
        self._last_lap_number: int = 0
        self._leader_lap: Optional[int] = None
        self._last_scoring_version: Optional[int] = None
        self._last_telemetry_version: Optional[int] = None
        self._last_num_vehicles = 0
        # Bridges sim-side clock rebases so session_time_s stays continuous.
        self._session_clock_offset_s: float = 0.0
        # REST probes are re-created per session as event settings can change.
        self._race_length_probe = ScheduledSessionLengthProbe()
        self._cars_collide_probe = CarsCollideProbe()

    def _player_telemetry_ready(self) -> bool:
        if self._last_player_telemetry is None:
            return False
        wheel_compounds = self._last_player_telemetry.wheel_compounds
        if wheel_compounds is None:
            return False
        if len(wheel_compounds) != 4:
            raise ValueError(
                "LMU player telemetry wheel compound count mismatch: "
                f"{len(wheel_compounds)}"
            )
        return True

    @staticmethod
    def _build_session_key(track_name: str, session_idx: int) -> str:
        """Track and session index; mStartET can change within one session."""
        return f"{track_name}_{session_idx}"

    def _build_host_key(self, info: rF2ScoringInfo) -> str:
        """The host server, reported apart from the session key.

        Leaving an online server blanks server fields while keeping the session
        index; keeping them separate lets SessionLifecycle treat it as a relabel.
        """
        server_name = self._decode_string(info.mServerName)
        server_ip = int(info.mServerPublicIP)
        server_port = int(info.mServerPort)
        if server_name or server_ip or server_port:
            return f"{server_name}|{server_ip}:{server_port}"
        return "local"

    def _build_driver_roster(self, scoring: rF2Scoring) -> list[SessionDriverEntry]:
        info = scoring.mScoringInfo
        entries: list[SessionDriverEntry] = []
        for i in range(info.mNumVehicles):
            s_veh = scoring.mVehicles[i]
            if s_veh.mID == -1:
                continue
            driver_name = self._get_driver_id(s_veh)
            cache = self._get_driver_cache(driver_name, s_veh.mID)
            metadata = self._get_driver_metadata(cache, s_veh)
            # mPlace is unassigned (0) until the sim classifies the field, which
            # is exactly the garage/grid window every pre-session stage lives in.
            # An unassigned slot is absence — see SessionDriverEntry.grid_order.
            place = int(s_veh.mPlace)
            race_position = place if place > 0 else None
            entries.append(
                SessionDriverEntry(
                    driver_id=driver_name,
                    driver_name=driver_name,
                    car_name=metadata.car_name,
                    class_uuid=metadata.class_uuid,
                    class_label=metadata.vehicle_class,
                    race_position=race_position,
                    is_player=self._is_player_vehicle(s_veh),
                )
            )
        entries.sort(key=lambda entry: entry.grid_order)
        return entries

    def _clear_player_state(self, reason: str) -> None:
        last_player_id = self._last_known_player_id
        logger.info("LMU: Clearing player state (%s)", reason)
        self._last_player_telemetry = None
        self._missing_player_telemetry_logged = False
        self._missing_player_info_from_scoring_logged = False
        self._last_missing_player_info_from_scoring_error = None
        self._player_identity_debug_logged = False
        self._player_base_payload_debug_logged = False
        self._last_known_player_id = None
        if self._telemetry_receiver:
            self._telemetry_receiver.clear_player_state()
        
        if last_player_id and self._telemetry_receiver:
            self._telemetry_receiver.drop_ongoing_lap(last_player_id)
            self._telemetry_receiver.reset_segment_tracking(last_player_id)
            # Reaches through the receiver into its registry: TelemetryReceiver
            # exposes no driver-removal operation of its own.
            self._telemetry_receiver.registry.remove_driver(last_player_id)

    def _enter_waiting_for_player(self, reason: str) -> None:
        self._clear_player_state(reason)
        current_state = self.get_game_state()
        if current_state in (GameState.ACTIVE, GameState.LOADED):
            self.transition_to_game_state(GameState.IDLE, reason)
            return
        if current_state == GameState.DISCONNECTED:
            self.transition_to_game_state(GameState.IDLE, reason)

    def _enter_inactive_state(self, reason: str) -> None:
        self._clear_player_state(reason)
        self._pending_session = None
        self._on_session_reset()
        current_state = self.get_game_state()
        if current_state in (GameState.ACTIVE, GameState.LOADED):
            self.transition_to_game_state(GameState.IDLE, reason)

    def _session_detached(self, scoring: rF2Scoring) -> bool:
        """Whether the game has stopped simulating this session for us.

        The only signal is ``mVersionUpdateEnd`` ceasing to advance: a torn-down
        session leaves a readable buffer that never updates. ``mInRealtime`` is
        the cockpit flag, not a session flag, so it never ends a session; player
        presence comes from the scoring array instead.

        Uses its own cursor because ``_last_scoring_version`` is session-scoped.
        """
        version = scoring.mVersionUpdateEnd
        stalled = version == self._detach_version_cursor
        self._detach_version_cursor = version

        if not stalled:
            self._detached_since = None
            return False
        reason = "scoring buffer stopped advancing"

        now = time.perf_counter()
        if self._detached_since is None:
            self._detached_since = now
            return False
        if now - self._detached_since < SESSION_DETACHED_GRACE_S:
            return False

        if self.get_game_state() in (GameState.ACTIVE, GameState.LOADED):
            logger.info(
                "LMU: Session detached for %.1fs (%s), returning to idle",
                now - self._detached_since,
                reason,
            )
            self._enter_inactive_state(f"session detached: {reason}")
        return True

    def _detect_player_identity_loss(
        self,
        previous_player_id: Optional[str],
        active_driver_ids: dict[str, int],
        player_driver_ids: set[str],
    ) -> None:
        if not previous_player_id:
            return
        state = self.get_game_state()
        if state != GameState.ACTIVE:
            return
        if previous_player_id not in active_driver_ids:
            self._enter_waiting_for_player(
                f"player driver missing from scoring (driver_id={previous_player_id})"
            )
            return
        if previous_player_id not in player_driver_ids:
            self._enter_waiting_for_player(
                f"player driver no longer flagged as player (driver_id={previous_player_id})"
            )

    @staticmethod
    def _is_player_vehicle(s_veh: rF2VehicleScoring) -> bool:
        """The sim reports the player via mIsPlayer or mControl; accept either."""
        return s_veh.mIsPlayer == 1 or s_veh.mControl == rF2Control.Player

    def _get_driver_id(self, s_veh: rF2VehicleScoring) -> str:
        """Decode the driver name for a vehicle slot, cached per mID.

        Slot IDs are reused in multiplayer, so the cache is keyed on the raw
        mDriverName bytes: any name change invalidates immediately, at the cost
        of a cheap bytes comparison per frame.
        """
        raw_name = bytes(s_veh.mDriverName)
        cached = self._vehicle_driver_identity.get(s_veh.mID)
        if cached is not None and cached[0] == raw_name:
            return cached[1]
        driver_name = self._decode_string(raw_name)
        if not driver_name:
            raise ValueError(f"LMU missing driver name for vehicle id={s_veh.mID}")
        self._vehicle_driver_identity[s_veh.mID] = (raw_name, driver_name)
        return driver_name

    def _get_driver_cache(self, driver_id: str, vehicle_id: int) -> _DriverRuntimeCache:
        cache = self._driver_cache_by_id.get(driver_id)
        if cache is None:
            cache = _DriverRuntimeCache(vehicle_id=vehicle_id)
            self._driver_cache_by_id[driver_id] = cache
        else:
            cache.vehicle_id = vehicle_id
        return cache

    def _prune_driver_cache(self, active_vehicle_ids: set[int]) -> None:
        if not active_vehicle_ids:
            self._driver_cache_by_id.clear()
            self._vehicle_driver_identity.clear()
            return
        for driver_id, cache in list(self._driver_cache_by_id.items()):
            if cache.vehicle_id not in active_vehicle_ids:
                self._driver_cache_by_id.pop(driver_id, None)
        for vehicle_id in list(self._vehicle_driver_identity.keys()):
            if vehicle_id not in active_vehicle_ids:
                self._vehicle_driver_identity.pop(vehicle_id, None)

    def _get_driver_metadata(
        self,
        cache: _DriverRuntimeCache,
        s_veh: rF2VehicleScoring,
    ) -> DriverMetadataCache:
        pitstops = s_veh.mNumPitstops
        if cache.metadata is not None and cache.metadata_pitstops == pitstops:
            return cache.metadata

        vehicle_class = self._decode_string(bytes(s_veh.mVehicleClass))
        if not vehicle_class:
            raise ValueError(f"LMU missing vehicle class for vehicle id={s_veh.mID}")
        team_name = self._decode_string(bytes(s_veh.mVehicleName))
        if not team_name:
            raise ValueError(f"LMU missing vehicle name for vehicle id={s_veh.mID}")
        car_name = self._car_catalog.car_name(team_name)
        class_uuid = _class_uuid_for(vehicle_class)

        metadata = DriverMetadataCache(vehicle_class, car_name, class_uuid)
        cache.metadata_pitstops = pitstops
        cache.metadata = metadata
        return metadata

    def _extract_player_info_from_scoring(self, scoring: rF2Scoring) -> tuple[str, str, str]:
        """(player_name, car_name, class_label) read from scoring alone.

        Scoring carries player identity before any telemetry frame arrives, so
        a session can be built in LOADED for pre-race strategy workflows.
        """
        info = scoring.mScoringInfo

        player_name = self._decode_string(info.mPlayerName)
        if not player_name:
            raise ValueError("LMU connector: mPlayerName is empty in scoring info")

        for i in range(info.mNumVehicles):
            s_veh = scoring.mVehicles[i]
            if s_veh.mID == -1:
                continue

            if self._is_player_vehicle(s_veh):
                vehicle_class = self._decode_string(s_veh.mVehicleClass)
                team_name = self._decode_string(s_veh.mVehicleName)
                car_name = self._car_catalog.car_name(team_name)

                return player_name, car_name, vehicle_class
        
        raise ValueError("LMU connector: player vehicle not found in scoring data")

    def _get_wheel_compounds(
        self,
        cache: _DriverRuntimeCache,
        t_veh: rF2VehicleTelemetry,
    ) -> list[WheelCompoundData]:
        front_index = t_veh.mFrontTireCompoundIndex
        rear_index = t_veh.mRearTireCompoundIndex
        if (
            cache.wheel_compounds is not None
            and cache.front_compound_index == front_index
            and cache.rear_compound_index == rear_index
        ):
            # The cache can be populated while IDLE, so pre-flight must still
            # see cached compounds when LOADED later.
            if self.get_game_state() == GameState.LOADED:
                self._preflight_check("telemetry", cache.wheel_compounds[0])
            return cache.wheel_compounds

        front_compound = self._decode_string(bytes(t_veh.mFrontTireCompoundName))
        rear_compound = self._decode_string(bytes(t_veh.mRearTireCompoundName))
        if not front_compound:
            raise ValueError("LMU connector: front tyre_compound is empty")
        if not rear_compound:
            raise ValueError("LMU connector: rear tyre_compound is empty")
        compounds = [
            WheelCompoundData(
                index=idx,
                tyre_compound=front_compound if idx < 2 else rear_compound,
            )
            for idx in range(4)
        ]
        if self.get_game_state() == GameState.LOADED:
            self._preflight_check("telemetry", compounds[0])
        cache.front_compound_index = front_index
        cache.rear_compound_index = rear_index
        cache.wheel_compounds = compounds
        return compounds

    @staticmethod
    def _tread_bands_celsius(w, wheel_index: int) -> tuple[float, float, float]:
        """(inner, middle, outer) from rF2's left/centre/right tread samples.

        mTemperature[] runs left to right in the car's frame, so left-hand
        wheels (indices 0 and 2) are reversed.
        """
        left, centre, right = (float(v) - KELVIN_OFFSET for v in w.mTemperature)
        is_left_side = wheel_index % 2 == 0
        if is_left_side:
            return right, centre, left
        return left, centre, right

    def _build_player_wheel_data(self, t_veh: rF2VehicleTelemetry) -> list[WheelData]:
        wheels = []
        for idx, w in enumerate(t_veh.mWheels):
            slip_ratio, slip_angle = self._compute_slip(w)
            inner, middle, outer = self._tread_bands_celsius(w, idx)
            # LMU reports both families, so nothing is substituted here; the
            # carcass reading is the same one that feeds the headline temp.
            temps = resolve_tyre_temps(
                inner=inner,
                middle=middle,
                outer=outer,
                core=float(w.mTireCarcassTemperature) - KELVIN_OFFSET,
            )
            wheels.append(
                WheelData(
                    index=idx,
                    tyre_overall_temp_celsius=float(w.mTireCarcassTemperature) - KELVIN_OFFSET,
                    brake_temp_celsius=float(w.mBrakeTemp) - KELVIN_OFFSET,
                    tyre_pressure_kpa=float(w.mPressure),
                    suspension_travel_mm=self._suspension_compression_mm(
                        raw_deflection_m=float(w.mSuspensionDeflection),
                    ),
                    slip_ratio=slip_ratio,
                    slip_angle_rad=slip_angle,
                    rps=abs(float(w.mRotation) / RAD_PER_REV),
                    tyre_temp_inner_celsius=temps.inner,
                    tyre_temp_middle_celsius=temps.middle,
                    tyre_temp_outer_celsius=temps.outer,
                    tyre_temp_core_celsius=temps.core,
                    # mToe is the wheel's yaw off the car's nose, steering
                    # included, + towards the car's right on either side.
                    steer_angle_rad=-float(w.mToe),
                    load_n=float(w.mSuspForce),
                )
            )
        self._preflight_check("telemetry", wheels[0])
        return wheels

    # Throttle: LMU surfaces TC as a gap between raw and filtered throttle,
    # excluding pit/speed limiting and the rev limiter.
    _AID_CUT_THRESHOLD = 0.05
    _AID_PEDAL_FLOOR = 0.10
    _REV_LIMIT_FRACTION = 0.97

    # ABS is applied downstream of mFilteredBrake, so detect it from a negative
    # slip ratio (lockup) instead.
    _BRAKE_LOCK_SLIP = 0.12
    _AID_SPEED_FLOOR_MS = 8.0

    @classmethod
    def _detect_tc_intervention(cls, t_veh: rF2VehicleTelemetry) -> bool:
        if t_veh.mSpeedLimiter:
            return False
        max_rpm = float(t_veh.mEngineMaxRPM)
        if max_rpm > 0 and float(t_veh.mEngineRPM) >= cls._REV_LIMIT_FRACTION * max_rpm:
            return False
        return (
            float(t_veh.mUnfilteredThrottle) > cls._AID_PEDAL_FLOOR
            and float(t_veh.mUnfilteredThrottle) - float(t_veh.mFilteredThrottle) > cls._AID_CUT_THRESHOLD
        )

    @classmethod
    def _detect_abs_intervention(
        cls, t_veh: rF2VehicleTelemetry, wheels: list[WheelData]
    ) -> bool:
        if float(t_veh.mUnfilteredBrake) <= cls._AID_PEDAL_FLOOR:
            return False
        vel = t_veh.mLocalVel
        speed_ms = math.sqrt(vel.x * vel.x + vel.y * vel.y + vel.z * vel.z)
        if speed_ms < cls._AID_SPEED_FLOOR_MS:
            return False
        return any(w.slip_ratio <= -cls._BRAKE_LOCK_SLIP for w in wheels)

    @staticmethod
    def _average_ride_heights_mm(t_veh: rF2VehicleTelemetry) -> tuple[float, float]:
        front = (float(t_veh.mWheels[0].mRideHeight) + float(t_veh.mWheels[1].mRideHeight)) / 2.0
        rear = (float(t_veh.mWheels[2].mRideHeight) + float(t_veh.mWheels[3].mRideHeight)) / 2.0
        return front * 1000.0, rear * 1000.0

    @staticmethod
    def _suspension_compression_mm(raw_deflection_m: float) -> float:
        return raw_deflection_m * 1000.0

    def _update_player_tyre_age(self, t_veh: rF2VehicleTelemetry, is_in_pit: bool, lap_dist: float, lap_number: int, track_len: float) -> float:
        current_wears = [w.mWear for w in t_veh.mWheels]
        if is_in_pit:
            change_detected = False
            for i in range(4):
                if current_wears[i] > self._last_tyre_wear[i] + 0.1:
                    change_detected = True
                    break
            if change_detected:
                logger.info("LMU Connector: Tyre change detected (Pit), resetting tyre age.")
                self._current_tyre_age_laps = 0.0
        self._last_tyre_wear = current_wears

        dist_delta = 0.0
        if lap_number == self._last_lap_number:
            if lap_dist > self._last_lap_dist:
                dist_delta = lap_dist - self._last_lap_dist
        elif lap_number > self._last_lap_number:
            dist_delta = (track_len - self._last_lap_dist) + lap_dist

        self._last_lap_dist = lap_dist
        self._last_lap_number = lap_number

        if track_len > 0:
            self._current_tyre_age_laps += dist_delta / track_len

        return self._current_tyre_age_laps

    @staticmethod
    def _normalize_track_length(length_m: float) -> float:
        segment = SEGMENT_LENGTH_M
        return math.floor(length_m / segment) * segment

    def _published_track_length(self, info: Any) -> Optional[float]:
        """The scoring buffer's track length, or None when no session is loaded.

        A zeroed mLapDist appears in menus and across pit/garage transitions.
        """
        length_m = info.mLapDist
        if length_m <= 0:
            if not self._no_track_length_logged:
                logger.info("LMU: scoring buffer reports no track length, skipping tick")
                self._no_track_length_logged = True
            return None
        self._no_track_length_logged = False
        return self._normalize_track_length(length_m)

    @staticmethod
    def _car_frame_g(t_veh: rF2VehicleTelemetry) -> tuple[float, float, float]:
        """(longitudinal, lateral, vertical) acceleration in g: + accelerating, + towards the car's left, + upward.

        rF2's local +x is the car's left, +y its top and +z its back, so braking
        reads as +z.
        """
        accel = t_veh.mLocalAccel
        return (
            -float(accel.z) / STANDARD_GRAVITY_MS2,
            float(accel.x) / STANDARD_GRAVITY_MS2,
            float(accel.y) / STANDARD_GRAVITY_MS2,
        )

    @staticmethod
    def _yaw_rate_rad_s(t_veh: rF2VehicleTelemetry) -> float:
        """How fast the car turns, + towards its left; the rF2 header has "+y yaws to the right"."""
        return -float(t_veh.mLocalRot.y)

    @staticmethod
    def _pitch_rate_rad_s(t_veh: rF2VehicleTelemetry) -> float:
        """How fast the nose rises, + nose up: rF2 turns right-handed about its local axes (+y yaws to the right,
        towards local -x), so about +x, the car's left, the nose at local -z rises."""
        return float(t_veh.mLocalRot.x)

    @staticmethod
    def _pitch_rad(world_forward: rF2Vec3) -> float:
        """The nose's angle above the horizon, + nose up: how far the car's world forward direction climbs (world y is
        up)."""
        return math.asin(max(-1.0, min(1.0, float(world_forward.y))))

    @staticmethod
    def _local_to_world(axes: Any, vec: rF2Vec3) -> rF2Vec3:
        """Rotate a vehicle-local vector into world coordinates.

        Per the rF2 header, mOri holds the orientation matrix row-major:
        world_i = dot(mOri[i], local). Callers must apply the connector's
        world convention (negated x, matching ``-mPos.x``) on the result.
        """
        return rF2Vec3(
            axes[0].x * vec.x + axes[0].y * vec.y + axes[0].z * vec.z,
            axes[1].x * vec.x + axes[1].y * vec.y + axes[1].z * vec.z,
            axes[2].x * vec.x + axes[2].y * vec.y + axes[2].z * vec.z,
        )

    def _compute_slip(self, wheel: rF2Wheel) -> tuple[float, float]:
        long_ground = wheel.mLongitudinalGroundVel
        lat_ground = wheel.mLateralGroundVel
        long_patch = wheel.mLongitudinalPatchVel
        lat_patch = wheel.mLateralPatchVel
        
        # LMU's ground velocity components are sign-flipped relative to the
        # travel direction, so both are negated here.
        ground_speed = math.hypot(long_ground, lat_ground)
        if ground_speed < 0.1:
            slip_angle = 0.0
        else:
            slip_angle = math.atan2(-lat_ground, -long_ground)

        # mLongitudinalPatchVel is relative to the road, so slip ratio is that
        # over ground speed: negative is locking, positive is spinning.
        denom = abs(long_ground)
        if denom < 0.1:
            return 0.0, slip_angle
        if math.hypot(long_patch, lat_patch) < 0.1:
            return 0.0, slip_angle
        slip_ratio = long_patch / denom
        return slip_ratio, slip_angle

    def update_state(self) -> None:
        if self._stop_event.is_set():
            return
        with self._state_lock:
            if self.get_game_state() == GameState.DISCONNECTED:
                # _connect owns the DISCONNECTED -> IDLE transition.
                if not self._connect():
                    return

        # Snapshot both buffers; an uninitialized buffer (game starting up) or
        # a writer stalled mid-write skips this tick.
        buffers = self._read_buffers_atomic()
        if buffers is None:
            self._consecutive_read_failures += 1
            if self._consecutive_read_failures == 1:
                logger.warning("LMU: Read failure (%s)", self._buffer_state_diagnostics())
            if self._consecutive_read_failures >= 100:
                logger.warning(
                    "LMU: Too many consecutive read failures (%d), disconnecting. "
                    "Shared memory opened but no valid frame ever arrived (%s) — the "
                    "plugin is present but not publishing telemetry.",
                    self._consecutive_read_failures,
                    self._buffer_state_diagnostics(),
                )
                self._disconnect()
                with self._state_lock:
                    self.transition_to_game_state(GameState.DISCONNECTED, "consecutive read failures")
            return
        telemetry, scoring = buffers
        self._consecutive_read_failures = 0

        # Failures below indicate bad data or parsing bugs and must crash loudly,
        # not masquerade as a disconnect that discards laps.
        if not self._process_session(scoring):
            return
        self._process_drivers(scoring, telemetry)

    def _buffer_state_diagnostics(self) -> str:
        """Describe both live buffers as uninitialized, torn, or ok."""
        def describe(label: str, struct) -> str:
            if struct is None:
                return f"{label}=unmapped"
            begin = struct.mVersionUpdateBegin
            end = struct.mVersionUpdateEnd
            if begin == 0:
                return f"{label}=uninitialized(begin=0,end={end})"
            if begin != end:
                return f"{label}=torn(begin={begin},end={end})"
            return f"{label}=ok(begin={begin},end={end})"

        return " ".join((
            describe("telemetry", self._telemetry_struct),
            describe("scoring", self._scoring_struct),
        ))

    def _connect(self) -> bool:
        """Open the shared-memory maps; returns True when connected.

        Owns the DISCONNECTED -> IDLE transition.
        """
        # Require existing buffers so mmap does not create empty phantom regions.
        telemetry_present = named_mapping_exists(rFactor2Constants.MM_TELEMETRY_FILE_NAME)
        scoring_present = named_mapping_exists(rFactor2Constants.MM_SCORING_FILE_NAME)
        if telemetry_present is not None and not (telemetry_present and scoring_present):
            if not self._connection_failed_logged:
                missing = ", ".join(
                    label
                    for label, present in (("telemetry", telemetry_present), ("scoring", scoring_present))
                    if not present
                )
                logger.warning(
                    "Le Mans Ultimate is running but its shared-memory plugin is not "
                    "publishing (%s buffer not found). Install/enable the rF2/LMU shared "
                    "memory plugin for this LMU build and restart the game. Waiting...",
                    missing,
                )
                self._connection_failed_logged = True
            return False

        try:
            self._telemetry_map = mmap.mmap(-1, ctypes.sizeof(rF2Telemetry), rFactor2Constants.MM_TELEMETRY_FILE_NAME)
            self._scoring_map = mmap.mmap(-1, ctypes.sizeof(rF2Scoring), rFactor2Constants.MM_SCORING_FILE_NAME)
        except OSError as e:
            if self._telemetry_map is not None:
                self._telemetry_map.close()
                self._telemetry_map = None
            if not self._connection_failed_logged:
                logger.info("Waiting for Le Mans Ultimate (shared memory not available: %s)...", e)
                self._connection_failed_logged = True
            return False

        self._telemetry_struct = rF2Telemetry.from_buffer(self._telemetry_map)
        self._scoring_struct = rF2Scoring.from_buffer(self._scoring_map)

        self._connection_failed_logged = False
        logger.info("Connected to Le Mans Ultimate shared memory")
        with self._state_lock:
            self.transition_to_game_state(GameState.IDLE, "shared memory opened")
        return True

    def _disconnect(self):
        self._consecutive_read_failures = 0

        # Drop the from_buffer exports so the maps close cleanly.
        self._telemetry_struct = None
        self._scoring_struct = None

        if self._telemetry_map:
            self._telemetry_map.close()
        if self._scoring_map:
            self._scoring_map.close()
        self._telemetry_map = None
        self._scoring_map = None
        self._last_player_telemetry = None
        self._last_known_player_id = None
        self._pending_session = None
        self._missing_player_telemetry_logged = False
        self._missing_player_info_from_scoring_logged = False
        self._last_missing_player_info_from_scoring_error = None
        self._player_identity_debug_logged = False
        self._player_base_payload_debug_logged = False
        self._driver_cache_by_id.clear()
        self._vehicle_driver_identity.clear()
        self._on_session_reset()
        logger.info("Disconnected from LMU shared memory")

    @staticmethod
    def _read_buffer_snapshot(live_struct):
        """Copy one shared-memory buffer once the writer is between writes.

        The rF2 plugin brackets writes with mVersionUpdateBegin/End; copies are
        consistent when both match and begin did not move during the copy.
        Returns None when uninitialized or still torn after TORN_WRITE_WAIT_S.
        """
        struct_type = type(live_struct)
        deadline = time.perf_counter() + TORN_WRITE_WAIT_S
        while True:
            begin = live_struct.mVersionUpdateBegin
            if begin == 0:
                # The plugin has not produced a frame yet.
                return None
            if live_struct.mVersionUpdateEnd == begin:
                snapshot = struct_type.from_buffer_copy(live_struct)
                if (
                    snapshot.mVersionUpdateEnd == begin
                    and live_struct.mVersionUpdateBegin == begin
                ):
                    return snapshot
            if time.perf_counter() >= deadline:
                return None
            time.sleep(TORN_WRITE_POLL_S)

    def _read_buffers_atomic(self) -> Optional[tuple[rF2Telemetry, rF2Scoring]]:
        """Snapshot both buffers out of the mmap with torn-write detection.

        Returns copies that never alias the shared memory, or None when either
        buffer could not be read consistently this tick.
        """
        if self._telemetry_struct is None or self._scoring_struct is None:
            return None

        telemetry = self._read_buffer_snapshot(self._telemetry_struct)
        if telemetry is None:
            return None
        scoring = self._read_buffer_snapshot(self._scoring_struct)
        if scoring is None:
            return None
        return telemetry, scoring

    def _process_session(self, scoring: rF2Scoring) -> bool:
        """Fold one scoring frame into the lifecycle and emit the session.

        Lifecycle decisions belong to SessionLifecycle; this method reads raw
        scoring fields into a SessionObservation and acts on the snapshot.
        """
        info = scoring.mScoringInfo

        # Must run before the unchanged-buffer shortcut below, which would
        # otherwise skip detachment detection.
        if self._session_detached(scoring):
            return False

        # Skip unchanged scoring frames once a session and receiver exist.
        scoring_version = scoring.mVersionUpdateEnd
        if (
            self._session_id is not None
            and self._last_scoring_version == scoring_version
            and self._telemetry_receiver is not None
        ):
            return True
        self._last_scoring_version = scoring_version

        # Run before early returns so race-length transitions are not missed.
        self._log_race_length_diagnostics(info)

        track_length = self._published_track_length(info)
        if track_length is None:
            return False

        # LMU briefly publishes an empty re-initialised scoring buffer during
        # pit/garage transitions; skip it before the lifecycle acts.
        if info.mNumVehicles <= 0:
            if not self._empty_scoring_logged:
                logger.info("LMU: scoring buffer reports no vehicles, skipping tick")
                self._empty_scoring_logged = True
            return False
        self._empty_scoring_logged = False

        observation = self._build_observation(scoring)
        snapshot = self._lifecycle.observe(observation)

        if snapshot.ended_session_id is not None:
            # End the outgoing session before announcing a new one.
            self._session_manager.emit_session_end(snapshot.ended_session_id, self)

        if snapshot.clock_rebase_s:
            # Bridge sim-side clock rebases (pit/garage screen) for continuity.
            self._session_clock_offset_s += snapshot.clock_rebase_s
            logger.info(
                "LMU: bridging session clock rebase of %.3fs (offset=%.3fs)",
                snapshot.clock_rebase_s,
                self._session_clock_offset_s,
            )

        if snapshot.is_new_session:
            logger.info(
                "LMU session change detected: scoring_info=%s",
                self._snapshot_scoring_info(info),
            )
            self.reset_session_state()
            # Clearing player telemetry invalidates ACTIVE; drop to LOADED so
            # the new session's first player frame re-emits it with compounds.
            discarded_player_telemetry = self._last_player_telemetry is not None
            self._clear_player_state("session changed")
            self._driver_cache_by_id.clear()
            self._vehicle_driver_identity.clear()
            if discarded_player_telemetry and self.get_game_state() == GameState.ACTIVE:
                self.transition_to_game_state(
                    GameState.LOADED, "session changed: awaiting player telemetry"
                )
        self._session_id = snapshot.session_id

        if not snapshot.status.is_live:
            # No session to publish: menus, loading, a finished session the sim
            # is still republishing, or the player having left for the monitor.
            if self.get_game_state() in (GameState.ACTIVE, GameState.LOADED):
                self._enter_inactive_state("session no longer live")
            return False

        state = self.get_game_state()
        if state == GameState.IDLE:
            self.transition_to_game_state(GameState.LOADED, "scoring data available")
            state = self.get_game_state()
        if state in (GameState.LOADED, GameState.ACTIVE):
            self._maybe_create_telemetry_receiver(track_length)

        wetness = int(info.mAvgPathWetness * 100)
        track_temp = info.mTrackTemp
        air_temp = info.mAmbientTemp

        race_type, session_total, session_progress, time_remaining = self._resolve_race_length(
            info, snapshot.status
        )

        player_identity = self._resolve_player_identity(scoring)
        if player_identity is None:
            # Player's car absent from scoring yet; retry on the next frame.
            return False
        player_name, car_name, class_label = player_identity

        session = TelemetrySession(
            session_id=snapshot.session_id,
            simulator_name=self.GAME_NAME,
            track_name=self._decode_string(info.mTrackName),
            track_length_meters=track_length,
            status=snapshot.status,
            flag=self._map_flag(info.mGamePhase, info.mYellowFlagState),
            session_time_seconds=info.mCurrentET,
            track_wetness_bucket=bucket_wetness(wetness),
            # mAvgPathWetness is unverified in the garage; treat 0 as unknown.
            track_wetness_percent=float(wetness),
            track_temp_bucket=bucket_temperature(track_temp),
            player_car_name=car_name,
            player_car_class=class_label,
            player_name=player_name,
            driver_roster=self._build_driver_roster(scoring),
            total_laps=info.mMaxLaps if race_type == RaceType.LAP else None,
            time_remaining_seconds=time_remaining,
            leader_lap=self._leader_lap,
            race_type=race_type,
            session_progress=session_progress,
            session_total=session_total,
            # mInPits also covers the garage after telemetry goes quiet.
            show_overlay=not observation.player_in_pit,
            cars_collide=self._cars_collide(snapshot.status.session_type),
        )
        self._pending_session = session

        player_for_emit = self._last_player_telemetry if self._player_telemetry_ready() else None
        if state in (GameState.LOADED, GameState.ACTIVE):
            self.emit_session(session, player_for_emit)
            self.emit_weather(wetness, air_temp, track_temp)

        return True

    def _cars_collide(self, session_type: SessionType) -> bool:
        """The game's session settings say whether practice or qualifying is private.

        Until they have been read, or with the REST server off, LMU has no
        stated answer and the cars are taken as solid.
        """
        stated = self._cars_collide_probe.poll(session_type)
        return True if stated is None else stated

    def _build_observation(self, scoring: rF2Scoring) -> SessionObservation:
        """Read one frame's raw signals into the lifecycle's input type."""
        info = scoring.mScoringInfo
        run_state = self._map_run_state(info.mGamePhase)
        player_vehicle = self._find_player_vehicle(scoring)

        # Laps completed from scoring only (telemetry mLapNumber is the lap
        # being run, one higher).
        player_lap_number = None if player_vehicle is None else int(player_vehicle.mTotalLaps)

        field_max_lap = max(
            (
                int(scoring.mVehicles[i].mTotalLaps)
                for i in range(info.mNumVehicles)
                if scoring.mVehicles[i].mID != -1
            ),
            default=0,
        )

        player_finished = None
        if player_vehicle is not None:
            player_finished = int(player_vehicle.mFinishStatus) != 0
            if run_state is SessionRunState.FINISHED:
                # Logged only: mFinishStatus encoding is unconfirmed against the
                # vendor header, so do not use it for session-exit decisions.
                logger.info(
                    "LMU checkered diag: mFinishStatus=%s player_finished=%s lap=%s in_pit=%s",
                    int(player_vehicle.mFinishStatus),
                    player_finished,
                    player_lap_number,
                    bool(player_vehicle.mInPits == 1),
                )

        return SessionObservation(
            session_key=self._build_session_key(self._decode_string(info.mTrackName), info.mSession),
            host_key=self._build_host_key(info),
            session_type=self._map_session_type(info.mSession),
            run_state=run_state,
            flag=self._map_flag(info.mGamePhase, info.mYellowFlagState),
            session_clock_s=info.mCurrentET,
            field_max_lap=field_max_lap,
            # Presence means the player's car is in the session, not that the
            # player is driving; mInRealtime is the cockpit flag.
            player_present=player_vehicle is not None,
            player_lap_number=player_lap_number,
            player_in_pit=bool(player_vehicle is not None and player_vehicle.mInPits == 1),
            player_is_leader=bool(player_vehicle is not None and player_vehicle.mPlace == 1),
            player_finished=player_finished,
        )

    def _find_player_vehicle(self, scoring: rF2Scoring) -> Optional[rF2VehicleScoring]:
        info = scoring.mScoringInfo
        for i in range(info.mNumVehicles):
            s_veh = scoring.mVehicles[i]
            if s_veh.mID == -1:
                continue
            if self._is_player_vehicle(s_veh):
                return s_veh
        return None

    def _resolve_player_identity(self, scoring: rF2Scoring) -> Optional[tuple[str, str, str]]:
        if self._last_player_telemetry is not None:
            return (
                self._last_player_telemetry.driver_name,
                self._last_player_telemetry.car_name,
                self._last_player_telemetry.class_label,
            )
        try:
            identity = self._extract_player_info_from_scoring(scoring)
        except ValueError as exc:
            reason = str(exc)
            if self._last_missing_player_info_from_scoring_error != reason:
                logger.warning("LMU: Could not extract player info from scoring: %s", reason)
                self._last_missing_player_info_from_scoring_error = reason
            return None
        self._last_missing_player_info_from_scoring_error = None
        return identity

    def _process_drivers(self, scoring: rF2Scoring, telemetry: rF2Telemetry):
        num_vehicles = scoring.mScoringInfo.mNumVehicles
        track_len = self._published_track_length(scoring.mScoringInfo)
        if track_len is None:
            return

        # The whole telemetry buffer updates atomically, so an unchanged
        # version means every frame in it is a duplicate.
        if telemetry.mVersionUpdateEnd == self._last_telemetry_version:
            return
        self._last_telemetry_version = telemetry.mVersionUpdateEnd
        vehicle_count_changed = num_vehicles != self._last_num_vehicles
        
        state = self.get_game_state()
        
        telemetry_map = {}
        for i in range(telemetry.mNumVehicles):
            veh = telemetry.mVehicles[i]
            telemetry_map[veh.mID] = veh

        telemetry_batch = []
        flag_yellow = (scoring.mScoringInfo.mYellowFlagState != rF2YellowFlagState.NoFlag)
        active_vehicle_ids: set[int] = set()
        active_driver_ids: dict[str, int] = {}
        player_driver_ids: set[str] = set()
        previous_player_id = self._last_known_player_id

        # Hoist the registry once per frame; get_driver_index() takes the lock.
        receiver = self._telemetry_receiver
        driver_index = receiver.registry if receiver is not None else None


        for i in range(num_vehicles):
            s_veh = scoring.mVehicles[i]

            if s_veh.mID == -1:
                continue

            active_vehicle_ids.add(s_veh.mID)
            previous_identity = self._vehicle_driver_identity.get(s_veh.mID)
            driver_id = self._get_driver_id(s_veh)
            if previous_identity is not None and previous_identity[1] != driver_id:
                old_driver_id = previous_identity[1]
                old_cache = self._driver_cache_by_id.get(old_driver_id)
                if old_cache is not None and old_cache.vehicle_id == s_veh.mID:
                    self._driver_cache_by_id.pop(old_driver_id, None)
            existing_vehicle = active_driver_ids.get(driver_id)
            if existing_vehicle is not None and existing_vehicle != s_veh.mID:
                raise ValueError(
                    "LMU duplicate driver name detected: "
                    f"driver={driver_id} vehicle_ids={existing_vehicle},{s_veh.mID}"
                )
            active_driver_ids[driver_id] = s_veh.mID

            t_veh = telemetry_map.get(s_veh.mID)
            is_player = self._is_player_vehicle(s_veh)
            if (s_veh.mIsPlayer == 1) != (s_veh.mControl == rF2Control.Player):
                logger.debug(
                    "LMU: player flag mismatch id=%s mIsPlayer=%s mControl=%s",
                    s_veh.mID,
                    s_veh.mIsPlayer,
                    s_veh.mControl,
                )
            if is_player:
                player_driver_ids.add(driver_id)
                if not self._player_identity_debug_logged:
                    logger.debug(
                        "LMU player identity: driver_id=%s scoring_driver_name=%s scoring_player_name=%s vehicle_name=%s vehicle_class=%s",
                        driver_id,
                        self._decode_string(s_veh.mDriverName),
                        self._decode_string(scoring.mScoringInfo.mPlayerName),
                        self._decode_string(s_veh.mVehicleName),
                        self._decode_string(s_veh.mVehicleClass),
                    )
                    self._player_identity_debug_logged = True
            
            if not t_veh:
                state = self.get_game_state()
                if is_player:
                    if not self._missing_player_telemetry_logged:
                        logger.warning("LMU missing player telemetry entry for vehicle id=%s; waiting for player telemetry", s_veh.mID)
                        self._missing_player_telemetry_logged = True
                    continue
                else:
                    logger.debug("LMU missing telemetry entry for vehicle id=%s (likely disconnected), skipping", s_veh.mID)
                    continue

            driver_cache = self._get_driver_cache(driver_id, s_veh.mID)
            metadata = self._get_driver_metadata(driver_cache, s_veh)

            pos_x = -t_veh.mPos.x
            pos_y = t_veh.mPos.y
            pos_z = t_veh.mPos.z
            # session_time_s must stay continuous across sim-side clock
            # rebases (garage transitions), so the raw telemetry clock is
            # bridged by the offset. Raw-vs-raw differences (lap timing,
            # time remaining) stay on the unbridged clock.
            raw_elapsed_s = t_veh.mElapsedTime
            current_et = raw_elapsed_s + self._session_clock_offset_s
            lap_start_et = t_veh.mLapStartET
            lap_number = t_veh.mLapNumber
            
            if s_veh.mPlace == 1:
                self._leader_lap = lap_number

            if driver_index is None:
                raise RuntimeError("Telemetry receiver not active - cannot access driver index")
            last_driver_telemetry = driver_index.get(driver_id)
            if last_driver_telemetry is not None:
                dt = current_et - last_driver_telemetry.session_time_s
                if dt <= 0:
                    continue

            driver_id_key = driver_id

            # x negated like the position (pos_x = -mPos.x).
            world_vel = self._local_to_world(t_veh.mOri, t_veh.mLocalVel)
            vel_x = -world_vel.x
            vel_y = world_vel.y
            vel_z = world_vel.z
            speed_ms = math.sqrt(vel_x * vel_x + vel_y * vel_y + vel_z * vel_z)
            speed_kph = speed_ms * 3.6

            # lap_distance is interpolated frame-by-frame and rebased whenever
            # the slower scoring buffer publishes a new value.
            scoring_lap_dist = max(0.0, s_veh.mLapDist)

            last_scoring_dist = driver_cache.last_scoring_lap_dist
            last_interpolated_dist = driver_cache.last_interpolated_lap_dist
            last_telem_time = driver_cache.last_session_time
            lap = driver_cache.observe_lap(lap_number, lap_start_et, raw_elapsed_s)

            # Reset interpolation on lap change to avoid carrying last-lap distance into segment 0.
            if lap.moved_on:
                lap_dist = 0.0
                driver_cache.last_scoring_lap_dist = scoring_lap_dist
            elif last_scoring_dist is None or scoring_lap_dist != last_scoring_dist:
                lap_dist = scoring_lap_dist
                driver_cache.last_scoring_lap_dist = scoring_lap_dist
            elif last_interpolated_dist is not None and last_telem_time is not None:
                time_delta = current_et - last_telem_time
                distance_traveled = speed_ms * time_delta
                lap_dist = last_interpolated_dist + distance_traveled

                if lap_dist > track_len:
                    lap_dist = scoring_lap_dist
                    driver_cache.last_scoring_lap_dist = scoring_lap_dist
            else:
                lap_dist = scoring_lap_dist
                driver_cache.last_scoring_lap_dist = scoring_lap_dist

            driver_cache.last_interpolated_lap_dist = lap_dist

            lap_progress = min(1.0, max(0.0, lap_dist / track_len))

            session_time_remaining_s = None
            if scoring.mScoringInfo.mEndET < NO_END_TIME_SENTINEL_S:
                session_time_remaining_s = scoring.mScoringInfo.mEndET - raw_elapsed_s

            out_track_limit = _exceeds_track_limits(s_veh)

            # mCountLapFlag doesn't work in practice sessions
            is_valid = not out_track_limit
            is_in_pit = (s_veh.mInPits == 1)
            base_telemetry_data = {
                "driver_id": driver_id_key,
                "driver_name": driver_id_key,
                "is_player": is_player,
                "car_name": metadata.car_name,
                "class_uuid": metadata.class_uuid,
                "class_label": metadata.vehicle_class,
                "position_x": pos_x,
                "position_y": pos_y,
                "position_z": pos_z,
                "speed_kph": speed_kph,
                "lap_progress": lap_progress,
                "lap_distance_meters": lap_dist,
                "lap_number": lap_number,
                "is_valid_lap": is_valid,
                "is_in_pit": is_in_pit,
                "time_from_lap_start_ms": lap.time_into_lap_s * 1000.0,
                "session_time_s": current_et,
                "session_time_remaining_s": session_time_remaining_s,
                "velocity_x": vel_x,
                "velocity_y": vel_y,
                "velocity_z": vel_z,
                "race_position": s_veh.mPlace,
                "out_track_limit": out_track_limit,
                "wheel_compounds": self._get_wheel_compounds(driver_cache, t_veh),
            }
            if is_player and not self._player_base_payload_debug_logged:
                logger.debug(
                    "LMU player telemetry base payload keys=%s",
                    sorted(base_telemetry_data.keys()),
                )
                self._player_base_payload_debug_logged = True

            if is_player:
                rpm_value = int(t_veh.mEngineRPM)
                front_ride_height_mm, rear_ride_height_mm = self._average_ride_heights_mm(t_veh)

                # Car forward direction: rF2 local forward is -z (local +z points
                # out the back). Rotate into world via mOri, then apply the same
                # x-negation the connector uses for velocity (vel_x = -world_vel.x)
                # so heading shares the velocity_x/velocity_z frame.
                world_forward = self._local_to_world(t_veh.mOri, rF2Vec3(0.0, 0.0, -1.0))

                # Brake-lockup detection reads the same per-wheel slip the frame
                # carries, so build the wheels once and share them.
                wheel_data = self._build_player_wheel_data(t_veh)
                longitudinal_g, lateral_g, vertical_g = self._car_frame_g(t_veh)

                base_telemetry_data.update({
                    "throttle": float(t_veh.mUnfilteredThrottle),
                    "brake": float(t_veh.mUnfilteredBrake),
                    "clutch": float(t_veh.mUnfilteredClutch),
                    "abs_active": self._detect_abs_intervention(t_veh, wheel_data),
                    "tc_active": self._detect_tc_intervention(t_veh),
                    "rpm": max(0, rpm_value),
                    "gear": int(t_veh.mGear),
                    "fuel_liters": t_veh.mFuel,
                    "fuel_capacity_liters": t_veh.mFuelCapacity,
                    "wheels": wheel_data,
                    "ride_height_front_mm": front_ride_height_mm,
                    "ride_height_rear_mm": rear_ride_height_mm,
                    "heading_x": -world_forward.x,
                    "heading_z": world_forward.z,
                    "longitudinal_g": longitudinal_g,
                    "lateral_g": lateral_g,
                    "vertical_g": vertical_g,
                    "yaw_rate_rad_s": self._yaw_rate_rad_s(t_veh),
                    "pitch_rate_rad_s": self._pitch_rate_rad_s(t_veh),
                    "pitch_rad": self._pitch_rad(world_forward),
                    "current_tyre_age_laps": self._update_player_tyre_age(t_veh, is_in_pit, lap_dist, lap_number, track_len),
                })

                dt = PlayerTelemetry(**base_telemetry_data)
                if state == GameState.LOADED:
                    self._preflight_check("telemetry", dt)
                logger.debug(
                    "LMU player telemetry built driver_id=%s driver_name=%s",
                    dt.driver_id,
                    dt.driver_name,
                )
                self._last_player_telemetry = dt
                self._last_known_player_id = dt.driver_id
                self._missing_player_telemetry_logged = False
                
            else:
                dt = DriverTelemetry(**base_telemetry_data)
                if state == GameState.LOADED:
                    self._preflight_check("scoring", dt)

            # Promote to ACTIVE once player telemetry validates. A finished
            # session the sim is still republishing reports NO_SESSION from the
            # lifecycle, so _process_session returns before this code can run.
            if (
                state == GameState.LOADED
                and is_player
                and self._player_telemetry_ready()
            ):
                 self.transition_to_game_state(GameState.ACTIVE, "player telemetry validated")
                 state = self.get_game_state()
                 # Re-emit with player data to update compounds
                 if self._pending_session:
                      self.emit_session(self._pending_session, dt)

            if state == GameState.ACTIVE:
                driver_cache.last_session_time = current_et

                telemetry_batch.append((dt, driver_cache.previous_lap_time_s))

        if vehicle_count_changed:
            self._prune_driver_cache(active_vehicle_ids)
            self._last_num_vehicles = num_vehicles
            logger.info(
                "LMU: Vehicle count changed to %s, pruned driver caches to %s active vehicles",
                num_vehicles,
                len(active_vehicle_ids),
            )

        self._detect_player_identity_loss(previous_player_id, active_driver_ids, player_driver_ids)
        state = self.get_game_state()
        if telemetry_batch and state == GameState.ACTIVE:
            with self._state_lock:
                session = self._session_manager.get_current_session()
                for dt, last_lap_time in telemetry_batch:
                    is_player = dt.is_player
                    if is_player:
                        if not isinstance(dt, PlayerTelemetry):
                            raise TypeError(f"Player telemetry must be PlayerTelemetry, got {type(dt).__name__}")
                        self._ingest_player_frame(
                            telemetry=dt,
                            flag_yellow=flag_yellow,
                            flag_other=False,
                            lap_time_seconds=last_lap_time,
                            session=session,
                            session_state_manager=self._session_manager,
                        )
                    else:
                        self._ingest_driver_frame(
                            telemetry=dt,
                            flag_yellow=flag_yellow,
                            flag_other=False,
                            lap_time_seconds=last_lap_time,
                            session=session,
                        )

    def _decode_string(self, c_array) -> str:
        raw = c_array if isinstance(c_array, (bytes, bytearray)) else bytes(c_array)
        head = raw.partition(b'\0')[0]
        try:
            return head.decode('utf-8').strip()
        except UnicodeDecodeError:
            return head.decode('latin-1', errors='replace').strip()

    def _resolve_race_length(
        self, info: rF2ScoringInfo, status: SessionStatus
    ) -> tuple[RaceType, Optional[float], float, Optional[float]]:
        """Resolve (race_type, session_total, session_progress, time_remaining).

        mEndET is valid only once the session clock runs; before that the REST
        server supplies the scheduled length. The REST probe returns None on its
        first poll, so callers must tolerate one unknown length.
        """
        current_et = info.mCurrentET
        end_et = info.mEndET

        time_remaining = None
        if current_et < end_et < NO_END_TIME_SENTINEL_S:
            time_remaining = end_et - current_et

        # mMaxLaps <= 0 means timed-only, not a zero-lap race.
        if 0 < info.mMaxLaps < UNLIMITED_LAPS_THRESHOLD:
            if self._last_player_telemetry is not None:
                session_progress = float(self._last_player_telemetry.lap_number)
            elif self._leader_lap is not None:
                session_progress = float(self._leader_lap)
            else:
                session_progress = 0.0
            return RaceType.LAP, float(info.mMaxLaps), session_progress, time_remaining

        # The REST length is the fallback for every stage: mEndET can still be
        # garbage during the formation lap.
        scheduled_total = self._race_length_probe.poll(status.session_type)

        if status.is_pre:
            # The session clock has not started: the whole session remains, and
            # the preamble's mCurrentET (grid-walk seconds) is not progress.
            return RaceType.TIME, scheduled_total, 0.0, scheduled_total

        if MIN_SESSION_TOTAL_SECONDS <= end_et < NO_END_TIME_SENTINEL_S:
            return RaceType.TIME, end_et, current_et, time_remaining

        # Unusable end time: fall back to the scheduled length rather than 0.0.
        return RaceType.TIME, scheduled_total, current_et, time_remaining

    # Scoring fields logged alongside race length; mCurrentET is excluded since it
    # advances every frame.
    _RACE_LENGTH_DIAG_FIELDS = (
        "mSession",
        "mGamePhase",
        "mYellowFlagState",
        "mStartLight",
        "mNumRedLights",
        "mInRealtime",
        "mMaxLaps",
        "mEndET",
        "mStartET",
        "mNumVehicles",
    )

    def _log_race_length_diagnostics(self, info: rF2ScoringInfo) -> None:
        """Log the scoring fields that drive race length every scoring frame."""
        logger.info(
            "LMU race-length diag: %s",
            {name: getattr(info, name) for name in self._RACE_LENGTH_DIAG_FIELDS},
        )

    def _snapshot_scoring_info(self, info: rF2ScoringInfo) -> dict[str, object]:
        snapshot: dict[str, object] = {}
        for name, _ in info._fields_:
            snapshot[name] = self._format_scoring_value(name, getattr(info, name))
        return snapshot

    def _format_scoring_value(self, name: str, value: object) -> object:
        if isinstance(value, rF2Vec3):
            return {"x": value.x, "y": value.y, "z": value.z}
        if isinstance(value, ctypes.Array):
            element_type = value._type_
            if element_type is ctypes.c_ubyte:
                raw = bytes(value)
                if name in {"mTrackName", "mPlayerName", "mPlrFileName", "mServerName"}:
                    return self._decode_string(raw)
                if len(raw) <= 16:
                    return list(raw)
                return raw.hex()
            return list(value)
        return value

    def _map_session_type(self, session_idx: int) -> SessionType:
        """mSession -> discipline; test day and warm-up map to practice."""
        if 0 <= session_idx <= 4:
            return SessionType.PRACTICE
        if 5 <= session_idx <= 8:
            return SessionType.QUALIFYING
        if session_idx == 9:
            return SessionType.PRACTICE
        if 10 <= session_idx <= 13:
            return SessionType.RACE
        raise ValueError(f"LMU unknown mSession: {session_idx}")

    @staticmethod
    def _map_run_state(phase: int) -> Optional[SessionRunState]:
        """mGamePhase -> whether the session is under way.

        Pre-start phases are NOT_STARTED in every discipline; Formation is
        RUNNING; PausedOrHeartbeat returns None so the lifecycle holds its stage.
        """
        if phase in (
            rF2GamePhase.Garage,
            rF2GamePhase.WarmUp,
            rF2GamePhase.GridWalk,
            rF2GamePhase.Countdown,
        ):
            return SessionRunState.NOT_STARTED
        if phase in (
            rF2GamePhase.Formation,
            rF2GamePhase.GreenFlag,
            rF2GamePhase.FullCourseYellow,
            rF2GamePhase.SessionStopped,
        ):
            return SessionRunState.RUNNING
        if phase == rF2GamePhase.SessionOver:
            return SessionRunState.FINISHED
        if phase == rF2GamePhase.PausedOrHeartbeat:
            return None
        raise ValueError(f"LMU unknown mGamePhase: {phase}")

    @staticmethod
    def _map_flag(phase: int, yellow_state: int) -> SessionFlag:
        """mGamePhase + mYellowFlagState -> flag shown; pre-start phases report NONE."""
        if phase in (
            rF2GamePhase.Garage,
            rF2GamePhase.WarmUp,
            rF2GamePhase.GridWalk,
            rF2GamePhase.Countdown,
            rF2GamePhase.SessionOver,
        ):
            return SessionFlag.NONE
        if phase == rF2GamePhase.Formation:
            return SessionFlag.YELLOW
        if phase == rF2GamePhase.GreenFlag:
            if yellow_state in (rF2YellowFlagState.NoFlag, rF2YellowFlagState.Invalid):
                return SessionFlag.GREEN
            return SessionFlag.YELLOW
        if phase == rF2GamePhase.FullCourseYellow:
            return SessionFlag.YELLOW
        if phase == rF2GamePhase.SessionStopped:
            return SessionFlag.RED
        if phase == rF2GamePhase.PausedOrHeartbeat:
            return SessionFlag.PAUSED
        raise ValueError(f"LMU unknown mGamePhase: {phase}")


