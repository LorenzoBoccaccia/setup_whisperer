# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

import logging

from models.core import GameState
import os
import mmap
import ctypes
import math
from dataclasses import asdict
from typing import Dict, List, Optional, Tuple
from uuid import NAMESPACE_DNS, UUID, uuid5

from game_monitor.connectors.assetto_corsa.memory_layout import ACStatic
from game_monitor.connectors.assetto_corsa.tyre_temps import read_tyre_temps
from game_monitor.connectors.assetto_corsa_competizione.memory_layout import ACCGraphics, ACCPhysics
from game_monitor.connectors.tracking_connector import TrackingConnector
from models.core.aero_stall_source import AeroStallFromCompression
from models.core.game_quirks import (
    TYRE_SURFACE_TEMPS_UNAVAILABLE,
    CapabilityLatch,
    GameQuirk,
)
from models.telemetry.car_axes import axis_angle_off_nose
from models.telemetry.kunos import clutch_from_kunos, describes_a_car, gear_from_kunos
from utils.constants import SEGMENT_LENGTH_M
from storage.lap_recordings import LapRecordings
from voice.voice_client import VoiceClient
from models.session import (
    RaceType,
    SessionDriverEntry,
    SessionFlag,
    SessionObservation,
    SessionRunState,
    SessionType,
    TelemetrySession,
)
from models.telemetry import (
    DriverTelemetry,
    PlayerTelemetry,
    WheelCompoundData,
    WheelData,
)
from game_monitor.events.buckets import bucket_temperature, bucket_wetness
from .udp_high_level_listener import (
    CarInfo,
    CarLocationType,
    DriverInfo,
    GameInfo,
    GameStatus,
    RealtimeCarUpdate,
    RealtimeUpdate,
    TrackData,
    UDPHighLevelListener,
)
from .udp_low_level_listener import UDPLowLevelListener, load_broadcasting_config

logger = logging.getLogger(__name__)

PSI_TO_KPA = 6.894757
RAD_PER_REV = 2.0 * math.pi
# ACC shares the Kunos shared-memory heading convention with AC: physics.heading
# negated gives the atan2(velocity_x, velocity_z) yaw frame.
HEADING_X_SIGN = -1.0
MIN_SESSION_TOTAL_SECONDS = 300.0
# A raw lap-time regression smaller than this is a reordered/stale UDP
# datagram; the genuine lap-line wrap rewinds by a whole lap time.
STALE_PACKET_MAX_REGRESSION_MS = 2000

# rideHeight is "not used by ACC"; suspensionTravel is the one live per-corner
# height signal, with no stroke published to measure it against.
ACC_RIDE_HEIGHT_FROM_SUSPENSION = GameQuirk(
    code="ride-height-from-suspension-travel",
    description=(
        "Publishes no ride height, so the front and rear ride heights here are "
        "each axle's suspension travel, negated: rake and heave levels sit on an "
        "unknown static height and their changes leave out tyre deflection. Read "
        "them by how they move between phases, not by their values."
    ),
)

# ACC publishes no load at any corner (wheelLoad reads 0 while driving), so an
# aero stall can only be assumed from how far an axle compresses. The marks are
# guesses: GT3 from a BMW M4 GT3 at Spa, GT4 with no data behind it.
ACC_AERO_STALL_SOURCE = AeroStallFromCompression(travel_mm=(("gt3", 40.0, 50.0), ("gt4", 50.0, 60.0)))
ACC_AERO_STALL_ASSUMED = GameQuirk(
    code="aero-stall-assumed-from-compression",
    description=(
        "Publishes no load at any corner, so an aero stall here is assumed, not measured: the car is flagged "
        "where either axle's mean suspension travel passes a fixed mark for the car's class ("
        + "; ".join(f"{label.upper()}: front {front:.0f} mm, rear {rear:.0f} mm" for label, front, rear in ACC_AERO_STALL_SOURCE.travel_mm)
        + "). The marks are guesses, not taken from the car, and other classes get no estimate."
    ),
)


def _driver_name(car: CarInfo, driver_index: int) -> str:
    """The name the entry list gives the car's driver at this index."""
    if not 0 <= driver_index < len(car.drivers):
        raise ValueError(f"ACC car {car.car_index} has no driver {driver_index} in its entry list")
    driver = car.drivers[driver_index]
    name = f"{driver.first_name.strip()} {driver.last_name.strip()}".strip()
    if not name:
        raise ValueError(f"ACC car {car.car_index} driver {driver_index} has no name in its entry list")
    return name


class AssettoCorsaCompetizioneConnector(TrackingConnector):
    GAME_NAME = "Assetto Corsa Competizione"
    SIMULATOR_NAME = GAME_NAME
    STATIC_QUIRKS = (ACC_RIDE_HEIGHT_FROM_SUSPENSION, ACC_AERO_STALL_ASSUMED)
    AERO_STALL_SOURCE = ACC_AERO_STALL_SOURCE
    PROCESS_NAME = "AC2-Win64-Shipping.exe"
    # Pre-flight gate: the player frame fuses shared memory and UDP, so both are
    # gated; opponent DriverTelemetry is not (solo sessions produce none).
    _required_validations = {
        "shared_memory": {PlayerTelemetry, WheelCompoundData, WheelData},
        "udp_realtime": {PlayerTelemetry},
    }
    # ACC UDP broadcasts car_model_type as a byte. Map it to canonical model names.
    CAR_MODEL_MAP: Dict[int, str] = {
        0: "Porsche 991 GT3",
        1: "Mercedes AMG GT3",
        2: "Ferrari 488 GT3",
        3: "Audi R8 GT3 2015",
        4: "Lamborghini Huracan GT3",
        5: "McLaren 650s GT3",
        6: "Nissan GT-R Nismo GT3 2018",
        7: "BMW M6 GT3",
        8: "Bentley Continental GT3 2018",
        9: "Porsche 991 II GT3 Cup",
        10: "Nissan GT-R Nismo GT3 2015",
        11: "Bentley Continental GT3 2015",
        12: "Aston Martin Vantage V12 GT3",
        13: "Lamborghini Gallardo R-EX",
        14: "Jaguar G3",
        15: "Lexus RC F GT3",
        16: "Lamborghini Huracan Evo 2019",
        17: "Honda NSX GT3",
        18: "Lamborghini Huracan SuperTrofeo",
        19: "Audi R8 LMS Evo 2019",
        20: "Aston Martin Vantage V8 2019",
        21: "Honda NSX Evo 2019",
        22: "McLaren 720S GT3 Special",
        23: "Porsche 991 II GT3 R 2019",
        24: "Ferrari 488 GT3 Evo",
        25: "Mercedes AMG GT3 2020",
        26: "Ferrari 488 GT3 Challenge Evo",
        27: "BMW M2 CS Racing",
        28: "Porsche 911 GT3 Cup (Type 992)",
        29: "Lamborghini Huracan Super Trofeo EVO 2",
        30: "BMW M4 GT3",
        31: "Audi R8 LMS GT3 EVO II",
        32: "Ferrari 296 GT3",
        33: "Lamborghini Huracan GT3 EVO 2",
        34: "Porsche 992 GT3 R",
        35: "McLaren 720S GT3 Evo 2023",
        36: "Ford Mustang GT3",
        50: "Alpine A1110 GT4",
        51: "Aston Martin Vantage GT4",
        52: "Audi R8 LMS GT4",
        53: "BMW M4 GT4",
        55: "Chevrolet Camaro GT4",
        56: "Ginetta G55 GT4",
        57: "KTM X-Bow GT4",
        58: "Maserati MC GT4",
        59: "McLaren 570S GT4",
        60: "Mercedes AMG GT4",
        61: "Porsche 718 Cayman GT4",
        80: "Audi R8 LMS GT2",
        82: "KTM X-Bow GT2",
        83: "Maserati MC20 GT2",
        84: "Mercedes-AMG GT2",
        85: "Porsche 911 GT2 RS Clubsport Evo",
        86: "Porsche 935",
    }

    def __init__(
        self,
        voice_client: VoiceClient,
        poll_interval_seconds: float = 0.5,
        host: str | None = None,
        port: int | None = None,
        update_interval_ms: int = 30,
        lap_recordings: Optional[LapRecordings] = None,
    ) -> None:
        super().__init__(voice_client, poll_interval_seconds, lap_recordings)
        config = load_broadcasting_config()
        host_value = host or os.getenv("ACC_BROADCAST_HOST", "127.0.0.1")
        port_value = port or int(os.getenv("ACC_BROADCAST_PORT", config.updListenerPort))
        display_name = os.getenv("ACC_BROADCAST_NAME", "setup_whisperer_listener")
        command_password = os.getenv(
            "ACC_BROADCAST_COMMAND_PASSWORD",
            config.commandPassword or config.connectionPassword,
        )

        self._low_level = UDPLowLevelListener.get_instance(
            host=host_value,
            port=port_value,
            display_name=display_name,
            connection_password=config.connectionPassword,
            command_password=command_password,
            update_interval_ms=update_interval_ms,
        )
        self._listener = UDPHighLevelListener(
            self._low_level,
            session_event_callback=self._on_session_event,
            realtime_car_callback=self._on_realtime_car,
            game_info_callback=self._on_game_info,
        )
        self._track_data: TrackData | None = None
        self._cars: Dict[int, CarInfo] = {}
        self._entry_list_received: bool = False
        self._entry_list_complete: bool = False
        self._focused_car_index: Optional[int] = None
        self._player_car_index: Optional[int] = None
        self._last_session_time_seconds: float = 0.0
        self._last_lap_counts: Dict[int, int] = {}
        self._class_cache: Dict[str, UUID] = {}
        self._last_session_id: UUID | None = None
        self._last_tracked_session_time_s: Optional[float] = None
        self._unknown_cars: set[int] = set()
        self._entry_list_request_inflight: bool = False
        self._leader_lap: Optional[int] = None
        self._last_driver_frame: Dict[str, DriverTelemetry] = {}
        self._last_game_info: GameInfo | None = None
        self._last_player_telemetry: PlayerTelemetry | None = None
        self._last_weather: Optional[tuple[int, float, float]] = None
        self._last_player_compound: Optional[str] = None
        self._last_lap_validity: Dict[int, bool] = {}

        self._physics_map = None
        self._graphics_map = None
        self._static_map = None
        self._current_tyre_age_laps: float = 0.0
        self._last_player_car_location: Optional[CarLocationType] = None
        self._player_detection_wait_reason: Optional[str] = None
        self._pending_session: Optional[TelemetrySession] = None

        self._last_player_lap_distance: Optional[float] = None
        self._last_player_lap_progress: Optional[float] = None
        self._last_player_lap_number: Optional[int] = None
        self._last_player_completed_laps: Optional[int] = None
        self._last_player_raw_time_ms: Optional[int] = None
        self._last_player_adjusted_time_ms: Optional[int] = None
        self._player_lap_max_raw_time_ms: Optional[int] = None
        self._player_time_offset_ms: Optional[int] = None
        self._player_time_offset_lap_number: Optional[int] = None
        self._player_laps_at_checkered: Optional[int] = None
        # tyreTempI/M/O may be unwritten; latch presence from readings.
        self._surface_temps = CapabilityLatch()

    def game_quirks(self) -> tuple:
        quirks = list(self.STATIC_QUIRKS)
        if self._surface_temps.known_absent:
            quirks.append(TYRE_SURFACE_TEMPS_UNAVAILABLE)
        return tuple(quirks)

    def _require_player_telemetry(self) -> PlayerTelemetry:
        if self._last_player_telemetry is None:
            raise RuntimeError("ACC missing player telemetry for session emission")
        return self._last_player_telemetry

    def _compute_player_lap_timing(
        self,
        raw_time_ms: int,
        track_length: float,
        lap_progress: float,
        lap_distance: float,
        lap_number: int,
        completed_laps: int,
    ) -> Optional[tuple[int, int]]:
        """Return (raw_time_ms, adjusted_time_ms) for a player frame.

        Returns None when the frame is a reordered/stale datagram whose raw
        time regressed by less than STALE_PACKET_MAX_REGRESSION_MS — the
        caller must drop that frame; timing state is left untouched.
        """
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
            
        if (
            prev_lap_number is not None
            and prev_distance is not None
            and prev_lap_number == lap_number
        ):
            distance_drop = prev_distance - lap_distance
            if distance_drop > track_length * 0.5:
                logger.warning(
                    "ACC connector: lap distance wrap with same lap_number. "
                    "track_length=%.3fm prev_lap=%s cur_lap=%s prev_dist=%.3fm cur_dist=%.3fm "
                    "prev_prog=%.6f cur_prog=%.6f prev_time_ms=%s cur_time_ms=%s "
                    "prev_completed=%s cur_completed=%s",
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
                    completed_laps,
                )
        
        lap_max_raw = self._player_lap_max_raw_time_ms
        if lap_max_raw is None:
            lap_max_raw = raw_time_ms
            
        if prev_time_ms is not None and raw_time_ms < prev_time_ms:
            regression_ms = prev_time_ms - raw_time_ms
            if regression_ms < STALE_PACKET_MAX_REGRESSION_MS:
                # Stale datagram (a lap wrap rewinds a whole lap time): drop frame.
                logger.debug(
                    "ACC connector: dropping stale realtime datagram "
                    "(raw time regressed %sms, lap=%s)",
                    regression_ms,
                    lap_number,
                )
                return None
            prev_lap_max = lap_max_raw
            offset_ms = self._player_time_offset_ms or 0
            offset_ms += prev_lap_max
            self._player_time_offset_ms = offset_ms
            self._player_time_offset_lap_number = lap_number
            logger.info(
                "ACC connector: lap time regressed with same lap_number. "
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
                completed_laps,
            )
            lap_max_raw = raw_time_ms
            
        if raw_time_ms > lap_max_raw:
            lap_max_raw = raw_time_ms
        self._player_lap_max_raw_time_ms = lap_max_raw
        
        offset_ms = self._player_time_offset_ms or 0
        adjusted_time_ms = raw_time_ms + offset_ms
        
        if prev_adjusted_ms is not None and adjusted_time_ms < prev_adjusted_ms:
             raise ValueError(
                "ACC connector: adjusted lap time regressed. "
                f"prev_adjusted_ms={prev_adjusted_ms} cur_adjusted_ms={adjusted_time_ms} "
                f"prev_raw_ms={prev_time_ms} cur_raw_ms={raw_time_ms} "
                f"offset_ms={offset_ms} lap={lap_number}"
            )
            
        self._last_player_adjusted_time_ms = adjusted_time_ms
        return raw_time_ms, adjusted_time_ms

    @staticmethod
    def _ride_heights_from_suspension_mm(wheels: List[WheelData]) -> Tuple[float, float]:
        """(front, rear) ride height standing in from suspension travel: each axle's mean travel, negated."""
        fl, fr, rl, rr = (wheel.suspension_travel_mm for wheel in wheels)
        return -(fl + fr) / 2.0, -(rl + rr) / 2.0

    def _compute_slip_angle(self, physics: ACCPhysics, wheel_index: int) -> float:
        """ACC shared memory provides slipAngle in degrees; convert to radians."""
        return math.radians(float(physics.slipAngle[wheel_index]))

    def start(self) -> None:
        try:
            self._physics_map = mmap.mmap(-1, ctypes.sizeof(ACCPhysics), "Local\\acpmf_physics")
            self._graphics_map = mmap.mmap(-1, ctypes.sizeof(ACCGraphics), "Local\\acpmf_graphics")
            self._static_map = mmap.mmap(-1, ctypes.sizeof(ACStatic), "Local\\acpmf_static")
        except Exception as e:
            logger.exception("ACC Connector: Failed to open shared memory")
            raise

        with self._state_lock:
            self._reset_connector_state()
            self.transition_to_game_state(GameState.IDLE, "start")
        self._listener.start()
        super().start()

    def stop(self) -> None:
        logger.info("ACC Connector: stopping UDP listeners...")
        try:
            self._listener.stop()
        finally:
            with self._state_lock:
                self._reset_connector_state()
                self.transition_to_game_state(GameState.DISCONNECTED, "stop")
            if self._physics_map: self._physics_map.close()
            if self._graphics_map: self._graphics_map.close()
            if self._static_map: self._static_map.close()
            super().stop()

    def update_state(self) -> None:
        if self._stop_event.is_set():
            return
        with self._state_lock:
            self._sync_connection_state()
            self._check_metadata_complete()
            # Retry metadata whenever the listener is connected, not only in IDLE.
            if self._low_level.status != UDPLowLevelListener.STATUS_CONNECTED:
                return
            if not self._track_data:
                self._listener.request_track_data()
            if (
                (not self._entry_list_received or not self._cars)
                and not self._entry_list_request_inflight
            ):
                # Only mark in-flight when a datagram was sent, so failures retry.
                self._entry_list_request_inflight = self._listener.request_entry_list()

    def _on_game_info(self, info: GameInfo) -> None:
        with self._state_lock:
            self._last_game_info = info
            self._sync_state_from_game_info(info)

    def _on_session_event(self, event: object) -> None:
        if isinstance(event, TrackData):
            with self._state_lock:
                self._track_data = event
                self._check_metadata_complete()
            return
        if isinstance(event, list):
            with self._state_lock:
                # Merge: a mid-session ENTRY_LIST carries bare shells, so keep
                # enriched entries for surviving indices.
                self._cars = {
                    car.car_index: self._cars.get(car.car_index, car)
                    for car in event
                    if isinstance(car, CarInfo)
                }
                self._entry_list_received = True
                self._entry_list_request_inflight = False
                self._update_entry_list_state()
                self._check_metadata_complete()
            return
        if isinstance(event, CarInfo):
            with self._state_lock:
                self._cars[event.car_index] = event
                if event.car_index in self._unknown_cars:
                    logger.info("ACC resolved unknown car %s from entry list", event.car_index)
                    self._unknown_cars.discard(event.car_index)
                self._entry_list_request_inflight = False
                self._update_entry_list_state()
                self._check_metadata_complete()
            return
        if isinstance(event, RealtimeUpdate):
            self._handle_realtime_update(event)

    def _log_waiting_for_player_skip(self) -> None:
        current_session = self._session_manager.get_current_session()
        logger.warning(
            "ACC telemetry skipped while waiting for player: "
            "current_session=%s track_data=%s pending_session=%s",
            current_session.session_id if current_session else None,
            self._track_data is not None,
            self._pending_session.session_id if self._pending_session else None,
        )

    def _on_realtime_car(self, update: RealtimeCarUpdate) -> None:
        with self._state_lock:
            state = self.get_game_state()
            if state not in (
                    GameState.LOADED,
                    GameState.ACTIVE,
                ):
                return
            if state == GameState.LOADED:
                logger.debug("ACC telemetry (waiting_first_player_telemetry): %s", update)
            if not self._track_data:
                if state == GameState.LOADED:
                    self._log_waiting_for_player_skip()
                return
            current_session = self._session_manager.get_current_session()
            if not current_session:
                if state == GameState.LOADED and self._pending_session:
                    if self._player_car_index is not None and update.car_index != self._player_car_index:
                        return
                else:
                    if state == GameState.LOADED:
                        self._log_waiting_for_player_skip()
                    return

            track_length = self._normalize_track_length(float(self._track_data.track_meters))
            lap_progress = max(0.0, min(1.0, float(update.spline_position)))
            lap_distance = lap_progress * track_length
            current_lap_time_ms = update.current_lap.laptime_ms
            # Skip before touching per-car state so a null-laptime lap increment
            # does not consume the lap_completed transition.
            if current_lap_time_ms is None or current_lap_time_ms < 0:
                return
            lap_number = max(1, int(update.laps) + 1)
            # Only CarLocationType.TRACK is on-track; unplaced counts as in-pit.
            in_pit = update.car_location != CarLocationType.TRACK
            car_info = self._cars.get(update.car_index)
            if not car_info or car_info.car_model_type is None:
                self._handle_unknown_car(update.car_index)
                return
            car_name = self._resolve_car_name(update.car_index, car_info)
            class_uuid, class_label = self._resolve_class(car_info)
            is_player = self._player_car_index == update.car_index
            if is_player:
                if not self._physics_map:
                    raise ValueError("ACC shared memory not available for player telemetry")
                physics = ACCPhysics.from_buffer_copy(self._physics_map)
                if not describes_a_car(physics):
                    return
            session_time_s = self._last_session_time_seconds
            current_session = self._session_manager.get_current_session()
            session_time_remaining_s = None
            if current_session and current_session.time_remaining_seconds is not None:
                session_time_remaining_s = current_session.time_remaining_seconds
            is_valid = not update.current_lap.is_invalid

            previous_valid = self._last_lap_validity.get(update.car_index)
            lap_invalidated_this_frame = previous_valid is True and not is_valid
            self._last_lap_validity[update.car_index] = is_valid

            previous_laps = self._last_lap_counts.get(update.car_index, update.laps)
            lap_completed = update.laps > previous_laps and update.last_lap.laptime_ms is not None
            lap_time_hint = update.last_lap.laptime_ms / 1000.0 if lap_completed else None
            self._last_lap_counts[update.car_index] = update.laps
            if update.position == 1:
                self._leader_lap = update.laps

            raw_time_ms = current_lap_time_ms
            adjusted_time_ms = raw_time_ms
            if is_player:
                timing = self._compute_player_lap_timing(
                    raw_time_ms=raw_time_ms,
                    track_length=track_length,
                    lap_progress=lap_progress,
                    lap_distance=lap_distance,
                    lap_number=lap_number,
                    completed_laps=update.laps,
                )
                if timing is None:
                    # Stale datagram: its position data is as old as its lap time.
                    return
                raw_time_ms, adjusted_time_ms = timing

            driver_id = self._build_driver_id(update.car_index, update.driver_index)

            base_telemetry_data = {
                "driver_id": driver_id,
                "driver_name": _driver_name(car_info, update.driver_index),
                "is_player": is_player,
                "car_name": car_name,
                "class_uuid": class_uuid,
                "class_label": class_label,
                "position_x": float(update.world_pos_x),
                "position_y": 0.0,
                "position_z": float(update.world_pos_y),
                "speed_kph": float(update.kmh),
                "lap_progress": lap_progress,
                "lap_distance_meters": lap_distance,
                "lap_number": lap_number,
                "is_valid_lap": is_valid,
                "is_in_pit": in_pit,
                "time_from_lap_start_ms": float(adjusted_time_ms),
                "session_time_s": session_time_s,
                "session_time_remaining_s": session_time_remaining_s,
                "race_position": update.position,
                "out_track_limit": True if lap_invalidated_this_frame else None,
            }

            if is_player:
                if not self._static_map or not self._graphics_map:
                    raise ValueError("ACC shared memory not available for player telemetry")
                static = ACStatic.from_buffer_copy(self._static_map)
                graphics = ACCGraphics.from_buffer_copy(self._graphics_map)

                base_telemetry_data["driver_name"] = self._player_display_name(static)

                # tyreWear is unused zeros in ACC; reset tyre age on pit-out.
                prev_location = self._last_player_car_location
                if (
                    update.car_location == CarLocationType.TRACK
                    and prev_location in (
                        CarLocationType.PIT,
                        CarLocationType.PIT_ENTRY,
                        CarLocationType.PIT_EXIT,
                    )
                ):
                    logger.info("ACC connector: pit exit detected, resetting tyre age")
                    self._current_tyre_age_laps = 0.0
                self._last_player_car_location = update.car_location

                dist_delta = 0.0
                prev_lap_num = self._last_player_lap_number
                prev_lap_dist = self._last_player_lap_distance if self._last_player_lap_distance is not None else 0.0

                if prev_lap_num is not None:
                    if lap_number == prev_lap_num:
                        if lap_distance > prev_lap_dist:
                            dist_delta = lap_distance - prev_lap_dist
                    elif lap_number > prev_lap_num:
                        dist_delta = (track_length - prev_lap_dist) + lap_distance

                if track_length > 0:
                    self._current_tyre_age_laps += dist_delta / track_length

                self._last_player_lap_distance = lap_distance
                self._last_player_lap_progress = lap_progress
                self._last_player_lap_number = lap_number
                self._last_player_completed_laps = update.laps
                self._last_player_raw_time_ms = raw_time_ms

                tyre_compound = str(graphics.tyreCompound).strip()
                if not tyre_compound:
                    raise ValueError("ACC connector: tyre_compound is empty")
                self._last_player_compound = tyre_compound
                wheel_compounds = [
                    WheelCompoundData(index=i, tyre_compound=tyre_compound) for i in range(4)
                ]
                self._preflight_check("shared_memory", wheel_compounds[0])
                # Car forward direction in the velocity_x/velocity_z world frame.
                heading_angle = float(physics.heading) * HEADING_X_SIGN
                heading_x, heading_z = math.sin(heading_angle), math.cos(heading_angle)
                wheel_temps = read_tyre_temps(physics, self._surface_temps)
                wheels = [
                    WheelData(
                        index=i,
                        tyre_overall_temp_celsius=float(physics.tyreCoreTemperature[i]),
                        brake_temp_celsius=float(physics.brakeTemp[i]),
                        tyre_pressure_kpa=float(physics.wheelsPressure[i]) * PSI_TO_KPA,
                        suspension_travel_mm=float(physics.suspensionTravel[i]) * 1000.0,
                        rps=abs(float(physics.wheelAngularSpeed[i]) / RAD_PER_REV),
                        slip_ratio=float(physics.slipRatio[i]),
                        slip_angle_rad=self._compute_slip_angle(physics, i),
                        tyre_temp_inner_celsius=wheel_temps[i].inner,
                        tyre_temp_middle_celsius=wheel_temps[i].middle,
                        tyre_temp_outer_celsius=wheel_temps[i].outer,
                        tyre_temp_core_celsius=wheel_temps[i].core,
                        # The contact heading lies along the tyre without saying
                        # which way round, so only the line it lies on is the wheel's.
                        steer_angle_rad=axis_angle_off_nose(
                            heading_x,
                            heading_z,
                            physics.tyreContactHeading[i].x,
                            physics.tyreContactHeading[i].z,
                        ),
                    ) for i in range(4)
                ]
                self._preflight_check("shared_memory", wheels[0])
                ride_height_front_mm, ride_height_rear_mm = self._ride_heights_from_suspension_mm(wheels)

                rpm_value = int(physics.rpms)
                rpm_clamped = max(0, rpm_value)

                out_track_limit_detected = base_telemetry_data["out_track_limit"] is True
                if physics.numberOfTyresOut >= 4:
                    out_track_limit_detected = True
                base_telemetry_data["out_track_limit"] = True if out_track_limit_detected else None

                base_telemetry_data.update({
                    "velocity_x": float(physics.velocity[0]),
                    "velocity_y": float(physics.velocity[1]),
                    "velocity_z": float(physics.velocity[2]),
                    "heading_x": heading_x,
                    "heading_z": heading_z,
                    "fuel_liters": physics.fuel,
                    "fuel_capacity_liters": static.maxFuel,
                    "current_tyre_age_laps": self._current_tyre_age_laps,
                    "throttle": float(physics.gas),
                    "brake": float(physics.brake),
                    "clutch": clutch_from_kunos(float(physics.clutch)),
                    "rpm": rpm_clamped,
                    "gear": gear_from_kunos(int(physics.gear)),
                    # absInAction/tcinAction are dead in ACC; use the abs/tc floats.
                    "abs_active": float(physics.abs) > 0.0,
                    "tc_active": float(physics.tc) > 0.0,
                    "ride_height_front_mm": ride_height_front_mm,
                    "ride_height_rear_mm": ride_height_rear_mm,
                    "wheel_compounds": wheel_compounds,
                    "wheels": wheels,
                    # accG car frame: [0] + left, [2] + accelerating.
                    "longitudinal_g": float(physics.accG[2]),
                    "lateral_g": float(physics.accG[0]),
                    "vertical_g": float(physics.accG[1]),
                    # localAngularVel[1] is the yaw, + turning left, and [0] the
                    # pitch, + nose down, as in AC.
                    "yaw_rate_rad_s": float(physics.localAngularVel[1]),
                    "pitch_rate_rad_s": -float(physics.localAngularVel[0]),
                    # pitch is the nose's angle above the horizon, + nose up: at
                    # speed it follows the road's slope one for one.
                    "pitch_rad": float(physics.pitch),
                })

                telemetry = PlayerTelemetry(**base_telemetry_data)
                # The player frame fuses both streams; validate it once per source.
                self._preflight_check("shared_memory", telemetry)
                self._preflight_check("udp_realtime", telemetry)
                self._last_player_telemetry = telemetry
            else:
                prev_frame = self._last_driver_frame.get(driver_id)

                if prev_frame:
                    dt = (current_lap_time_ms - prev_frame.time_from_lap_start_ms) / 1000.0
                    if dt <= 0:
                        dt_session = session_time_s - prev_frame.session_time_s
                        if dt_session > 0:
                            dt = dt_session

                    if dt > 0:
                        base_telemetry_data["velocity_x"] = (base_telemetry_data["position_x"] - prev_frame.position_x) / dt
                        base_telemetry_data["velocity_y"] = (base_telemetry_data["position_y"] - prev_frame.position_y) / dt
                        base_telemetry_data["velocity_z"] = (base_telemetry_data["position_z"] - prev_frame.position_z) / dt
                    else:
                        return
                else:
                    base_telemetry_data["velocity_x"] = 0.0
                    base_telemetry_data["velocity_y"] = 0.0
                    base_telemetry_data["velocity_z"] = 0.0

                if not self._last_player_compound:
                    if not self._graphics_map:
                        raise ValueError("ACC shared memory not available for opponent tyre compound")
                    graphics = ACCGraphics.from_buffer_copy(self._graphics_map)
                    tyre_compound = str(graphics.tyreCompound).strip()
                    if not tyre_compound:
                        raise ValueError("ACC connector: tyre_compound is empty for opponent telemetry")
                    self._last_player_compound = tyre_compound
                wheel_compounds = [
                    WheelCompoundData(index=i, tyre_compound=self._last_player_compound)
                    for i in range(4)
                ]
                self._preflight_check("shared_memory", wheel_compounds[0])
                base_telemetry_data["wheel_compounds"] = wheel_compounds

                # DriverTelemetry is not gated (see _required_validations).
                telemetry = DriverTelemetry(**base_telemetry_data)

            self._last_driver_frame[driver_id] = telemetry

            # Emit any pending session with the first player frame, then
            # promote to ACTIVE. The promotion is retried on every player
            # frame while LOADED because the pre-flight gate can refuse the
            # first attempts until every declared source has produced a
            # validated sample.
            state = self.get_game_state()
            if state == GameState.LOADED and is_player:
                pending = self._pending_session
                if pending is not None:
                    self.emit_session(pending, telemetry)
                    self._emit_last_weather()
                    self._pending_session = None
                if self._session_manager.get_current_session() is not None:
                    self.transition_to_game_state(GameState.ACTIVE, "first player telemetry validated")

            self.ingest_telemetry_frame(
                telemetry,
                flag_yellow=False,
                flag_other=False,
                lap_time_seconds=lap_time_hint,
            )

    def _reset_connector_state(self) -> None:
        self._track_data = None
        self._cars = {}
        self._entry_list_received = False
        self._entry_list_complete = False
        self._focused_car_index = None
        self._player_car_index = None
        self._last_session_time_seconds = 0.0
        self._last_lap_counts.clear()
        self._last_session_id = None
        self._last_tracked_session_time_s = None
        self._unknown_cars.clear()
        self._entry_list_request_inflight = False
        self._leader_lap = None
        self._last_driver_frame.clear()
        self._last_game_info = None
        self._last_player_telemetry = None
        self._last_weather = None
        self._last_player_compound = None
        self._current_tyre_age_laps = 0.0
        self._last_player_car_location = None
        self._player_detection_wait_reason = None
        self._last_player_lap_distance = None
        self._last_player_lap_progress = None
        self._last_player_lap_number = None
        self._last_player_completed_laps = None
        self._last_player_raw_time_ms = None
        self._last_player_adjusted_time_ms = None
        self._player_lap_max_raw_time_ms = None
        self._player_time_offset_ms = None
        self._player_time_offset_lap_number = None
        self._last_lap_validity.clear()
        self._player_laps_at_checkered = None
        self._clear_lap_buffers()

    def _on_session_reset(self) -> None:
        # Clear lap counters so a stale checkered baseline cannot leak into a new session.
        self._last_player_completed_laps = None
        self._player_laps_at_checkered = None

    def _sync_connection_state(self) -> None:
        status = self._low_level.status
        state = self.get_game_state()
        if status == UDPLowLevelListener.STATUS_DISCONNECTED:
            if state != GameState.DISCONNECTED:
                self.transition_to_game_state(GameState.DISCONNECTED, "udp_disconnected")
                self._reset_connector_state()
            return
        if status == UDPLowLevelListener.STATUS_CONNECTING:
            if state != GameState.IDLE:
                if state != GameState.DISCONNECTED:
                    self.transition_to_game_state(GameState.DISCONNECTED, "udp_reconnecting")
                    self._reset_connector_state()
                self.transition_to_game_state(GameState.IDLE, "udp_connecting")
            return
        if status == UDPLowLevelListener.STATUS_CONNECTED:
            if state == GameState.DISCONNECTED:
                self.transition_to_game_state(GameState.IDLE, "udp_connected")
                return
            if state == GameState.IDLE:
                self.transition_to_game_state(GameState.LOADED, "udp_connected")

    def _sync_state_from_game_info(self, info: GameInfo) -> None:
        state = self.get_game_state()
        if info.status == GameStatus.DISCONNECTED:
            if state != GameState.DISCONNECTED:
                self.transition_to_game_state(GameState.DISCONNECTED, "game_disconnected")
                self._reset_connector_state()
            return
        if state not in (GameState.LOADED, GameState.ACTIVE):
            return
        # Only flip from LOADED once a current session exists (emitted by the realtime path).
        if state == GameState.LOADED and self._session_manager.get_current_session() is None:
            return
        if info.status == GameStatus.ACTIVE:
            if state in (GameState.LOADED, GameState.ACTIVE):
                self.transition_to_game_state(GameState.ACTIVE, "session_active")
            return
        if info.status == GameStatus.PAUSED:
            if state in (GameState.LOADED, GameState.ACTIVE):
                self.transition_to_game_state(GameState.ACTIVE, "session_paused")

    def _update_entry_list_state(self) -> None:
        if not self._entry_list_received or not self._cars:
            self._entry_list_complete = False
            return
        self._entry_list_complete = all(car.drivers for car in self._cars.values())

    def _metadata_complete(self) -> bool:
        return bool(self._track_data and self._entry_list_received and self._entry_list_complete and self._cars)

    def _check_metadata_complete(self) -> None:
        with self._state_lock:
            state = self.get_game_state()
            metadata_complete = self._metadata_complete()
            if state == GameState.LOADED and metadata_complete:
                self._attempt_player_detection()

    @staticmethod
    def _normalize_track_length(length_m: float) -> float:
        return math.floor(length_m / SEGMENT_LENGTH_M) * SEGMENT_LENGTH_M

    def _update_session_clock(
        self,
        session: TelemetrySession | None,
        *,
        session_time_seconds: float,
        time_remaining_seconds: float | None,
        leader_lap: int | None,
        race_type: Optional[RaceType],
        session_progress: Optional[float],
        session_total: Optional[float],
    ) -> None:
        if session is None:
            return
        session.session_time_seconds = session_time_seconds
        session.time_remaining_seconds = time_remaining_seconds
        session.leader_lap = leader_lap
        session.race_type = race_type
        session.session_progress = session_progress
        session.session_total = session_total

    def _handle_realtime_update(self, update: RealtimeUpdate) -> None:
        with self._state_lock:
            if not self._track_data:
                return
            track_length_meters = self._normalize_track_length(float(self._track_data.track_meters))

            state = self.get_game_state()
            if state in (GameState.LOADED, GameState.ACTIVE):
                self._maybe_create_telemetry_receiver(track_length_meters)
            
            force_session_change = False
            if update.focused_car_index < 0:
                self._focused_car_index = None
                force_session_change = True

            session_key = self._build_session_key(update)

            # Status changes on the countdown -> green edge, forcing a re-emit.
            observation = self._build_observation(update, session_key)
            snapshot = self._lifecycle.observe(observation)

            if snapshot.ended_session_id is not None:
                self._session_manager.emit_session_end(snapshot.ended_session_id, self)

            if not snapshot.status.is_live:
                if self.get_game_state() in (GameState.ACTIVE, GameState.LOADED):
                    self.transition_to_game_state(GameState.IDLE, "session no longer live")
                return

            if not force_session_change:
                self._focused_car_index = update.focused_car_index
            self._last_session_time_seconds = update.session_time_ms / 1000.0

            session_id = snapshot.session_id
            if self._last_session_id != session_id:
                self._last_session_id = session_id
                
            time_remaining = None
            # ACC's broadcast protocol does not expose a lap count for
            # lap-based sessions, so total_laps is always unknown.
            total_laps = None
            if update.session_end_time_ms > 0:
                time_remaining = max(0.0, (update.session_end_time_ms - update.session_time_ms) / 1000.0)

            track_temp_celsius = float(update.track_temp)
            air_temp_celsius = float(update.ambient_temp)
            track_wetness_percent = int(update.wetness * 100)
            track_wetness_bucket = bucket_wetness(track_wetness_percent)
            track_temp_bucket = bucket_temperature(track_temp_celsius)
            self._last_weather = (track_wetness_percent, air_temp_celsius, track_temp_celsius)
            if update.session_end_time_ms > 0 and math.isfinite(update.session_end_time_ms):
                race_type = RaceType.TIME
            else:
                race_type = RaceType.LAP

            if race_type == RaceType.TIME:
                session_total = update.session_end_time_ms / 1000.0
                if session_total < 0.0:
                    session_total = 0.0
                if 0.0 < session_total < MIN_SESSION_TOTAL_SECONDS:
                    session_total = MIN_SESSION_TOTAL_SECONDS
            else:
                # Broadcast protocol exposes no lap total: model as None.
                session_total = None

            if race_type == RaceType.TIME:
                session_progress = self._last_session_time_seconds
            else:
                if self._last_player_telemetry is not None:
                    session_progress = float(self._last_player_telemetry.lap_number)
                elif self._leader_lap is not None:
                    session_progress = float(self._leader_lap)
                else:
                    session_progress = None

            current_session = self._session_manager.get_current_session()
            reference_session = self._pending_session or current_session
            # Only the clock moved: patch in place; SessionStateManager watches re-emit fields.
            metadata_changed = (
                force_session_change
                or snapshot.is_new_session
                or reference_session is None
                or reference_session.status is not snapshot.status
                or reference_session.track_wetness_bucket != track_wetness_bucket
                or reference_session.track_temp_bucket != track_temp_bucket
            )
            if not metadata_changed:
                self._update_session_clock(
                    reference_session,
                    session_time_seconds=self._last_session_time_seconds,
                    time_remaining_seconds=time_remaining,
                    leader_lap=self._leader_lap,
                    race_type=race_type,
                    session_progress=session_progress,
                    session_total=session_total,
                )
                return

            player = self._last_player_telemetry
            if player is None:
                # Bootstrap: no player frame yet; the pending session is emitted
                # with the first player frame, which supplies the player_* fields.
                player_car_name = ""
                player_car_class = ""
                player_name = ""
            else:
                if not player.driver_name:
                    raise ValueError("ACC connector: player_telemetry.driver_name is required for session")
                player_car_name = player.car_name
                player_car_class = player.class_label
                player_name = player.driver_name
            driver_roster = None
            if self._entry_list_complete and self._cars:
                driver_roster = self._build_driver_roster()
            session = TelemetrySession(
                session_id=session_id,
                simulator_name=self.SIMULATOR_NAME,
                track_name=self._track_data.track_name,
                track_length_meters=track_length_meters,
                status=snapshot.status,
                flag=self._map_flag(update),
                session_time_seconds=self._last_session_time_seconds,
                track_wetness_bucket=track_wetness_bucket,
                track_wetness_percent=float(track_wetness_percent),
                track_temp_bucket=track_temp_bucket,
                player_car_name=player_car_name,
                player_car_class=player_car_class,
                player_name=player_name,
                driver_roster=driver_roster,
                total_laps=total_laps,
                time_remaining_seconds=time_remaining,
                leader_lap=self._leader_lap,
                race_type=race_type,
                session_progress=session_progress,
                session_total=session_total,
                # ACC has a pit lane; the flag covers the garage too.
                show_overlay=not observation.player_in_pit,
                # No ghost/contact flag published: every car is solid.
                cars_collide=True,
            )

            state = self.get_game_state()
            current_session = self._session_manager.get_current_session()
            is_new_session = force_session_change or not current_session or session.session_id != current_session.session_id
            if is_new_session:
                logger.info(
                    "ACC session change detected: realtime_update=%s track_data=%s",
                    asdict(update),
                    asdict(self._track_data),
                )

            if state == GameState.LOADED:
                self._pending_session = session
                self.transition_to_game_state(GameState.LOADED, "session ready, waiting for player telemetry")
                return

            if is_new_session and state == GameState.ACTIVE:
                self._pending_session = session
                self.reset_session_state()
                self.transition_to_game_state(GameState.IDLE, "session changed, waiting for player telemetry")
                return

            # Not a new session: emit normally (phase changes, etc.) with player telemetry.
            if not is_new_session:
                self.emit_session(session, self._require_player_telemetry())
                self._emit_last_weather()

    def _emit_last_weather(self) -> None:
        if self._last_weather is None:
            raise RuntimeError("ACC missing weather info for emit")
        track_wetness, air_temp, track_temp = self._last_weather
        self.emit_weather(
            track_wetness=track_wetness,
            air_temp=air_temp,
            track_temp=track_temp,
        )

    def _resolve_car_name(self, car_index: int, car_info: CarInfo | None) -> str:
        if not car_info:
            raise ValueError(f"ACC car {car_index} missing entry list data")
        if car_info.car_model_type is None:
            raise ValueError(f"ACC car {car_index} missing car_model_type")
        if car_info.car_model_type not in self.CAR_MODEL_MAP:
            raise ValueError(f"ACC car {car_index} has unknown model type {car_info.car_model_type}")
        return self.CAR_MODEL_MAP[car_info.car_model_type]

    def _resolve_class(self, car_info: CarInfo | None) -> tuple[UUID, str]:
        if not car_info:
            raise ValueError("ACC car info missing while resolving class")
        if car_info.car_model_type is None:
            raise ValueError("ACC car missing car_model_type while resolving class")

        model_type = car_info.car_model_type
        if model_type in (18, 29):
            label = "super_trofeo"
        elif model_type == 27:
            label = "tcx"
        elif model_type == 26:
            label = "challenge"
        elif model_type >= 80:
            label = "gt2"
        elif model_type >= 50:
            label = "gt4"
        else:
            label = "gt3"

        if label not in self._class_cache:
            self._class_cache[label] = uuid5(NAMESPACE_DNS, f"acc_class_{label}")
        return self._class_cache[label], label

    def _handle_unknown_car(self, car_index: int) -> None:
        with self._state_lock:
            if car_index not in self._unknown_cars:
                self._unknown_cars.add(car_index)
                logger.warning("ACC car %s missing entry list data; deferring telemetry ingestion", car_index)
            if not self._entry_list_request_inflight:
                # Only mark in-flight when a datagram was sent, so failures retry.
                self._entry_list_request_inflight = self._listener.request_entry_list()
                if self._entry_list_request_inflight:
                    logger.info("ACC requested entry list refresh due to unknown car %s", car_index)

    def _build_driver_roster(self) -> list[SessionDriverEntry]:
        if not self._cars:
            raise ValueError("ACC driver roster missing entry list data")
        entries: list[SessionDriverEntry] = []
        sorted_cars = sorted(self._cars.values(), key=lambda car: car.car_index)
        for index, car in enumerate(sorted_cars, start=1):
            if car.car_model_type is None:
                raise ValueError(f"ACC car {car.car_index} missing car_model_type for roster")
            if car.current_driver_index is None:
                raise ValueError(f"ACC car {car.car_index} missing current_driver_index for roster")
            driver_name = _driver_name(car, car.current_driver_index)
            car_name = self._resolve_car_name(car.car_index, car)
            class_uuid, class_label = self._resolve_class(car)
            entries.append(
                SessionDriverEntry(
                    driver_id=self._build_driver_id(car.car_index, car.current_driver_index),
                    driver_name=driver_name,
                    car_name=car_name,
                    class_uuid=class_uuid,
                    class_label=class_label,
                    race_position=index,
                    is_player=self._player_car_index == car.car_index,
                )
            )
        return entries

    def _build_driver_id(self, car_index: int, driver_index: int) -> str:
        return f"acc_car_{car_index}_driver_{driver_index}"

    # ACC broadcasting RaceSessionType: open running modes fold into PRACTICE;
    # Replay (14) means no session (None).
    _SESSION_TYPES = {
        0: SessionType.PRACTICE,
        4: SessionType.QUALIFYING,
        9: SessionType.QUALIFYING,
        10: SessionType.RACE,
        11: SessionType.PRACTICE,
        12: SessionType.PRACTICE,
        13: SessionType.PRACTICE,
    }
    _REPLAY_SESSION_TYPE = 14

    def _map_session_type(self, raw_type: int) -> Optional[SessionType]:
        if raw_type == self._REPLAY_SESSION_TYPE:
            return None
        if raw_type not in self._SESSION_TYPES:
            raise ValueError(f"Unknown ACC session type {raw_type}")
        return self._SESSION_TYPES[raw_type]

    @staticmethod
    def _map_run_state(phase: int) -> Optional[SessionRunState]:
        """ACC broadcast phase ordinal -> run state. Phases 7/8 (results) are not a session."""
        if phase in (0, 1, 2, 4):
            return SessionRunState.NOT_STARTED
        if phase in (3, 5):
            # FormationLap is RUNNING: the car is moving and telemetry is live.
            return SessionRunState.RUNNING
        if phase == 6:
            return SessionRunState.FINISHED
        if phase in (7, 8):
            return SessionRunState.FINISHED
        raise ValueError(f"Unknown ACC session phase {phase}")

    def _map_flag(self, update) -> SessionFlag:
        """ACC broadcast protocol carries no yellow/red flags, so only PAUSED/NONE/GREEN."""
        if self._last_game_info and self._last_game_info.status == GameStatus.PAUSED:
            return SessionFlag.PAUSED
        if self._map_run_state(update.phase) is SessionRunState.NOT_STARTED:
            return SessionFlag.NONE
        return SessionFlag.GREEN

    def _build_session_key(self, update) -> str:
        return f"acc_{self._track_data.track_id}_{update.session_index}_{update.session_type}"

    def _build_observation(self, update, session_key: str) -> SessionObservation:
        """Read one ACC realtime packet into the lifecycle's input type."""
        session_type = self._map_session_type(update.session_type)
        paused = bool(self._last_game_info and self._last_game_info.status == GameStatus.PAUSED)
        # A results screen is not a session, and neither is a replay.
        no_session = (
            session_type is None
            or update.phase in (7, 8)
            or bool(
                self._last_game_info
                and self._last_game_info.status in (GameStatus.DISCONNECTED, GameStatus.INACTIVE)
            )
        )
        if no_session:
            return SessionObservation(
                session_key=None,
                session_type=None,
                run_state=None,
                flag=SessionFlag.NONE,
                session_clock_s=update.session_time_ms / 1000.0,
                field_max_lap=0,
                player_present=False,
                player_lap_number=None,
                player_in_pit=False,
                player_is_leader=False,
            )
        player = self._last_player_telemetry
        # Entry list carries no lap counts; use the leader's lap.
        field_max_lap = max(self._leader_lap or 0, self._last_player_completed_laps or 0)
        return SessionObservation(
            session_key=session_key,
            session_type=session_type,
            # A pause carries no lifecycle information: hold the stage.
            run_state=None if paused else self._map_run_state(update.phase),
            flag=self._map_flag(update),
            session_clock_s=update.session_time_ms / 1000.0,
            field_max_lap=field_max_lap,
            player_present=True,
            player_lap_number=self._last_player_completed_laps,
            player_in_pit=bool(player.is_in_pit) if player is not None else False,
            player_is_leader=bool(player is not None and player.race_position == 1),
        )

    def _attempt_player_detection(self) -> None:
        """Resolve the player's car index from identity + entry list; ambiguous matches raise."""
        with self._state_lock:
            state = self.get_game_state()
            if state != GameState.LOADED:
                return
            if self._player_car_index is not None:
                return
            if not self._metadata_complete():
                return
            identity = self._try_get_player_identity()
            if identity is None:
                self._log_player_detection_wait("player identity not yet in shared memory")
                return
            player_first, player_last, player_nick = identity
            matches: list[int] = []
            for car_index, car_info in self._cars.items():
                if not car_info.drivers:
                    continue
                for driver in self._iter_driver_candidates(car_info):
                    if self._driver_matches_player(driver, player_first, player_last, player_nick):
                        matches.append(car_index)
                        break
            if len(matches) > 1:
                # Contradictory data: one identity cannot occupy several cars.
                raise ValueError(
                    "ACC player matched multiple cars "
                    f"{matches} for {player_first} {player_last} ({player_nick})"
                )
            if matches:
                self._player_car_index = matches[0]
                self._player_detection_wait_reason = None
                logger.info(
                    "ACC resolved player car index %s for %s %s (%s)",
                    self._player_car_index,
                    player_first,
                    player_last,
                    player_nick,
                )
                self.transition_to_game_state(GameState.LOADED, "player_detected")
                return
            if self._focused_car_index is not None and self._focused_car_index in self._cars:
                self._player_car_index = self._focused_car_index
                self._player_detection_wait_reason = None
                logger.info(
                    "ACC fallback to focused car index %s for %s %s (%s)",
                    self._player_car_index,
                    player_first,
                    player_last,
                    player_nick,
                )
                self.transition_to_game_state(GameState.LOADED, "player_detected")
                return
            self._log_player_detection_wait(
                f"player {player_first} {player_last} ({player_nick}) not yet in entry list"
            )

    def _log_player_detection_wait(self, reason: str) -> None:
        if reason != self._player_detection_wait_reason:
            logger.info("ACC player detection waiting: %s", reason)
            self._player_detection_wait_reason = reason

    def _try_get_player_identity(self) -> Optional[tuple[str, str, str]]:
        """Player identity from shared memory, or None while still loading."""
        if not self._static_map:
            raise ValueError("ACC shared memory not available for player identity")
        static = ACStatic.from_buffer_copy(self._static_map)
        player_first = static.playerName.strip()
        player_last = static.playerSurname.strip()
        player_nick = static.playerNick.strip()
        if not (player_first or player_last or player_nick):
            return None
        return player_first, player_last, player_nick

    @staticmethod
    def _player_display_name(static: ACStatic) -> str:
        """Player display name from shared memory; missing identity raises."""
        name = f"{static.playerName.strip()} {static.playerSurname.strip()}".strip()
        name = name or static.playerNick.strip()
        if not name:
            raise ValueError("ACC player identity missing from shared memory")
        return name

    def _iter_driver_candidates(self, car_info: CarInfo) -> list[DriverInfo]:
        if not car_info.drivers:
            return []
        if car_info.current_driver_index is None:
            return car_info.drivers
        if 0 <= car_info.current_driver_index < len(car_info.drivers):
            return [car_info.drivers[car_info.current_driver_index]]
        raise ValueError(
            f"ACC car {car_info.car_index} current_driver_index out of bounds: {car_info.current_driver_index}"
        )

    def _driver_matches_player(self, driver: DriverInfo, first: str, last: str, nick: str) -> bool:
        driver_first = driver.first_name.strip().casefold()
        driver_last = driver.last_name.strip().casefold()
        driver_short = driver.short_name.strip().casefold()
        if first and last:
            if driver_first == first.strip().casefold() and driver_last == last.strip().casefold():
                return True
        if nick:
            return driver_short == nick.strip().casefold()
        return False
