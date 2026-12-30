# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

import struct
import logging
from enum import Enum
from dataclasses import asdict, dataclass, field, is_dataclass
import io
import threading
import time
from typing import Callable, Dict, List, Optional, Tuple

try:
    from .udp_low_level_listener import UDPLowLevelListener, load_broadcasting_config
except ImportError:
    from udp_low_level_listener import UDPLowLevelListener, load_broadcasting_config

logger = logging.getLogger(__name__)


class CarLocationType(Enum):
    """Car location byte from the ACC broadcast protocol (CarLocationEnum)."""
    NONE = 0
    TRACK = 1
    PIT = 2
    PIT_ENTRY = 3
    PIT_EXIT = 4

class BinaryReader:
    def __init__(self, data: bytes):
        self.stream = io.BytesIO(data)

    def read_byte(self) -> int:
        return struct.unpack("B", self.stream.read(1))[0]

    def read_uint16(self) -> int:
        return struct.unpack("<H", self.stream.read(2))[0]

    def read_int32(self) -> int:
        return struct.unpack("<i", self.stream.read(4))[0]

    def read_float(self) -> float:
        return struct.unpack("<f", self.stream.read(4))[0]

    def read_string(self) -> str:
        length = self.read_uint16()
        bytes_data = self.stream.read(length)
        return bytes_data.decode("utf-8")


INT32_MAX = 2_147_483_647


@dataclass
class LapInfo:
    laptime_ms: Optional[int]
    splits_ms: List[Optional[int]]
    car_index: int
    driver_index: int
    is_invalid: bool
    is_valid_for_best: bool
    lap_type: str  # "outlap", "inlap", "regular"


def read_lap(reader: BinaryReader) -> LapInfo:
    raw_laptime = reader.read_int32()
    car_index = reader.read_uint16()
    driver_index = reader.read_uint16()

    split_count = reader.read_byte()
    raw_splits: List[int] = [reader.read_int32() for _ in range(split_count)]

    is_invalid = reader.read_byte() != 0
    is_valid_for_best = reader.read_byte() != 0

    is_outlap = reader.read_byte() != 0
    is_inlap = reader.read_byte() != 0

    if is_outlap:
        lap_type = "outlap"
    elif is_inlap:
        lap_type = "inlap"
    else:
        lap_type = "regular"

    while len(raw_splits) < 3:
        raw_splits.append(INT32_MAX)

    splits_ms: List[Optional[int]] = [
        None if s == INT32_MAX else s for s in raw_splits
    ]
    laptime_ms = None if raw_laptime == INT32_MAX else raw_laptime

    return LapInfo(
        laptime_ms=laptime_ms,
        splits_ms=splits_ms,
        car_index=car_index,
        driver_index=driver_index,
        is_invalid=is_invalid,
        is_valid_for_best=is_valid_for_best,
        lap_type=lap_type,
    )


@dataclass
class RegistrationResult:
    connection_id: int
    success: bool
    read_only: bool
    err_message: str
    remaining_bytes: bytes

    @classmethod
    def from_reader(cls, reader: BinaryReader) -> "RegistrationResult":
        connection_id = reader.read_int32()
        success = reader.read_byte() != 0
        read_only = reader.read_byte() != 0
        err_message = reader.read_string()
        remaining = reader.stream.read()
        return cls(connection_id, success, read_only, err_message, remaining)


@dataclass
class RealtimeUpdate:
    event_index: int
    session_index: int
    session_type: int
    phase: int
    session_time_ms: float
    session_end_time_ms: float
    focused_car_index: int
    active_camera_set: str
    active_camera: str
    current_hud_page: str
    is_replay_playing: bool
    replay_session_time_ms: Optional[float]
    replay_remaining_time_ms: Optional[float]
    time_of_day_ms: float
    ambient_temp: int
    track_temp: int
    clouds: float
    rain_level: float
    wetness: float
    best_session_lap: LapInfo
    remaining_bytes: bytes

    @classmethod
    def from_reader(cls, reader: BinaryReader) -> "RealtimeUpdate":
        event_index = reader.read_uint16()
        session_index = reader.read_uint16()
        session_type = reader.read_byte()
        phase = reader.read_byte()
        session_time_ms = reader.read_float()
        session_end_time_ms = reader.read_float()

        focused_car_index = reader.read_int32()
        active_camera_set = reader.read_string()
        active_camera = reader.read_string()
        current_hud_page = reader.read_string()

        is_replay_playing = reader.read_byte() != 0
        replay_session_time_ms: Optional[float] = None
        replay_remaining_time_ms: Optional[float] = None
        if is_replay_playing:
            replay_session_time_ms = reader.read_float()
            replay_remaining_time_ms = reader.read_float()

        time_of_day_ms = reader.read_float()
        ambient_temp = reader.read_byte()
        track_temp = reader.read_byte()
        clouds = reader.read_byte() / 10.0
        rain_level = reader.read_byte() / 10.0
        wetness = reader.read_byte() / 10.0

        best_session_lap = read_lap(reader)
        remaining = reader.stream.read()

        return cls(
            event_index=event_index,
            session_index=session_index,
            session_type=session_type,
            phase=phase,
            session_time_ms=session_time_ms,
            session_end_time_ms=session_end_time_ms,
            focused_car_index=focused_car_index,
            active_camera_set=active_camera_set,
            active_camera=active_camera,
            current_hud_page=current_hud_page,
            is_replay_playing=is_replay_playing,
            replay_session_time_ms=replay_session_time_ms,
            replay_remaining_time_ms=replay_remaining_time_ms,
            time_of_day_ms=time_of_day_ms,
            ambient_temp=ambient_temp,
            track_temp=track_temp,
            clouds=clouds,
            rain_level=rain_level,
            wetness=wetness,
            best_session_lap=best_session_lap,
            remaining_bytes=remaining,
        )


@dataclass
class RealtimeCarUpdate:
    car_index: int
    driver_index: int
    driver_count: int
    gear: int
    world_pos_x: float
    world_pos_y: float
    yaw: float
    car_location: CarLocationType
    kmh: int
    position: int
    cup_position: int
    track_position: int
    spline_position: float
    laps: int
    delta_ms: int
    best_session_lap: LapInfo
    last_lap: LapInfo
    current_lap: LapInfo
    remaining_bytes: bytes

    @classmethod
    def from_reader(cls, reader: BinaryReader) -> "RealtimeCarUpdate":
        car_index = reader.read_uint16()
        driver_index = reader.read_uint16()
        driver_count = reader.read_byte()
        gear = reader.read_byte() - 2
        world_pos_x = reader.read_float()
        world_pos_y = reader.read_float()
        yaw = reader.read_float()
        car_location = CarLocationType(reader.read_byte())
        kmh = reader.read_uint16()
        position = reader.read_uint16()
        cup_position = reader.read_uint16()
        track_position = reader.read_uint16()
        spline_position = reader.read_float()
        laps = reader.read_uint16()
        delta_ms = reader.read_int32()
        best_session_lap = read_lap(reader)
        last_lap = read_lap(reader)
        current_lap = read_lap(reader)
        remaining = reader.stream.read()

        return cls(
            car_index=car_index,
            driver_index=driver_index,
            driver_count=driver_count,
            gear=gear,
            world_pos_x=world_pos_x,
            world_pos_y=world_pos_y,
            yaw=yaw,
            car_location=car_location,
            kmh=kmh,
            position=position,
            cup_position=cup_position,
            track_position=track_position,
            spline_position=spline_position,
            laps=laps,
            delta_ms=delta_ms,
            best_session_lap=best_session_lap,
            last_lap=last_lap,
            current_lap=current_lap,
            remaining_bytes=remaining,
        )


@dataclass
class DriverInfo:
    first_name: str
    last_name: str
    short_name: str
    category: int
    nationality: int


@dataclass
class CarInfo:
    car_index: int
    car_model_type: Optional[int] = None
    team_name: Optional[str] = None
    race_number: Optional[int] = None
    cup_category: Optional[int] = None
    current_driver_index: Optional[int] = None
    nationality: Optional[int] = None
    drivers: List[DriverInfo] = field(default_factory=list)


@dataclass
class TrackData:
    connection_id: int
    track_name: str
    track_id: int
    track_meters: int
    camera_sets: Dict[str, List[str]]
    hud_pages: List[str]

    @classmethod
    def from_reader(cls, reader: BinaryReader) -> "TrackData":
        connection_id = reader.read_int32()
        track_name = reader.read_string()
        track_id = reader.read_int32()
        track_meters = reader.read_int32()

        camera_sets: Dict[str, List[str]] = {}
        cam_set_count = reader.read_byte()
        for _ in range(cam_set_count):
            cam_set_name = reader.read_string()
            camera_sets[cam_set_name] = []
            camera_count = reader.read_byte()
            for _ in range(camera_count):
                camera_name = reader.read_string()
                camera_sets[cam_set_name].append(camera_name)

        hud_pages_count = reader.read_byte()
        hud_pages = [reader.read_string() for _ in range(hud_pages_count)]

        return cls(
            connection_id=connection_id,
            track_name=track_name,
            track_id=track_id,
            track_meters=track_meters,
            camera_sets=camera_sets,
            hud_pages=hud_pages,
        )


@dataclass
class BroadcastingEvent:
    event_type: int
    message: str
    time_ms: int
    car_id: int
    car: Optional[CarInfo]


class GameStatus(Enum):
    ACTIVE = "active"
    PAUSED = "paused"
    DISCONNECTED = "disconnected"
    INACTIVE = "inactive"


@dataclass
class GameInfo:
    status: GameStatus
    reason: Optional[str] = None


class UDPHighLevelListener:
    def __init__(
        self,
        low_level_listener: UDPLowLevelListener,
        session_event_callback: Callable[[object], None] | None = None,
        realtime_car_callback: Callable[[RealtimeCarUpdate], None] | None = None,
        game_info_callback: Callable[[GameInfo], None] | None = None,
    ):
        self.listener = low_level_listener
        self._cars: Dict[int, CarInfo] = {}
        self._session_event_callback = session_event_callback
        self._realtime_car_callback = realtime_car_callback
        self._game_info_callback = game_info_callback
        self._last_session_time_ms: float | None = None
        self._previous_session_time_ms: float | None = None
        self._last_realtime_event_monotonic: float | None = None
        self._stop_event = threading.Event()
        self._monitor_thread: threading.Thread | None = None
        self._status = GameStatus.INACTIVE
        self._last_reason: Optional[str] = None
        # Keeps status/reason update and callback dispatch atomic across threads.
        self._game_info_lock = threading.Lock()
        self._logged_packet_types: set[int] = set()
        self._last_reconnect_attempt_monotonic: float | None = None
        self._reconnect_backoff_seconds = 2.0
        self._reconnect_cooldown_seconds = 30.0
        self._realtime_stall_timeout_seconds = 5.0
        self._session_request_interval_seconds = 60.0

    def start(self) -> None:
        self.listener.add_packet_listener(self._handle_packet)
        self.listener.start()
        self._stop_event.clear()
        self._monitor_thread = threading.Thread(
            target=self._monitor_loop,
            name="ACC-UDP-HighLevel",
            daemon=True,
        )
        self._monitor_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self.listener.remove_packet_listener(self._handle_packet)
        self.listener.stop()
        if self._monitor_thread:
            self._monitor_thread.join(timeout=5)
            self._monitor_thread = None
        self._update_game_info(GameStatus.INACTIVE, reason="stopped")

    def request_track_data(self) -> bool:
        return self.listener.request_track_data()

    def request_entry_list(self) -> bool:
        return self.listener.request_entry_list()

    def _monitor_loop(self) -> None:
        next_session_request = time.perf_counter()
        while not self._stop_event.is_set():
            if time.perf_counter() >= next_session_request:
                self.listener.request_session_update()
                next_session_request = time.perf_counter() + self._session_request_interval_seconds

            self._tend_registration()
            self._update_game_info(*self._evaluate_game_status())
            self._stop_event.wait(1.0)

    def _tend_registration(self) -> None:
        """Reconnect only when disconnected; a realtime pause keeps the registration."""
        if self.listener.status != UDPLowLevelListener.STATUS_CONNECTED:
            self._attempt_reconnect()

    def _attempt_reconnect(self) -> None:
        now = time.perf_counter()
        last_socket_error = self.listener.last_socket_error_monotonic
        if last_socket_error is not None:
            if now - last_socket_error < self._reconnect_cooldown_seconds:
                return
        if self._last_reconnect_attempt_monotonic is not None:
            if now - self._last_reconnect_attempt_monotonic < self._reconnect_backoff_seconds:
                return
        self._last_reconnect_attempt_monotonic = now
        self.listener.reconnect()

    def _update_game_info(self, status: GameStatus, reason: Optional[str] = None) -> None:
        with self._game_info_lock:
            if status == self._status and reason == self._last_reason:
                return
            self._status = status
            self._last_reason = reason
            if self._game_info_callback:
                self._game_info_callback(GameInfo(status=status, reason=reason))

    def _evaluate_game_status(self) -> Tuple[GameStatus, Optional[str]]:
        if self.listener.status == UDPLowLevelListener.STATUS_DISCONNECTED:
            if self._last_realtime_event_monotonic is None:
                return GameStatus.INACTIVE, "connector_disconnected"
            return GameStatus.DISCONNECTED, "connector_disconnected"

        if self._last_realtime_event_monotonic is None:
            return GameStatus.INACTIVE, "no_realtime_updates"

        if time.perf_counter() - self._last_realtime_event_monotonic > self._realtime_stall_timeout_seconds:
            return GameStatus.PAUSED, "realtime_update_stalled"

        if self._previous_session_time_ms is None or self._last_session_time_ms is None:
            return GameStatus.PAUSED, "awaiting_session_time_progress"

        if self._last_session_time_ms > self._previous_session_time_ms:
            return GameStatus.ACTIVE, "session_time_advancing"
        return GameStatus.PAUSED, "session_time_not_advancing"

    def _parse_entry_list(self, reader: BinaryReader) -> List[CarInfo]:
        reader.read_int32()  # connection_id (unused for now)
        car_count = reader.read_uint16()
        cars: Dict[int, CarInfo] = {}
        for _ in range(car_count):
            car_index = reader.read_uint16()
            cars[car_index] = CarInfo(car_index=car_index)
        self._cars = cars
        return list(cars.values())

    def _parse_entry_list_car(self, reader: BinaryReader) -> CarInfo:
        car_index = reader.read_uint16()
        car = self._cars.get(car_index)
        if car is None:
            car = CarInfo(car_index=car_index)
            self._cars[car_index] = car
        car.car_model_type = reader.read_byte()
        car.team_name = reader.read_string()
        car.race_number = reader.read_int32()
        car.cup_category = reader.read_byte()
        car.current_driver_index = reader.read_byte()
        car.nationality = reader.read_uint16()
        drivers_on_car = reader.read_byte()
        drivers: List[DriverInfo] = []
        for _ in range(drivers_on_car):
            first_name = reader.read_string()
            last_name = reader.read_string()
            short_name = reader.read_string()
            category = reader.read_byte()
            nationality = reader.read_uint16()
            drivers.append(
                DriverInfo(
                    first_name=first_name,
                    last_name=last_name,
                    short_name=short_name,
                    category=category,
                    nationality=nationality,
                )
            )
        car.drivers = drivers
        return car

    def _parse_broadcasting_event(self, reader: BinaryReader) -> BroadcastingEvent:
        event_type = reader.read_byte()
        message = reader.read_string()
        time_ms = reader.read_int32()
        car_id = reader.read_int32()
        car = self._cars.get(car_id)
        return BroadcastingEvent(
            event_type=event_type,
            message=message,
            time_ms=time_ms,
            car_id=car_id,
            car=car,
        )

    def _handle_packet(self, packet: bytes) -> None:
        reader = BinaryReader(packet)
        packet_type = reader.read_byte()

        parsed: object | None = None

        if packet_type == 1:  # REGISTRATION_RESULT
            parsed = RegistrationResult.from_reader(reader)
        elif packet_type == 2:  # REALTIME_UPDATE
            parsed = RealtimeUpdate.from_reader(reader)
            self._previous_session_time_ms = self._last_session_time_ms
            self._last_session_time_ms = parsed.session_time_ms
            self._last_realtime_event_monotonic = time.perf_counter()
        elif packet_type == 3:  # REALTIME_CAR_UPDATE
            parsed = RealtimeCarUpdate.from_reader(reader)
        elif packet_type == 4:  # ENTRY_LIST
            parsed = self._parse_entry_list(reader)
        elif packet_type == 6:  # ENTRY_LIST_CAR
            parsed = self._parse_entry_list_car(reader)
        elif packet_type == 5:  # TRACK_DATA
            parsed = TrackData.from_reader(reader)
        elif packet_type == 7:  # BROADCASTING_EVENT
            parsed = self._parse_broadcasting_event(reader)
        else:
            raise ValueError(f"Unknown ACC packet type {packet_type} (size={len(packet)})")

        if isinstance(parsed, RealtimeCarUpdate):
            if self._realtime_car_callback:
                self._realtime_car_callback(parsed)
        else:
            if self._session_event_callback and parsed is not None:
                self._session_event_callback(parsed)
            if isinstance(parsed, RealtimeUpdate):
                self._update_game_info(*self._evaluate_game_status())

        # Log full capture of the first packet we see for each type.
        if packet_type not in self._logged_packet_types:
            payload = parsed
            try:
                if is_dataclass(parsed):
                    payload = asdict(parsed)
                elif isinstance(parsed, list) and parsed and is_dataclass(parsed[0]):
                    payload = [asdict(item) for item in parsed]
            except Exception:
                payload = repr(parsed)
            logger.info("ACC packet capture type=%s size=%s payload=%s", packet_type, len(packet), payload)
            self._logged_packet_types.add(packet_type)

def main():
    logging.basicConfig(level=logging.INFO)
    
    pwd = load_broadcasting_config().connectionPassword

    listener = UDPLowLevelListener.get_instance(
        host="127.0.0.1",
        port=9000,
        display_name="setup_whisperer_listener",
        connection_password=pwd,
        update_interval_ms=30
    )
    
    telemetry_dumped_for_car: set[int] = set()
    metadata_dumped_for_car: set[int] = set()

    def on_session_event(event: object) -> None:
        if isinstance(event, list) and event and isinstance(event[0], CarInfo):
            car_ids = [car.car_index for car in event]
            logger.info("Metadata entry list: car_ids=%s", car_ids)
            return
        if isinstance(event, CarInfo):
            if event.car_index in metadata_dumped_for_car:
                return
            metadata_dumped_for_car.add(event.car_index)
            logger.info("Metadata car info car_id=%s: %s", event.car_index, event)
            return

    def on_game_info(info: GameInfo) -> None:
        logger.info("Game status changed to %s (reason=%s)", info.status.value, info.reason)

    def on_realtime_car(event: RealtimeCarUpdate) -> None:
        if event.car_index in telemetry_dumped_for_car:
            return
        telemetry_dumped_for_car.add(event.car_index)
        logger.info("Telemetry car update car_id=%s: %s", event.car_index, event)

    hl_listener = UDPHighLevelListener(
        listener,
        session_event_callback=on_session_event,
        realtime_car_callback=on_realtime_car,
        game_info_callback=on_game_info,
    )

    try:
        hl_listener.start()
        logger.info("Listening for up to 10 seconds...")
        time.sleep(10)
    except Exception as e:
        print(f"Error during execution: {e}")
    finally:
        hl_listener.stop()

if __name__ == "__main__":
    main()
