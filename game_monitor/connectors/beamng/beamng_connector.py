# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""BeamNG.drive connector, fed by the Setup Whisperer mod's two UDP streams.

The mod supplies session, track length, lap distance and per-corner car data;
this connector joins the streams and maps them onto the shared models.
"""

from __future__ import annotations

import json
import logging
import math
import socket
import uuid
from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Optional, Tuple

from game_monitor.connectors.beamng.car_packet import (
    CAR_PACKET_BYTES,
    SW_ABS_ACTIVE,
    SW_TC_ACTIVE,
    SW_TYRE_MEASURED,
    WHEEL_SLOTS,
    car_frame_g,
    decode_car,
    flag_set,
    slip_ratio_and_angle,
    wheel_rps,
    wheel_steer_angle_rad,
)
from game_monitor.connectors.beamng.setup_journal import SetupJournal
from game_monitor.connectors.tracking_connector import TrackingConnector
from models.core import GameState
from models.core.game_quirks import (
    TYRE_TEMPS_NOT_MEASURED,
    CapabilityLatch,
    GameQuirk,
)
from models.session import RaceType, SessionFlag, SessionStatus, TelemetrySession
from models.telemetry import (
    PlayerTelemetry,
    WheelCompoundData,
    WheelData,
    resolve_tyre_temps,
)
from models.telemetry.car_axes import angle_off_nose
from storage.lap_recordings import LapRecordings
from voice.voice_client import VoiceClient

logger = logging.getLogger(__name__)

SESSION_PORT = 4570
HELLO_PORT = 4571
CAR_PORT = 4572

SIMULATOR_NAME = "BeamNG.drive"

# BeamNG models per-part drag/lift only; no floor, diffuser or ground-effect
# term, so setup advice about sealing a floor or rake-for-downforce does not apply.
NO_FLOOR_AERODYNAMICS = GameQuirk(
    code="no-floor-aerodynamics",
    description=(
        "Models aerodynamics as per-part drag and lift only, with no floor, "
        "diffuser or ground-effect term. Ride height and rake change the "
        "mechanical platform here and nothing aerodynamic, so downforce-through-"
        "rake reasoning does not apply."
    ),
)

# Session model fills compound, pit and track temperature with placeholders
# (_NO_PIT, _UNKNOWN_BUCKET, the jbeam part name); readers must know which columns carry no information.
PART_NAME_COMPOUNDS = GameQuirk(
    code="part-name-compounds",
    description=(
        "Has no compound list: the tyre compound shown is the fitted jbeam part "
        "name. Different parts really are different tyres, but the names carry "
        "no soft/medium/hard ordering to reason about."
    ),
)

NO_PIT_LANE = GameQuirk(
    code="no-pit-lane",
    description=(
        "Has no pit lane, so no lap is ever marked as an in- or out-lap and pit "
        "stops do not appear in the telemetry at all."
    ),
)

NO_TRACK_TEMPERATURE = GameQuirk(
    code="no-track-temperature",
    description=(
        "Reports no track or air temperature, so the temperature bucket on this "
        "lap is a placeholder and laps are not separated by conditions."
    ),
)

# Two seconds of 30 Hz player frames; bounds memory when the connector falls behind.
MAX_QUEUED_PLAYER_FRAMES = 60

# Absences in the sim, not gaps in the transport.
_NO_PIT = False
_UNKNOWN_BUCKET = 0


def _whole_number(value: Any) -> int:
    """A count or rank from the mod's JSON, where Lua's one number type may spell 3 as 3.0."""
    if type(value) is int:
        return value
    if type(value) is float and value.is_integer():
        return int(value)
    raise ValueError(f"BeamNG sent {value!r} where a whole number belongs")


class BeamNGStreams:
    """The two sockets, drained and joined on the vehicle id both carry.

    Session data is JSON on 4570; car data is a C struct on 4572.
    """

    def __init__(self, host: str = "127.0.0.1") -> None:
        self._host = host
        self._session_sock: Optional[socket.socket] = None
        self._car_sock: Optional[socket.socket] = None
        self.session: Dict[str, Any] = {}
        # Bounded backlog for the player only: one overrunning tick would drop
        # frames behind it, while an unbounded per-vehicle queue grows for cars
        # nobody consumes.
        self.player_frames: Deque[Dict[str, Any]] = deque(maxlen=MAX_QUEUED_PLAYER_FRAMES)
        self.latest_frame: Dict[int, Dict[str, Any]] = {}
        self.cars: Dict[int, Dict[str, Any]] = {}
        self.laps: List[Dict[str, Any]] = []
        # Sent only when tuning values change, so the latest per vehicle is current.
        self.setups: Dict[int, Dict[str, Any]] = {}

    def open(self) -> None:
        if self._session_sock is not None:
            return
        self._session_sock = self._bind(SESSION_PORT)
        self._car_sock = self._bind(CAR_PORT)
        # Ask for an immediate session and geometry resend when attaching mid-session.
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as hello:
            hello.sendto(b"hello", (self._host, HELLO_PORT))

    @staticmethod
    def _bind(port: int) -> socket.socket:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("", port))
        sock.setblocking(False)
        return sock

    def close(self) -> None:
        for sock in (self._session_sock, self._car_sock):
            if sock is not None:
                sock.close()
        self._session_sock = self._car_sock = None

    def drain(self) -> None:
        """Read everything queued. Latest wins; laps accumulate until consumed.

        `latest_frame` persists across drains because frames arrive at 30 Hz and
        are polled faster; only the session's `racing` flag marks them stale.
        """
        for payload in self._recv_all(self._session_sock):
            try:
                packet = json.loads(payload.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                logger.warning("BeamNG: undecodable session packet, %d bytes", len(payload))
                continue
            self.absorb(packet)

        for payload in self._recv_all(self._car_sock):
            if len(payload) != CAR_PACKET_BYTES:
                # A size mismatch means the installed mod and this build
                # disagree about the struct; silently dropping it would look
                # like a dead car stream.
                raise ValueError(
                    f"BeamNG car packet is {len(payload)} bytes, expected "
                    f"{CAR_PACKET_BYTES}: the installed mod does not match this build"
                )
            car = decode_car(payload)
            self.cars[int(car["vehId"])] = car

    def absorb(self, packet: Dict[str, Any]) -> None:
        """Route one decoded session-stream packet into the held state."""
        kind = packet.get("type")
        if kind == "session":
            self.session = packet
        elif kind == "frame":
            player = self.session.get("playerVehId")
            for frame in packet.get("frames") or []:
                vehicle = int(frame["id"])
                # One retained frame per vehicle is bounded by the field
                # size; only the player's history is worth queueing, and
                # only the player's is ever consumed.
                self.latest_frame[vehicle] = frame
                if vehicle == player:
                    if len(self.player_frames) == self.player_frames.maxlen:
                        logger.warning(
                            "BeamNG: player frame backlog full (%d), dropping oldest -- "
                            "the connector is not keeping up",
                            self.player_frames.maxlen,
                        )
                    self.player_frames.append(frame)
        elif kind == "lap":
            self.laps.append(packet)
        elif kind == "setup":
            self.setups[int(packet["veh"])] = packet

    def discard_player_frames(self) -> None:
        """Drop the queue: the connector is idle and will not ingest these."""
        self.player_frames.clear()

    def take_player_frames(self) -> List[Dict[str, Any]]:
        """Every player frame queued since the last call, oldest first."""
        drained = list(self.player_frames)
        self.player_frames.clear()
        return drained

    @staticmethod
    def _recv_all(sock: Optional[socket.socket]) -> List[bytes]:
        if sock is None:
            return []
        out: List[bytes] = []
        while True:
            try:
                data, _ = sock.recvfrom(65535)
            except BlockingIOError:
                return out
            out.append(data)


@dataclass(frozen=True)
class Rotation:
    """How fast the car turns, + towards its left, and pitches, + nose up, in rad/s; and its nose's angle above the
    horizon, + nose up, in rad."""

    yaw_rad_s: float
    pitch_rad_s: float
    pitch_rad: float


class CarRotation:
    """Car yaw/pitch rates and nose pitch angle, from consecutive car packets.

    BeamNG publishes no angular velocity, so rates are timed on the packet's
    own vehicle VM clock; a different vehicle restarts the measurement.
    """

    def __init__(self) -> None:
        self._vehicle: Optional[int] = None
        self._time_ms: Optional[float] = None
        self._heading: Optional[Tuple[float, float]] = None
        self._pitch_rad: Optional[float] = None
        self._rotation: Optional[Rotation] = None

    def observe(self, car: Dict[str, Any]) -> Optional[Rotation]:
        """The rotation as of this packet, or None until a second packet of the vehicle."""
        forward_x, forward_y, forward_z = _shared_frame(car["dirX"], car["dirY"], car["dirZ"])
        heading = (forward_x, forward_z)
        pitch_rad = math.asin(forward_y / math.sqrt(forward_x**2 + forward_y**2 + forward_z**2))
        vehicle, time_ms = car["vehId"], float(car["timeMs"])
        if vehicle != self._vehicle:
            self._vehicle, self._rotation = vehicle, None
        elif time_ms > self._time_ms:
            elapsed_s = (time_ms - self._time_ms) / 1000.0
            self._rotation = Rotation(
                yaw_rad_s=angle_off_nose(*self._heading, *heading) / elapsed_s,
                pitch_rad_s=(pitch_rad - self._pitch_rad) / elapsed_s,
                pitch_rad=pitch_rad,
            )
        self._time_ms, self._heading, self._pitch_rad = time_ms, heading, pitch_rad
        return self._rotation


class TyreAgeTracker:
    """Laps of wear on the current set, accumulated from distance covered.

    A rise in tyre condition marks a replacement (reset or restart); without a
    tyre model condition is constant, so age just counts laps since session start.
    """

    # Condition is a percentage and only ever falls while driving; anything
    # above frame noise is a new set rather than a wobble.
    _CONDITION_RECOVERY_PCT = 0.5

    def __init__(self) -> None:
        self._laps = 0.0
        self._last_distance_m: Optional[float] = None
        self._last_condition: Optional[float] = None

    def reset(self) -> None:
        self._laps = 0.0
        self._last_distance_m = None
        self._last_condition = None

    def update(self, distance_m: float, track_length_m: float, condition: float) -> float:
        if (
            self._last_condition is not None
            and condition > self._last_condition + self._CONDITION_RECOVERY_PCT
        ):
            self._laps = 0.0
            self._last_distance_m = None
        self._last_condition = condition

        if self._last_distance_m is not None and track_length_m > 0:
            delta = distance_m - self._last_distance_m
            if delta < 0:
                # Crossing the line wraps distance back to zero.
                delta += track_length_m
            # A teleport or a reset leaves a step no lap covers; it is not wear.
            if 0.0 <= delta < track_length_m:
                self._laps += delta / track_length_m
        self._last_distance_m = distance_m
        return self._laps


def _shared_frame(x: float, y: float, z: float) -> Tuple[float, float, float]:
    """A BeamNG world vector (z up) in the connectors' shared frame (y up); both right-handed."""
    return float(x), float(z), -float(y)


class BeamNGConnector(TrackingConnector):
    """Maps the mod's streams onto the shared session and telemetry models."""

    # BeamNG.drive is the launcher; .x64 hosts the Lua VMs the mod runs in. Both
    # spellings because psutil reports the name with or without the extension.
    PROCESS_NAMES = ("BeamNG.drive.x64.exe", "BeamNG.drive.x64")

    GAME_NAME = SIMULATOR_NAME
    STATIC_QUIRKS = (
        NO_FLOOR_AERODYNAMICS,
        PART_NAME_COMPOUNDS,
        NO_PIT_LANE,
        NO_TRACK_TEMPERATURE,
    )

    def __init__(self, voice_client: VoiceClient, lap_recordings: Optional[LapRecordings] = None) -> None:
        super().__init__(voice_client=voice_client, lap_recordings=lap_recordings)
        self._streams = BeamNGStreams()
        self._session_uuid: Optional[uuid.UUID] = None
        self._session_key: Optional[tuple] = None
        self._tyre_age = TyreAgeTracker()
        self._rotation = CarRotation()
        self._setup_journal = SetupJournal()
        # Tyre temperatures are only real when the player runs Tyre Wear and
        # Thermals; the mod serves a flat placeholder otherwise. Latched from
        # car packets since it is not knowable up front.
        self._tyre_thermals = CapabilityLatch()

    def game_quirks(self) -> tuple:
        quirks = list(self.STATIC_QUIRKS)
        if self._tyre_thermals.known_absent:
            quirks.append(TYRE_TEMPS_NOT_MEASURED)
        return tuple(quirks)

    def update_state(self) -> None:
        self._streams.open()
        self._streams.drain()

        session = self._streams.session
        if not session:
            logger.info("BeamNG: no session packet yet on %d (is the mod loaded?)", SESSION_PORT)
            return

        length = session.get("trackLengthM")
        player_id = session.get("playerVehId")
        frame = self._streams.latest_frame.get(player_id)
        car = self._streams.cars.get(player_id)

        # Ahead of the idle gate: the tuning menu is used from garage and
        # freeroam, the states that return early below.
        setup = self._streams.setups.get(player_id)
        if setup is not None:
            self._setup_journal.observe(setup, car, self._player_car_name(session))

        idle = self._idle_reason(session, length, frame, car)
        if idle is not None:
            # Logged every tick on purpose: the handler collapses repeats, and
            # freeroam and a dead stream otherwise look identical from outside.
            logger.info("BeamNG: %s", idle)
            # Nothing here will be ingested, so queued frames are dead weight.
            self._streams.discard_player_frames()
            self._stand_down(idle)
            self._hide_overlay(session, length, frame)
            return

        # A measured track and a live race is everything the readiness gate needs.
        if self.get_game_state() == GameState.DISCONNECTED:
            self.transition_to_game_state(GameState.LOADED, "BeamNG race with a measured track")

        self._maybe_create_telemetry_receiver(float(length))
        telemetry_session = self._build_session(session, float(length), frame, show_overlay=True)
        self.emit_session(telemetry_session, None)

        # A vehicle's first car packet cannot time a rotation; its frames wait,
        # queued, for the next one.
        rotation = self._rotation.observe(car)
        if rotation is None:
            return

        # Every frame received, in order; the newest alone would drop queued gaps.
        for pending in self._streams.take_player_frames() or [frame]:
            self.ingest_telemetry_frame(self._build_player(session, pending, car, rotation))
        if self.get_game_state() == GameState.LOADED:
            self.transition_to_game_state(GameState.ACTIVE, "player telemetry flowing")

        env = session.get("env") or {}
        self.emit_weather(_UNKNOWN_BUCKET, float(env.get("temperatureC") or 0.0), 0.0)

    @staticmethod
    def _idle_reason(session, length, frame, car) -> Optional[str]:
        """Why there is nothing to graph, or None when there is."""
        if not session.get("racing") or not length:
            # Freeroam has no race, so no track and no lap distance -- that is
            # "no position", not "position zero", and nothing may be ingested.
            return (
                f"idle in {session.get('mode')} (racing={session.get('racing')}, "
                f"trackLength={length}) - start a race or hotlap"
            )
        if session.get("paused"):
            # Both streams keep full rate while paused with racing still true;
            # ingesting those frames would pad the lap with standing time.
            return "game paused"
        if frame is None or car is None:
            return (
                f"waiting on player {session.get('playerVehId')} "
                f"(frame={frame is not None}, car={car is not None})"
            )
        return None

    def _hide_overlay(self, session, length, frame) -> None:
        """Tell the UI the graph is over; its own on-track test can't detect this without a pit lane.

        Re-emits the same session id so the session manager updates it in place.
        """
        if self._session_uuid is None or not length or frame is None:
            return
        self.emit_session(
            self._build_session(session, float(length), frame, show_overlay=False), None
        )

    def _stand_down(self, reason: str) -> None:
        """Back to LOADED, not DISCONNECTED: the game is still running."""
        if self.get_game_state() == GameState.ACTIVE:
            self.transition_to_game_state(GameState.LOADED, reason)

    def _identity(self, session: Dict[str, Any]) -> tuple:
        """What makes this a distinct session for records.

        `layoutKey` separates drawn Hotlapping routes on one map; `sid` is
        excluded because the mod re-keys it on race rebuilds within one session.
        """
        return (
            session.get("level"),
            session.get("layoutKey"),
            self._player_car_name(session),
        )

    def _build_session(
        self, session: Dict[str, Any], length: float, frame: Dict[str, Any],
        *, show_overlay: bool,
    ) -> TelemetrySession:
        key = self._identity(session)
        if key != self._session_key:
            self._session_key = key
            self._session_uuid = uuid.uuid4()
            self._tyre_age.reset()

        lap_count = session.get("lapCount")
        # Progress is clamped: the mod counts the lap in progress, which on the
        # final lap would exceed the total the header counts down from.
        session_total = float(lap_count) if lap_count else None
        session_progress = None
        if session_total is not None:
            session_progress = min(float(frame.get("lap") or 0), session_total)
        return TelemetrySession(
            session_id=self._session_uuid,
            simulator_name=SIMULATOR_NAME,
            track_name=self._track_name(session),
            track_length_meters=length,
            status=SessionStatus.RACE,
            flag=SessionFlag.GREEN,
            session_time_seconds=float(session.get("raceTime") or 0.0),
            track_wetness_bucket=_UNKNOWN_BUCKET,
            track_temp_bucket=_UNKNOWN_BUCKET,
            player_car_name=self._player_car_name(session),
            player_car_class=self._player_car_class(session),
            player_name=self._player_name(session),
            total_laps=lap_count,
            race_type=RaceType.LAP if lap_count else None,
            session_total=session_total,
            session_progress=session_progress,
            player_compound=self._compound_summary(session),
            # No pit lane, so the overlay gates on update_state's racing,
            # measured-track and live-frame checks instead.
            show_overlay=show_overlay,
            # No ghost session: traffic is soft-body physics and every car is solid.
            cars_collide=True,
        )

    @staticmethod
    def _track_name(session: Dict[str, Any]) -> str:
        """Level plus layout, since one map holds many layouts; missionId or layoutKey identifies it."""
        level = session.get("level") or "unknown"
        mission = session.get("missionId")
        if mission:
            return f"{level}/{mission.rsplit('/', 1)[-1]}"
        layout = session.get("layoutKey")
        return f"{level}/{layout}" if layout else level

    @staticmethod
    def _player_entry(session: Dict[str, Any]) -> Dict[str, Any]:
        for vehicle in session.get("vehicles") or []:
            if vehicle.get("isPlayer"):
                return vehicle
        return {}

    @classmethod
    def _player_car_name(cls, session: Dict[str, Any]) -> str:
        entry = cls._player_entry(session)
        model = entry.get("model") or entry.get("jbeam") or "unknown"
        config = entry.get("config")
        if not config:
            return model
        # BeamNG's config already carries the model ("K-Series GT-IV (DCT)"),
        # so prefixing it again doubles the name in every record key.
        return config if model in config else f"{model} {config}"

    @classmethod
    def _player_car_class(cls, session: Dict[str, Any]) -> str:
        # No class concept in BeamNG; the jbeam is the closest stable grouping.
        return cls._player_entry(session).get("jbeam") or "unknown"

    @classmethod
    def _player_name(cls, session: Dict[str, Any]) -> str:
        return cls._player_entry(session).get("name") or "Player"

    def _build_player(
        self, session: Dict[str, Any], frame: Dict[str, Any], car: Dict[str, Any], rotation: Rotation
    ) -> PlayerTelemetry:
        position_x, position_y, position_z = _shared_frame(*(frame.get("pos") or [0.0, 0.0, 0.0]))
        velocity_x, velocity_y, velocity_z = _shared_frame(*(frame.get("vel") or [0.0, 0.0, 0.0]))
        heading_x, _, heading_z = _shared_frame(car["dirX"], car["dirY"], car["dirZ"])
        longitudinal_g, lateral_g, vertical_g = car_frame_g(car)
        return PlayerTelemetry(
            driver_id=str(frame["id"]),
            is_player=True,
            car_name=self._player_car_name(session),
            class_uuid=uuid.uuid5(uuid.NAMESPACE_OID, self._player_car_class(session)),
            class_label=self._player_car_class(session),
            driver_name=self._player_name(session),
            position_x=position_x,
            position_y=position_y,
            position_z=position_z,
            speed_kph=float(car["speed"]) * 3.6,
            lap_progress=float(frame.get("prog") or 0.0),
            lap_distance_meters=float(frame.get("s") or 0.0),
            lap_number=_whole_number(frame.get("lap") or 0),
            is_valid_lap=not bool(frame.get("invalid")),
            is_in_pit=_NO_PIT,
            time_from_lap_start_ms=float(frame.get("lapT") or 0.0) * 1000.0,
            session_time_s=float(session.get("raceTime") or 0.0),
            velocity_x=velocity_x,
            velocity_y=velocity_y,
            velocity_z=velocity_z,
            wheel_compounds=self._wheel_compounds(session),
            current_tyre_age_laps=self._tyre_age.update(
                float(frame.get("s") or 0.0),
                float(session.get("trackLengthM") or 0.0),
                float(car["tyreCondition"][0]),
            ),
            race_position=None if frame.get("place") is None else _whole_number(frame["place"]),
            # onRoad is the usable track-limits signal: `invalid` never fires
            # for them, not even on a lap with hundreds of off-road frames.
            out_track_limit=not bool(frame.get("onRoad", True)),
            ride_height_front_mm=float(car["rideHeightFront"]),
            ride_height_rear_mm=float(car["rideHeightRear"]),
            heading_x=heading_x,
            heading_z=heading_z,
            throttle=float(car["throttle"]),
            brake=float(car["brake"]),
            clutch=float(car["clutch"]),
            rpm=int(car["rpm"]),
            gear=int(car["gear"]),
            fuel_liters=float(car["fuel"]),
            fuel_capacity_liters=float(car["fuelCapacity"]),
            wheels=self._build_wheels(car, tyre_thermals=self._tyre_thermals),
            abs_active=flag_set(car, SW_ABS_ACTIVE),
            tc_active=flag_set(car, SW_TC_ACTIVE),
            longitudinal_g=longitudinal_g,
            lateral_g=lateral_g,
            vertical_g=vertical_g,
            yaw_rate_rad_s=rotation.yaw_rad_s,
            pitch_rate_rad_s=rotation.pitch_rad_s,
            pitch_rad=rotation.pitch_rad,
        )

    @classmethod
    def _wheel_compounds(cls, session: Dict[str, Any]) -> List[WheelCompoundData]:
        """One per corner, front and rear read separately from the fitted tyre parts (slots FL, FR, RL, RR)."""
        entry = cls._player_entry(session)
        front = entry.get("tyreFront") or "unknown"
        rear = entry.get("tyreRear") or "unknown"
        axle = (front, front, rear, rear)
        return [WheelCompoundData(index=i, tyre_compound=axle[i]) for i in range(WHEEL_SLOTS)]

    @classmethod
    def _compound_summary(cls, session: Dict[str, Any]) -> Optional[str]:
        entry = cls._player_entry(session)
        front, rear = entry.get("tyreFront"), entry.get("tyreRear")
        if not front and not rear:
            return None
        return front if front == rear else json.dumps({"fl": front, "fr": front, "rl": rear, "rr": rear})

    @staticmethod
    def _build_wheels(
        car: Dict[str, Any], tyre_thermals: Optional[CapabilityLatch] = None
    ) -> List[WheelData]:
        """Slots are FL, FR, RL, RR, pinned by the jbeam's own wheel names.

        Tyre temperatures are only real when a tyre model mod is installed
        (SW_TYRE_MEASURED set); placeholder values still pass through so the
        report can flag them rather than read as a transport failure.
        """
        measured = BeamNGConnector.tyre_data_is_measured(car)
        if tyre_thermals is not None:
            tyre_thermals.observe(measured)
        wheels = []
        for slot in range(WHEEL_SLOTS):
            slip_ratio, slip_angle = slip_ratio_and_angle(car, slot)
            # The mod publishes all four bands (tyrethermals.lua maps its skin
            # zones and core onto them).
            temps = resolve_tyre_temps(
                inner=float(car["tyreTempInner"][slot]),
                middle=float(car["tyreTempMiddle"][slot]),
                outer=float(car["tyreTempOuter"][slot]),
                core=float(car["tyreTempCore"][slot]),
            )
            wheels.append(
                WheelData(
                    index=slot,
                    tyre_overall_temp_celsius=float(car["tyreTemp"][slot]),
                    brake_temp_celsius=float(car["brakeTemp"][slot]),
                    tyre_pressure_kpa=float(car["tyrePressure"][slot]),
                    suspension_travel_mm=float(car["suspTravel"][slot]),
                    slip_ratio=slip_ratio,
                    slip_angle_rad=slip_angle,
                    rps=wheel_rps(car, slot),
                    tyre_temp_inner_celsius=temps.inner,
                    tyre_temp_middle_celsius=temps.middle,
                    tyre_temp_outer_celsius=temps.outer,
                    tyre_temp_core_celsius=temps.core,
                    steer_angle_rad=wheel_steer_angle_rad(car, slot),
                    load_n=float(car["load"][slot]),
                )
            )
        return wheels

    @staticmethod
    def tyre_data_is_measured(car: Dict[str, Any]) -> bool:
        return flag_set(car, SW_TYRE_MEASURED)

    def stop(self) -> None:
        # Release sockets even if polling misbehaves; a bound port blocks the next connector.
        try:
            super().stop()
        finally:
            self._streams.close()
