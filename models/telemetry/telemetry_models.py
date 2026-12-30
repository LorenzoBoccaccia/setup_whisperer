# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Runtime telemetry types.

Hot-path types are passive slots dataclasses built every frame without
validation; pre-flight-gated types have a sibling Pydantic schema in
`SCHEMA_FOR_DATACLASS` run once per `(source, type)` per session.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import ClassVar, Dict, List, Optional, Set, Tuple, Type
from uuid import UUID, uuid4

import numpy as np
from pydantic import BaseModel, Field, field_validator

from models.telemetry.field_defaults import declared_default
from models.telemetry.lap_frames import ARITY, TRANSIENT, LapFrames, columnar
from models.telemetry.lap_trace import LapTrace

# Fuel gained between the end of one lap and the start of the next that counts
# as a refuel rather than sensor noise (~0.001 L between adjacent frames).
REFUEL_DETECTION_LITERS = 0.5

# Largest fraction by which a lap's recorded time may differ from the time its
# own frames took before the two are taken to describe different laps. A lap
# beyond it can neither be a reference nor be compared against one.
LAP_TIME_FRAME_TOLERANCE = 0.01


@dataclass(slots=True, kw_only=True)
class WheelCompoundData:
    """Per-wheel tyre compound metadata."""

    index: int
    tyre_compound: str


@dataclass(frozen=True, slots=True)
class TyreTemps:
    """One wheel's tyre temperatures, with every band filled.

    `derived_surface` / `derived_core` flag bands substituted rather than
    reported, so the connector can raise the matching GameQuirk.
    """

    inner: float
    middle: float
    outer: float
    core: float
    derived_surface: bool = False
    derived_core: bool = False


def resolve_tyre_temps(
    *,
    inner: Optional[float] = None,
    middle: Optional[float] = None,
    outer: Optional[float] = None,
    core: Optional[float] = None,
) -> TyreTemps:
    """Fill the missing half of a sim's tyre temperature picture.

    Substitutes the absent family or band from the one that exists (middle band
    for a core, core for all three bands) and flags it derived. Pass `None` for
    anything unreported; at least one reading is required.
    """

    def reported(value: Optional[float]) -> Optional[float]:
        if value is None:
            return None
        value = float(value)
        return value if math.isfinite(value) else None

    inner, middle, outer, core = (
        reported(inner),
        reported(middle),
        reported(outer),
        reported(core),
    )

    surfaces = [v for v in (inner, middle, outer) if v is not None]
    if not surfaces and core is None:
        raise ValueError("resolve_tyre_temps needs at least one reported temperature")

    derived_surface = not surfaces
    derived_core = core is None

    if derived_core:
        # The middle band is the carcass's closest relative: it sits over the
        # thickest rubber and is least disturbed by shoulder loading. When
        # only edges are reported, their mean is the best stand-in.
        core = middle if middle is not None else sum(surfaces) / len(surfaces)

    if derived_surface:
        inner = middle = outer = core
    else:
        # A sim that reports bands can still leave one of them out; fill the gap
        # from the bands it did report rather than from the core, which is a
        # different measurement entirely.
        fill = sum(surfaces) / len(surfaces)
        inner = fill if inner is None else inner
        middle = fill if middle is None else middle
        outer = fill if outer is None else outer

    return TyreTemps(
        inner=inner,
        middle=middle,
        outer=outer,
        core=core,
        derived_surface=derived_surface,
        derived_core=derived_core,
    )


@columnar
@dataclass(slots=True, kw_only=True)
class WheelData:
    """Detailed telemetry for a single wheel."""

    index: int
    # The sim's own headline tyre temperature - the carcass reading in
    # AC/ACC/LMU, a load-biased skin average in BeamNG. Kept distinct from
    # `tyre_temp_core_celsius`; stored laps key on this field.
    tyre_overall_temp_celsius: float
    brake_temp_celsius: float
    tyre_pressure_kpa: float
    suspension_travel_mm: float
    slip_ratio: float
    slip_angle_rad: float
    rps: float
    # Across-tread bands and bulk carcass temperature. Live connectors fill
    # all four; None means a frame restored without these fields, and the
    # accessors below fall back to the headline reading.
    tyre_temp_inner_celsius: Optional[float] = None
    tyre_temp_middle_celsius: Optional[float] = None
    tyre_temp_outer_celsius: Optional[float] = None
    tyre_temp_core_celsius: Optional[float] = None
    # Where the wheel points off the car's nose, + towards the car's left:
    # steering lock plus toe, read at the wheel. Transient: held while the lap
    # is live, never stored.
    steer_angle_rad: Optional[float] = field(default=None, metadata={TRANSIENT: True})
    # Vertical load this corner carries in newtons, as the sim measures it (at
    # the tyre in AC/BeamNG, at the suspension in LMU; None where ACC publishes
    # none). Transient: held while the lap is live, never stored.
    load_n: Optional[float] = field(default=None, metadata={TRANSIENT: True})

    def core_temp_celsius(self) -> float:
        if self.tyre_temp_core_celsius is None:
            return self.tyre_overall_temp_celsius
        return self.tyre_temp_core_celsius

    def surface_temps_celsius(self) -> Tuple[float, float, float]:
        """(inner, middle, outer) across the tread, inboard edge first.

        Whether the spread is measured or substituted is a per-sim GameContext
        quirk, not a property of the frame.
        """
        bands = (
            self.tyre_temp_inner_celsius,
            self.tyre_temp_middle_celsius,
            self.tyre_temp_outer_celsius,
        )
        if any(band is None for band in bands):
            fallback = self.tyre_overall_temp_celsius
            return (fallback, fallback, fallback)
        return bands


@columnar
@dataclass(slots=True, kw_only=True)
class DriverTelemetry:
    """Real-time driver telemetry - shared in-memory, updated every frame."""

    driver_id: str
    is_player: bool
    car_name: str
    class_uuid: UUID
    class_label: str
    position_x: float
    position_y: float
    position_z: float
    speed_kph: float
    lap_progress: float
    lap_distance_meters: float
    lap_number: int
    is_valid_lap: bool
    is_in_pit: bool
    time_from_lap_start_ms: float
    session_time_s: float
    velocity_x: float
    velocity_y: float
    velocity_z: float
    wheel_compounds: List[WheelCompoundData]
    driver_name: Optional[str] = None
    session_time_remaining_s: Optional[float] = None
    is_jitter: bool = False
    last_lap_time: Optional[float] = None
    best_lap_time: Optional[float] = None
    race_position: Optional[int] = None
    current_tyre_age_laps: Optional[float] = None
    out_track_limit: Optional[bool] = None

    def __repr__(self) -> str:
        return (
            f"DriverTelemetry(driver_id={self.driver_id!r}, is_player={self.is_player}, "
            f"lap={self.lap_number}, dist={self.lap_distance_meters:.1f}m, "
            f"speed={self.speed_kph:.1f}kph, time={self.time_from_lap_start_ms:.0f}ms, "
            f"pos=({self.position_x:.2f}, {self.position_y:.2f}, {self.position_z:.2f}), "
            f"vel=({self.velocity_x:.2f}, {self.velocity_y:.2f}, {self.velocity_z:.2f}), "
            f"jitter={self.is_jitter}, valid={self.is_valid_lap})"
        )


@columnar
@dataclass(slots=True, kw_only=True)
class PlayerTelemetry(DriverTelemetry):
    """Extended telemetry for the player car, populated only when is_player=True."""

    ride_height_front_mm: float
    ride_height_rear_mm: float
    # Unit forward direction of the car's nose in world XZ, same frame as
    # velocity; reflects where the car points even stationary or sliding.
    # Optional so saved frames without it restore as None (see __setstate__).
    heading_x: Optional[float] = None
    heading_z: Optional[float] = None
    # Pedal travel, 0 released to 1 fully pressed.
    throttle: Optional[float] = None
    brake: Optional[float] = None
    clutch: Optional[float] = None
    rpm: Optional[int] = None
    gear: Optional[int] = None
    fuel_liters: Optional[float] = None
    fuel_capacity_liters: Optional[float] = None
    wheels: Optional[List[WheelData]] = field(default=None, metadata={ARITY: 4})
    # Driver-aid intervention flags: True = intervening this frame, False =
    # signal present but idle, None = no signal available (see __setstate__).
    abs_active: Optional[bool] = None
    tc_active: Optional[bool] = None
    # Acceleration in g across the road: longitudinal + forward (braking
    # negative), lateral + towards the car's left. Transient: never stored.
    longitudinal_g: Optional[float] = field(default=None, metadata={TRANSIENT: True})
    lateral_g: Optional[float] = field(default=None, metadata={TRANSIENT: True})
    # How fast the car turns, + towards its left, in rad/s. Transient.
    yaw_rate_rad_s: Optional[float] = field(default=None, metadata={TRANSIENT: True})
    # How fast the car's nose rises, + nose up, in rad/s. Transient.
    pitch_rate_rad_s: Optional[float] = field(default=None, metadata={TRANSIENT: True})
    # Angle of the car's nose above the horizon, + nose up, in rad. Transient.
    pitch_rad: Optional[float] = field(default=None, metadata={TRANSIENT: True})
    # Acceleration in g along the car's up axis, + upward and 0 at rest: a
    # compression reads positive, a crest negative. Transient: never stored.
    vertical_g: Optional[float] = field(default=None, metadata={TRANSIENT: True})
    # Aerodynamic load on each axle in newtons, + pressing the car down (an
    # axle the air lifts reads negative; None where the sim publishes none).
    # Transient: held while the lap is live, never stored.
    downforce_front_n: Optional[float] = field(default=None, metadata={TRANSIENT: True})
    downforce_rear_n: Optional[float] = field(default=None, metadata={TRANSIENT: True})


@dataclass(slots=True, kw_only=True)
class TelemetrySegment:
    """Standardized segment data from any simulator."""

    session_id: UUID
    driver_id: str
    lap_number: int
    segment_index: int
    elapsed_seconds: float

    def __repr__(self) -> str:
        return (
            f"TelemetrySegment(driver_id={self.driver_id!r}, lap={self.lap_number}, "
            f"index={self.segment_index}, time={self.elapsed_seconds:.2f})"
        )


@dataclass(slots=True, kw_only=True)
class TelemetryLap:
    """Standardized lap data from any simulator, with full frame history."""

    session_id: UUID
    driver_id: str
    lap_number: int
    lap_time_seconds: float
    is_valid: bool
    is_full_coverage: bool
    car_name: str
    is_player: bool
    frames: LapFrames[DriverTelemetry]
    lap_uuid: UUID = field(default_factory=uuid4)
    covered_segments: Set[int] = field(default_factory=set)
    pit_stop_count: int = 0
    is_complete: bool = False
    has_game_invalid_flag: bool = False
    has_flag: bool = False
    has_pit: bool = False
    has_jitter: bool = False
    has_teleport: bool = False
    has_out_of_track: bool = False
    has_impossible_avg_speed: bool = False
    has_time_frame_mismatch: bool = False
    segment_count: int = 0
    segment_speed_sum_kph: Dict[int, float] = field(default_factory=dict)
    segment_speed_count: Dict[int, int] = field(default_factory=dict)
    # Appended last: stored laps restore their fields by position.
    has_frame_gap: bool = False

    frame_type: ClassVar[Type[DriverTelemetry]] = DriverTelemetry

    @property
    def latest_frame(self) -> Optional[DriverTelemetry]:
        """The frame last added: the object itself, not a copy."""
        return self.frames.latest

    def frame_column(self, name: str) -> np.ndarray:
        """Every frame's value of a numeric field as float64, NaN where it is None."""
        return self.frames.column(name)

    def frame_columns(self) -> Dict[str, np.ndarray]:
        """Every numeric field of the frames by name, a wheel field as `wheels.field` with a column per wheel."""
        return self.frames.numeric_columns()

    def has_been_invalidated(self) -> bool:
        return (
            self.has_game_invalid_flag
            or self.has_flag
            or self.has_pit
            or self.has_jitter
            or self.has_teleport
            or self.has_out_of_track
        )

    def trace(self, track_length_m: float) -> LapTrace:
        """The lap's frames read as one pass from the start/finish line."""
        return LapTrace.from_samples(
            self.frame_column("lap_distance_meters"),
            self.frame_column("time_from_lap_start_ms"),
            track_length_m,
        )

    def reference_shortfall(
        self, track_length_m: float, *, tolerance: float = LAP_TIME_FRAME_TOLERANCE
    ) -> Optional[str]:
        """Why this lap cannot be a reference or a stored best, or None when it can.

        It must run line to line and its time must agree with its own frames
        within the tolerance. Judged from frames so the finalize-time flags are
        not required.
        """
        if len(self.frames) == 0:
            return "no frames"
        trace = self.trace(track_length_m)
        partial = trace.line_to_line_shortfall()
        if partial is not None:
            return partial
        if abs(trace.line_time_s - self.lap_time_seconds) > self.lap_time_seconds * tolerance:
            return f"lap time {self.lap_time_seconds:.3f}s disagrees with its frames ({trace.line_time_s:.3f}s)"
        return None

    @property
    def missing_segments(self) -> List[int]:
        if self.segment_count == 0:
            return []
        all_segments = set(range(self.segment_count))
        return sorted(all_segments - self.covered_segments)

    @property
    def physical_avg_kph(self) -> float:
        """Unweighted mean of per-segment mean ``speed_kph``.

        Built from per-frame instantaneous speed, independent of
        ``lap_time_seconds``; gates a corrupted (artificially short) lap time
        against a physical witness.
        """
        if not self.segment_speed_count:
            return 0.0
        total = 0.0
        for seg, count in self.segment_speed_count.items():
            total += self.segment_speed_sum_kph[seg] / count
        return total / len(self.segment_speed_count)

    @property
    def segment_coverage_ratio(self) -> float:
        """Fraction of the lap's segments that captured at least one frame.

        ``physical_avg_kph`` averages only covered segments, so a low ratio
        means the witness samples a biased subset and must not gate the lap time.
        """
        if self.segment_count <= 0:
            return 0.0
        return len(self.covered_segments) / self.segment_count

    @property
    def validation_cause(self) -> Optional[str]:
        if self.has_impossible_avg_speed:
            return "impossible_avg_speed"
        if self.has_time_frame_mismatch:
            return "time_frame_mismatch"
        if self.has_game_invalid_flag:
            return "game_invalid_flag"
        if self.has_flag:
            return "flag_on_lap"
        if self.has_pit:
            return "pit_lane_on_lap"
        if self.has_jitter or self.has_teleport:
            return "jitter_detected"
        if not self.is_full_coverage:
            return "partial_lap"
        if self.has_frame_gap:
            return "frame_gap"
        if self.segment_count and len(self.missing_segments) / self.segment_count > 0.02:
            return "missing_segments_too_many"
        return None

    @property
    def is_racing_valid(self) -> bool:
        """True unless a racing-rule violation makes the lap not count.

        Separates a racing invalidation (limits, flag, pit lap) from a
        trace-quality problem; trace validity is carried by ``is_valid`` /
        ``validation_cause``.
        """
        return not (
            self.has_game_invalid_flag
            or self.has_out_of_track
            or self.has_flag
            or self.has_pit
        )

    def add_frame(
        self,
        frame: DriverTelemetry,
        segment_length_m: float,
        track_length_m: float,
        flag_yellow: bool = False,
        flag_other: bool = False,
    ) -> None:
        """Add a frame and incrementally update validation state.

        Spreads validation work across the lap instead of spiking on completion.
        """
        if frame.lap_number != self.lap_number:
            raise ValueError(f"Cannot add frame from lap {frame.lap_number} to lap {self.lap_number}")

        if not frame.is_valid_lap:
            self.has_game_invalid_flag = True

        if flag_yellow or flag_other:
            self.has_flag = True

        if frame.is_in_pit:
            self.has_pit = True

        if frame.is_jitter:
            self.has_jitter = True

        if frame.out_track_limit:
            self.has_out_of_track = True

        if self.segment_count == 0:
            self.segment_count = max(1, math.ceil(track_length_m / segment_length_m))

        segment_index = int(frame.lap_distance_meters // segment_length_m)
        if segment_index >= self.segment_count:
            segment_index = segment_index % self.segment_count
        self.covered_segments.add(segment_index)
        self.segment_speed_sum_kph[segment_index] = (
            self.segment_speed_sum_kph.get(segment_index, 0.0) + frame.speed_kph
        )
        self.segment_speed_count[segment_index] = (
            self.segment_speed_count.get(segment_index, 0) + 1
        )

        self.frames.append(frame)


@dataclass(slots=True, kw_only=True)
class PlayerTelemetryLap(TelemetryLap):
    """Standardized lap data for the player.

    `frames` holds PlayerTelemetry; the annotation isn't re-declared here to
    keep slots inheritance clean.
    """

    frame_type: ClassVar[Type[DriverTelemetry]] = PlayerTelemetry


# Persisted blobs predate the slots-dataclass pickle format and must load; this
# __setstate__ converts them: legacy states populate slots by field name while
# current tuples take the usual path.


# Local aliases avoid shadowing the `dataclasses` module re-import at call time.
from dataclasses import fields as _dc_fields, MISSING as _DC_MISSING


def _seed_field_defaults(self) -> None:
    for f in _dc_fields(self):
        default = declared_default(f)
        # A required field has no default; the caller is expected to set it.
        if default is not _DC_MISSING:
            object.__setattr__(self, f.name, default)


def _set_fields_from_dict(self, values) -> None:
    for name, value in values.items():
        try:
            object.__setattr__(self, name, value)
        except AttributeError:
            # Unknown or removed field on the current dataclass; skip it.
            pass


def _legacy_compatible_setstate(self, state):
    """__setstate__ accepting the current and two legacy pickle formats.

    Current: tuple of field values in ``dataclasses.fields()`` order. Pydantic
    v2: dict with keys under ``__dict__``. PEP 307: ``(dict_state, slot_state)``
    2-tuple. Every path seeds declared defaults before overlaying stored values.
    """
    if isinstance(state, dict):
        _seed_field_defaults(self)
        _set_fields_from_dict(self, state.get("__dict__", state))
        return

    if isinstance(state, tuple):
        # Distinguish PEP-307 (dict_state, slot_state) from the slots-dataclass
        # tuple; the entry-type check disambiguates 2-field types too.
        is_pep307 = (
            len(state) == 2
            and (state[0] is None or isinstance(state[0], dict))
            and (state[1] is None or isinstance(state[1], dict))
        )
        if is_pep307:
            _seed_field_defaults(self)
            if isinstance(state[0], dict):
                _set_fields_from_dict(self, state[0])
            if isinstance(state[1], dict):
                _set_fields_from_dict(self, state[1])
            return

        fields = _dc_fields(self)
        # A tuple written before a field was appended is shorter than today's
        # field list; seed defaults first so trailing slots are not left unset.
        if len(state) < len(fields):
            _seed_field_defaults(self)
        for f, value in zip(fields, state):
            object.__setattr__(self, f.name, value)
        return

    raise TypeError(
        f"Unsupported pickle state for {type(self).__name__}: {type(state).__name__}"
    )


def _telemetry_lap_setstate(self, state):
    """Restore a lap; one stored with a list of frames gets them as LapFrames of its frame type."""
    _legacy_compatible_setstate(self, state)
    if isinstance(self.frames, list):
        self.frames = LapFrames.of(self.frame_type, self.frames)


WheelCompoundData.__setstate__ = _legacy_compatible_setstate
WheelData.__setstate__ = _legacy_compatible_setstate
DriverTelemetry.__setstate__ = _legacy_compatible_setstate
PlayerTelemetry.__setstate__ = _legacy_compatible_setstate
TelemetrySegment.__setstate__ = _legacy_compatible_setstate
TelemetryLap.__setstate__ = _telemetry_lap_setstate
PlayerTelemetryLap.__setstate__ = _telemetry_lap_setstate


def _finite_or_none(value: Optional[float], field_name: str) -> Optional[float]:
    if value is not None and not math.isfinite(value):
        raise ValueError(f"Invalid {field_name}: {value}")
    return value


class WheelCompoundDataSchema(BaseModel):
    index: int = Field(ge=0, le=3, description="Wheel index (0=FL, 1=FR, 2=RL, 3=RR)")
    tyre_compound: str = Field(description="Tyre compound name")


class WheelDataSchema(BaseModel):
    index: int = Field(ge=0, le=3, description="Wheel index (0=FL, 1=FR, 2=RL, 3=RR)")
    tyre_overall_temp_celsius: float = Field(description="Tyre carcass temperature in Celsius")
    brake_temp_celsius: float = Field(description="Brake temperature in Celsius")
    tyre_pressure_kpa: float = Field(ge=0.0, description="Tyre pressure in kPa")
    suspension_travel_mm: float = Field(
        description="Suspension compression in mm (0 = fully extended, positive = compression)"
    )
    slip_ratio: float = Field(description="Tyre slip ratio (unitless)")
    slip_angle_rad: float = Field(description="Tyre slip angle in radians (signed lateral, abs longitudinal)")
    rps: float = Field(ge=0.0, description="Wheel rotational speed in revolutions per second")
    tyre_temp_inner_celsius: Optional[float] = Field(
        default=None, description="Inboard tread band temperature in Celsius"
    )
    tyre_temp_middle_celsius: Optional[float] = Field(
        default=None, description="Middle tread band temperature in Celsius"
    )
    tyre_temp_outer_celsius: Optional[float] = Field(
        default=None, description="Outboard tread band temperature in Celsius"
    )
    tyre_temp_core_celsius: Optional[float] = Field(
        default=None, description="Tyre core/carcass temperature in Celsius"
    )
    steer_angle_rad: Optional[float] = Field(
        default=None,
        gt=-math.pi / 2,
        lt=math.pi / 2,
        description="Angle the wheel points off the car's nose in radians, + towards the car's left",
    )
    load_n: Optional[float] = Field(default=None, description="Vertical load the corner carries in newtons")

    @field_validator(
        "tyre_temp_inner_celsius",
        "tyre_temp_middle_celsius",
        "tyre_temp_outer_celsius",
        "tyre_temp_core_celsius",
        "steer_angle_rad",
        "load_n",
    )
    @classmethod
    def _validate_optional_wheel_float(cls, value: Optional[float], info) -> Optional[float]:
        # None is a restored lap. A live connector reaching pre-flight has
        # resolved every channel, so NaN here is an unread shared-memory field.
        return _finite_or_none(value, info.field_name)

    @field_validator("slip_ratio", "slip_angle_rad", "rps")
    @classmethod
    def _validate_wheel_float(cls, value: float, info) -> float:
        if value is None:
            raise ValueError(f"{info.field_name} missing from wheel data")
        if not math.isfinite(value):
            raise ValueError(f"Invalid {info.field_name}: {value}")
        return value


class DriverTelemetrySchema(BaseModel):
    driver_id: str
    is_player: bool
    car_name: str
    class_uuid: UUID
    class_label: str
    position_x: float = Field(description="World X position in meters")
    position_y: float = Field(description="World Y position in meters")
    position_z: float = Field(description="World Z position in meters")
    speed_kph: float = Field(ge=0, description="Speed in kph")
    lap_progress: float = Field(ge=0, le=1, description="Lap progress ratio (0.0-1.0)")
    lap_distance_meters: float = Field(ge=0, description="Lap distance in meters")
    lap_number: int = Field(ge=0)
    is_valid_lap: bool
    is_in_pit: bool
    time_from_lap_start_ms: float = Field(ge=0, description="Lap time from start in milliseconds")
    session_time_s: float = Field(description="Absolute session time in seconds", ge=0)
    velocity_x: float = Field(description="Velocity X in meters per second")
    velocity_y: float = Field(description="Velocity Y in meters per second")
    velocity_z: float = Field(description="Velocity Z in meters per second")
    wheel_compounds: List[WheelCompoundDataSchema] = Field(
        description="Per-wheel tyre compound metadata (4 entries)"
    )
    driver_name: Optional[str] = Field(default=None, description="Driver name if available")
    session_time_remaining_s: Optional[float] = Field(
        default=None, description="Remaining session time in seconds"
    )
    is_jitter: bool = Field(default=False, description="Frame has jitter (teleport/velocity mismatch)")
    last_lap_time: Optional[float] = Field(default=None, description="Last completed lap time in seconds")
    best_lap_time: Optional[float] = Field(default=None, description="Best valid lap time in seconds")
    race_position: Optional[int] = None
    current_tyre_age_laps: Optional[float] = Field(default=None, description="Current tyre age in laps")
    out_track_limit: Optional[bool] = None

    @field_validator(
        "position_x", "position_y", "position_z",
        "velocity_x", "velocity_y", "velocity_z",
        "speed_kph", "lap_distance_meters",
    )
    @classmethod
    def _validate_finite_float(cls, value: float, info) -> float:
        # Pydantic accepts NaN/Inf for plain floats by default; reject them so
        # pre-flight surfaces uninitialized shared-memory reads.
        if not math.isfinite(value):
            raise ValueError(f"{info.field_name} must be finite, got {value!r}")
        return value


class PlayerTelemetrySchema(DriverTelemetrySchema):
    ride_height_front_mm: float = Field(description="Front ride height in mm")
    ride_height_rear_mm: float = Field(description="Rear ride height in mm")
    heading_x: float = Field(description="Unit forward direction X in world XZ plane (same frame as velocity_x)")
    heading_z: float = Field(description="Unit forward direction Z in world XZ plane (same frame as velocity_z)")
    throttle: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    brake: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    clutch: Optional[float] = Field(default=None, ge=0.0, le=1.0, description="Pedal travel, 0 released to 1 fully pressed")
    rpm: Optional[int] = Field(default=None, ge=0)
    gear: Optional[int] = Field(default=None, description="-1=reverse, 0=neutral, 1+=forward")
    fuel_liters: Optional[float] = None
    fuel_capacity_liters: Optional[float] = None
    wheels: Optional[List[WheelDataSchema]] = None
    abs_active: Optional[bool] = Field(
        default=None, description="True=ABS intervening, False=signal present but idle, None=sim provides no signal"
    )
    tc_active: Optional[bool] = Field(
        default=None, description="True=TC intervening, False=signal present but idle, None=sim provides no signal"
    )
    longitudinal_g: Optional[float] = Field(
        default=None, description="Acceleration along the car's nose in g, braking negative"
    )
    lateral_g: Optional[float] = Field(
        default=None, description="Acceleration across the car in g, + towards the car's left"
    )
    yaw_rate_rad_s: Optional[float] = Field(
        default=None, description="How fast the car turns in rad/s, + towards the car's left"
    )
    pitch_rate_rad_s: Optional[float] = Field(
        default=None, description="How fast the car's nose rises in rad/s, + nose up"
    )
    pitch_rad: Optional[float] = Field(
        default=None, description="Angle of the car's nose above the horizon in rad, + nose up"
    )
    vertical_g: Optional[float] = Field(
        default=None, description="Acceleration along the car's up axis in g, + upward, 0 at rest"
    )
    downforce_front_n: Optional[float] = Field(
        default=None, description="Aerodynamic load on the front axle in newtons, + pressing the car down"
    )
    downforce_rear_n: Optional[float] = Field(
        default=None, description="Aerodynamic load on the rear axle in newtons, + pressing the car down"
    )

    @field_validator(
        "longitudinal_g", "lateral_g", "vertical_g", "yaw_rate_rad_s", "pitch_rate_rad_s", "pitch_rad",
        "downforce_front_n", "downforce_rear_n",
    )
    @classmethod
    def _validate_optional_player_float(cls, value: Optional[float], info) -> Optional[float]:
        return _finite_or_none(value, info.field_name)

    @field_validator("wheels")
    @classmethod
    def _validate_wheels(cls, value: Optional[List[WheelDataSchema]]) -> Optional[List[WheelDataSchema]]:
        if value is None:
            return value
        if len(value) != 4:
            raise ValueError("wheels must contain 4 entries")
        indices = [wheel.index for wheel in value]
        if indices != [0, 1, 2, 3]:
            raise ValueError("wheels must be ordered [0, 1, 2, 3]")
        return value

    @field_validator("ride_height_front_mm", "ride_height_rear_mm", "heading_x", "heading_z")
    @classmethod
    def _validate_finite_player_float(cls, value: float, info) -> float:
        if value is None:
            raise ValueError(f"{info.field_name} missing from player telemetry")
        if not math.isfinite(value):
            raise ValueError(f"Invalid {info.field_name}: {value}")
        return value


# Maps each pre-flight-gated dataclass to its Pydantic validation schema.
# TrackingConnector._preflight_check uses this to validate the first sample of
# each (source, dataclass_type) pair seen during LOADED.
SCHEMA_FOR_DATACLASS: Dict[Type, Type[BaseModel]] = {
    WheelCompoundData: WheelCompoundDataSchema,
    WheelData: WheelDataSchema,
    DriverTelemetry: DriverTelemetrySchema,
    PlayerTelemetry: PlayerTelemetrySchema,
}
