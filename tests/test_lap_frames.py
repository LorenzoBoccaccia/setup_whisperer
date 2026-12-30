# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""LapFrames: a lap's frames held as columns and read back as frames."""

import dataclasses
import gc
import pickle
import sys
import threading
import time
import types
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from uuid import UUID, uuid4

import numpy as np
import pytest
from hypothesis import given, strategies as st

from models.telemetry import (
    DriverTelemetry,
    LapFrames,
    PlayerTelemetry,
    PlayerTelemetryLap,
    TelemetryLap,
    WheelCompoundData,
    WheelData,
)
from models.telemetry.lap_frames import ARITY, TRANSIENT, columnar

CLASS_UUIDS = (uuid4(), uuid4())
SOFTS = [WheelCompoundData(index=i, tyre_compound="Soft") for i in range(4)]
MEDIUMS = [WheelCompoundData(index=i, tyre_compound="Medium") for i in range(4)]

finite = st.floats(allow_nan=False, allow_infinity=False)
int64 = st.integers(min_value=-(2**63), max_value=2**63 - 1)

# Few distinct values per non-numeric field, so runs change mid-lap and repeat.
driver_fields = dict(
    driver_id=st.sampled_from(["d1", "d2"]),
    is_player=st.booleans(),
    car_name=st.sampled_from(["Car A", "Car B"]),
    class_uuid=st.sampled_from(CLASS_UUIDS),
    class_label=st.sampled_from(["GT3", "Hypercar"]),
    position_x=finite,
    position_y=finite,
    position_z=finite,
    speed_kph=finite,
    lap_progress=finite,
    lap_distance_meters=finite,
    lap_number=int64,
    is_valid_lap=st.booleans(),
    is_in_pit=st.booleans(),
    time_from_lap_start_ms=finite,
    session_time_s=finite,
    velocity_x=finite,
    velocity_y=finite,
    velocity_z=finite,
    wheel_compounds=st.sampled_from([SOFTS, MEDIUMS]),
    driver_name=st.none() | st.sampled_from(["Ann", "Bob"]),
    session_time_remaining_s=st.none() | finite,
    is_jitter=st.booleans(),
    last_lap_time=st.none() | finite,
    best_lap_time=st.none() | finite,
    race_position=st.none() | int64,
    current_tyre_age_laps=st.none() | finite,
    out_track_limit=st.none() | st.booleans(),
)
wheel_strategy = st.builds(
    WheelData,
    index=st.integers(min_value=0, max_value=3),
    tyre_overall_temp_celsius=finite,
    brake_temp_celsius=finite,
    tyre_pressure_kpa=finite,
    suspension_travel_mm=finite,
    slip_ratio=finite,
    slip_angle_rad=finite,
    rps=finite,
    tyre_temp_inner_celsius=st.none() | finite,
    tyre_temp_middle_celsius=st.none() | finite,
    tyre_temp_outer_celsius=st.none() | finite,
    tyre_temp_core_celsius=st.none() | finite,
    steer_angle_rad=st.none() | finite,
    load_n=st.none() | finite,
)
FRAME_STRATEGIES = {
    DriverTelemetry: st.builds(DriverTelemetry, **driver_fields),
    PlayerTelemetry: st.builds(
        PlayerTelemetry,
        **driver_fields,
        ride_height_front_mm=finite,
        ride_height_rear_mm=finite,
        heading_x=st.none() | finite,
        heading_z=st.none() | finite,
        throttle=st.none() | finite,
        brake=st.none() | finite,
        clutch=st.none() | finite,
        rpm=st.none() | int64,
        gear=st.none() | int64,
        fuel_liters=st.none() | finite,
        fuel_capacity_liters=st.none() | finite,
        wheels=st.none() | st.builds(list) | st.lists(wheel_strategy, min_size=4, max_size=4),
        abs_active=st.none() | st.booleans(),
        tc_active=st.none() | st.booleans(),
        longitudinal_g=st.none() | finite,
        lateral_g=st.none() | finite,
        vertical_g=st.none() | finite,
        downforce_front_n=st.none() | finite,
        downforce_rear_n=st.none() | finite,
    ),
}


def _frame(index: int, frame_type=DriverTelemetry, **overrides) -> DriverTelemetry:
    """A frame every field of which is determined by its index."""
    fields = dict(
        driver_id="d1", is_player=False, car_name="Car A", class_uuid=CLASS_UUIDS[0], class_label="GT3",
        position_x=index * 1.5, position_y=-index * 0.5, position_z=index * 2.0, speed_kph=100.0 + index,
        lap_progress=index / 1e6, lap_distance_meters=index * 3.0, lap_number=7, is_valid_lap=True,
        is_in_pit=False, time_from_lap_start_ms=index * 16.0, session_time_s=500.0 + index,
        velocity_x=index * 0.1, velocity_y=0.0, velocity_z=-index * 0.1, wheel_compounds=SOFTS,
        driver_name="Ann", session_time_remaining_s=None if index % 3 else 3600.0 - index,
        race_position=index % 30 + 1, current_tyre_age_laps=index / 100.0,
        out_track_limit=None if index % 5 else bool(index % 2),
    )
    fields.update(overrides)
    return frame_type(**fields)


def _wheels(index: int) -> List[WheelData]:
    """Four wheels every field of which is determined by the frame's index and the slot."""
    return [
        WheelData(
            index=slot, tyre_overall_temp_celsius=80.0 + index + slot, brake_temp_celsius=400.0 - index,
            tyre_pressure_kpa=170.0 + slot, suspension_travel_mm=index * 0.01 - slot, slip_ratio=-index / 1e4,
            slip_angle_rad=slot / 100.0, rps=index / 10.0, tyre_temp_inner_celsius=81.0 + slot,
            tyre_temp_middle_celsius=82.0 + slot, tyre_temp_outer_celsius=83.0 + slot,
            tyre_temp_core_celsius=None if slot % 2 else 85.0 + index,
        )
        for slot in range(4)
    ]


def _player_frame(index: int, **overrides) -> PlayerTelemetry:
    """A player frame every field of which, wheels included, is determined by its index."""
    fields = dict(
        is_player=True, ride_height_front_mm=50.0 + index / 100.0, ride_height_rear_mm=60.0, heading_x=1.0,
        heading_z=0.0, throttle=(index % 10) / 10.0, brake=None if index % 7 else 0.5, clutch=0.0,
        rpm=6000 + index, gear=index % 6 + 1, fuel_liters=80.0 - index / 1000.0, fuel_capacity_liters=100.0,
        wheels=_wheels(index), abs_active=None if index % 4 else bool(index % 8), tc_active=False,
    )
    fields.update(overrides)
    return _frame(index, PlayerTelemetry, **fields)


FRAME_BUILDERS = {DriverTelemetry: _frame, PlayerTelemetry: _player_frame}
both_frame_types = pytest.mark.parametrize("frame_type", [DriverTelemetry, PlayerTelemetry], ids=lambda t: t.__name__)


def _as_stored(record):
    """The record as a lap restored from storage holds it: every transient field at its default."""
    changes = {
        field.name: field.default for field in dataclasses.fields(record) if field.metadata.get(TRANSIENT)
    }
    if getattr(record, "wheels", None):
        changes["wheels"] = [_as_stored(wheel) for wheel in record.wheels]
    return dataclasses.replace(record, **changes)


def _native(value) -> bool:
    return type(value) in (float, int, bool, str, UUID, list, type(None))


def _values_that_are_not_native(record) -> List[str]:
    """Fields of a record, and of any wheels it holds, whose value is not a plain Python value."""
    names = [name for name in type(record).__dataclass_fields__ if not _native(getattr(record, name))]
    for wheel in getattr(record, "wheels", None) or []:
        names.extend(_values_that_are_not_native(wheel))
    return names


@both_frame_types
@given(data=st.data())
def test_every_frame_reads_back_as_it_was_appended(frame_type, data):
    frames = data.draw(st.lists(FRAME_STRATEGIES[frame_type], min_size=1, max_size=40))
    lap_frames = LapFrames.of(frame_type, frames)

    assert len(lap_frames) == len(frames)
    assert list(lap_frames) == frames
    for index in range(len(frames)):
        assert lap_frames[index] == frames[index]
        assert lap_frames[index - len(frames)] == frames[index]
    assert lap_frames.latest is frames[-1]


@both_frame_types
@given(data=st.data())
def test_a_pickled_lap_restores_native_python_values(frame_type, data):
    frames = data.draw(st.lists(FRAME_STRATEGIES[frame_type], min_size=1, max_size=40))
    restored = pickle.loads(pickle.dumps(LapFrames.of(frame_type, frames)))

    assert list(restored) == [_as_stored(frame) for frame in frames]
    assert restored.latest == _as_stored(frames[-1])
    for frame in restored:
        assert _values_that_are_not_native(frame) == []
    assert type(restored[0].is_player) is bool
    assert type(restored[0].lap_number) is int
    assert type(restored[0].speed_kph) is float


def test_a_read_frame_is_a_copy_detached_from_the_lap():
    lap_frames = LapFrames.of(PlayerTelemetry, [_player_frame(0)])
    record = lap_frames[0]
    record.speed_kph = -1.0
    record.wheel_compounds.append(WheelCompoundData(index=4, tyre_compound="Wet"))
    record.wheels[0].rps = -1.0
    record.wheels.pop()

    assert lap_frames[0] == _player_frame(0)


def test_a_frame_holds_all_four_wheels_none_or_an_empty_list():
    frames = [
        _player_frame(0, wheels=None),
        _player_frame(1, wheels=[]),
        _player_frame(2),
        _player_frame(3, wheels=None),
        _player_frame(4),
    ]
    lap_frames = LapFrames.of(PlayerTelemetry, frames)

    assert [frame.wheels for frame in lap_frames] == [None, [], _wheels(2), None, _wheels(4)]
    assert list(pickle.loads(pickle.dumps(lap_frames))) == frames


@pytest.mark.parametrize("count", [1, 3, 5])
def test_a_frame_with_any_other_number_of_wheels_is_refused(count):
    wheels = (_wheels(0) + _wheels(1))[:count]

    with pytest.raises(ValueError):
        LapFrames(PlayerTelemetry).append(_player_frame(0, wheels=wheels))


def test_a_wheel_list_holds_wheels_only():
    not_wheels = [WheelCompoundData(index=slot, tyre_compound="Soft") for slot in range(4)]

    with pytest.raises(TypeError):
        LapFrames(PlayerTelemetry).append(_player_frame(0, wheels=not_wheels))


def test_a_column_is_every_frames_value_as_float64_with_nan_for_none():
    lap_frames = LapFrames.of(DriverTelemetry, [_frame(i) for i in range(6)])

    np.testing.assert_array_equal(lap_frames.column("lap_distance_meters"), [0.0, 3.0, 6.0, 9.0, 12.0, 15.0])
    np.testing.assert_array_equal(lap_frames.column("lap_number"), [7.0] * 6)
    np.testing.assert_array_equal(lap_frames.column("session_time_remaining_s"), [3600.0] + [np.nan] * 2 + [3597.0] + [np.nan] * 2)
    assert lap_frames.column("is_in_pit").dtype == np.float64


def test_a_column_is_a_copy_so_the_lap_can_still_grow():
    lap_frames = LapFrames.of(DriverTelemetry, [_frame(0)])
    distances = lap_frames.column("lap_distance_meters")
    lap_frames.append(_frame(1))
    distances[0] = 99.0

    np.testing.assert_array_equal(lap_frames.column("lap_distance_meters"), [0.0, 3.0])


def test_a_field_that_is_not_a_number_has_no_column():
    with pytest.raises(TypeError):
        LapFrames.of(DriverTelemetry, [_frame(0)]).column("driver_name")


def test_the_numeric_columns_are_every_number_the_frames_carry():
    lap_frames = LapFrames.of(PlayerTelemetry, [_player_frame(i, downforce_front_n=-100.0 * i) for i in range(3)])
    columns = lap_frames.numeric_columns()

    np.testing.assert_array_equal(columns["lap_distance_meters"], lap_frames.column("lap_distance_meters"))
    np.testing.assert_array_equal(columns["brake"], [0.5, np.nan, np.nan])
    np.testing.assert_array_equal(columns["downforce_front_n"], [0.0, -100.0, -200.0])
    np.testing.assert_array_equal(columns["downforce_rear_n"], [np.nan] * 3)
    assert not {"driver_name", "car_name", "class_uuid", "wheel_compounds", "wheels"} & columns.keys()


def test_a_wheel_field_is_a_numeric_column_with_a_row_per_frame_and_a_column_per_wheel():
    frames = [_player_frame(0), _player_frame(1, wheels=None), _player_frame(2, wheels=[]), _player_frame(3)]
    columns = LapFrames.of(PlayerTelemetry, frames).numeric_columns()

    np.testing.assert_array_equal(
        columns["wheels.tyre_pressure_kpa"],
        [[170.0, 171.0, 172.0, 173.0], [np.nan] * 4, [np.nan] * 4, [170.0, 171.0, 172.0, 173.0]],
    )
    np.testing.assert_array_equal(columns["wheels.tyre_temp_core_celsius"][3], [88.0, np.nan, 88.0, np.nan])
    assert columns["wheels.steer_angle_rad"].shape == (4, 4)


def test_a_lap_holds_frames_of_its_exact_type_only():
    with pytest.raises(TypeError):
        LapFrames(DriverTelemetry).append(_player_frame(0))
    with pytest.raises(TypeError):
        LapFrames(PlayerTelemetry).append(_frame(0))
    with pytest.raises(TypeError):
        LapFrames(WheelCompoundData)


def test_an_index_is_one_frame_within_the_lap():
    lap_frames = LapFrames.of(DriverTelemetry, [_frame(i) for i in range(3)])

    with pytest.raises(IndexError):
        lap_frames[3]
    with pytest.raises(IndexError):
        lap_frames[-4]
    with pytest.raises(TypeError):
        lap_frames[0:2]


def test_a_field_no_column_can_hold_fails_where_the_frame_is_declared():
    @dataclass(slots=True, kw_only=True)
    class Unstorable:
        lap_number: int
        per_wheel: Dict[str, float]

    @dataclass(slots=True, kw_only=True)
    class UndeclaredArity:
        wheels: Optional[List[WheelData]] = None

    @dataclass(slots=True, kw_only=True)
    class ArityOnANumber:
        lap_number: int = field(default=0, metadata={ARITY: 4})

    @dataclass(slots=True, kw_only=True)
    class ArityOfUncolumnarRecords:
        compounds: List[WheelCompoundData] = field(default_factory=list, metadata={ARITY: 4})

    @dataclass(slots=True, kw_only=True)
    class TransientWithoutDefault:
        lateral_g: float = field(metadata={TRANSIENT: True})

    for frame_type in (
        Unstorable,
        UndeclaredArity,
        ArityOnANumber,
        ArityOfUncolumnarRecords,
        TransientWithoutDefault,
    ):
        with pytest.raises(TypeError):
            columnar(frame_type)


def test_a_transient_field_is_read_back_live_and_never_stored():
    frames = [
        _player_frame(
            index,
            lateral_g=index / 2.0,
            wheels=[dataclasses.replace(wheel, steer_angle_rad=index / 10.0) for wheel in _wheels(index)],
        )
        for index in range(3)
    ]
    lap_frames = LapFrames.of(PlayerTelemetry, frames)
    _frame_type, _count, stored = lap_frames.__getstate__()
    _lengths, wheel_columns = stored["wheels"]
    restored = pickle.loads(pickle.dumps(lap_frames))

    assert [frame.lateral_g for frame in lap_frames] == [0.0, 0.5, 1.0]
    assert [frame.wheels[0].steer_angle_rad for frame in lap_frames] == [0.0, 0.1, 0.2]
    assert "lateral_g" not in stored and "steer_angle_rad" not in wheel_columns
    assert [frame.lateral_g for frame in restored] == [None] * 3
    assert [wheel.steer_angle_rad for frame in restored for wheel in frame.wheels] == [None] * 12


def test_a_stored_lap_missing_a_defaulted_column_restores_it_as_the_default():
    frame_type, count, stored = LapFrames.of(DriverTelemetry, [_frame(0), _frame(1)]).__getstate__()
    del stored["out_track_limit"], stored["is_jitter"]
    restored = LapFrames.__new__(LapFrames)
    restored.__setstate__((frame_type, count, stored))

    assert [frame.out_track_limit for frame in restored] == [None, None]
    assert [frame.is_jitter for frame in restored] == [False, False]


def test_a_stored_lap_missing_a_required_column_does_not_restore():
    frame_type, count, stored = LapFrames.of(DriverTelemetry, [_frame(0)]).__getstate__()
    del stored["speed_kph"]

    with pytest.raises(ValueError):
        LapFrames.__new__(LapFrames).__setstate__((frame_type, count, stored))


def test_stored_wheels_missing_a_defaulted_column_restore_it_as_the_default():
    frames = [_player_frame(0), _player_frame(1, wheels=None), _player_frame(2)]
    frame_type, count, stored = LapFrames.of(PlayerTelemetry, frames).__getstate__()
    _lengths, wheel_columns = stored["wheels"]
    del wheel_columns["tyre_temp_core_celsius"]
    restored = LapFrames.__new__(LapFrames)
    restored.__setstate__((frame_type, count, stored))

    assert restored[1].wheels is None
    for index in (0, 2):
        assert [wheel.tyre_temp_core_celsius for wheel in restored[index].wheels] == [None] * 4
        assert [wheel.rps for wheel in restored[index].wheels] == [wheel.rps for wheel in _wheels(index)]


LAP_TYPES ={DriverTelemetry: TelemetryLap, PlayerTelemetry: PlayerTelemetryLap}


def _lap(frame_type, frames) -> TelemetryLap:
    return LAP_TYPES[frame_type](
        session_id=uuid4(), driver_id="d1", lap_number=7, lap_time_seconds=90.0, is_valid=True,
        is_full_coverage=True, car_name="Car A", is_player=frame_type is PlayerTelemetry, frames=frames,
    )


@both_frame_types
def test_a_lap_stored_with_a_list_of_frames_restores_as_columns(frame_type):
    frames = [FRAME_BUILDERS[frame_type](i, driver_name="Ann" if i < 2 else "Bob") for i in range(4)]
    restored = pickle.loads(pickle.dumps(_lap(frame_type, frames)))

    assert type(restored) is LAP_TYPES[frame_type]
    assert repr(restored.frames) == f"LapFrames({frame_type.__name__}, 4 frames)"
    assert list(restored.frames) == frames
    assert restored.latest_frame == frames[-1]


@both_frame_types
def test_both_lap_kinds_answer_their_newest_frame_and_columns(frame_type):
    lap = _lap(frame_type, LapFrames(frame_type))
    assert isinstance(lap.frames, Sequence)
    assert lap.latest_frame is None

    frame = FRAME_BUILDERS[frame_type](0)
    lap.add_frame(frame, segment_length_m=10.0, track_length_m=1000.0)
    assert lap.latest_frame is frame
    np.testing.assert_array_equal(lap.frame_column("speed_kph"), [100.0])


@both_frame_types
def test_a_reader_never_sees_half_an_appended_frame(frame_type):
    frame_count = 20_000
    frames = [FRAME_BUILDERS[frame_type](i) for i in range(frame_count)]
    lap_frames = LapFrames(frame_type)
    torn = []
    done = threading.Event()

    def read():
        while not done.is_set():
            count = len(lap_frames)
            if not count:
                continue
            newest = lap_frames[-1]
            # Every field of a frame follows from its index, and so does its distance.
            newest_index = round(newest.lap_distance_meters / 3.0)
            if lap_frames[count - 1] != frames[count - 1] or newest != frames[newest_index]:
                torn.append(count)

    switch_interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    reader = threading.Thread(target=read)
    reader.start()
    try:
        for frame in frames:
            lap_frames.append(frame)
    finally:
        done.set()
        reader.join()
        sys.setswitchinterval(switch_interval)

    assert torn == []


def _tracked_objects_held_by(root) -> int:
    """GC-tracked objects reachable from root, not counting classes, modules and functions."""
    seen = {id(root)}
    pending = [root]
    while pending:
        for referent in gc.get_referents(pending.pop()):
            if (
                id(referent) in seen
                or not gc.is_tracked(referent)
                or isinstance(referent, (type, types.ModuleType, types.FunctionType, types.BuiltinFunctionType))
            ):
                continue
            seen.add(id(referent))
            pending.append(referent)
    return len(seen)


@pytest.mark.parametrize(
    "frame_type, most_objects",
    [(DriverTelemetry, 100), (PlayerTelemetry, 200)],
    ids=["DriverTelemetry", "PlayerTelemetry"],
)
def test_a_long_lap_costs_the_garbage_collector_a_fixed_handful_of_objects(frame_type, most_objects):
    build = FRAME_BUILDERS[frame_type]
    short_lap = LapFrames.of(frame_type, (build(i) for i in range(100)))
    long_lap = LapFrames.of(frame_type, (build(i) for i in range(10_000)))

    tracked = _tracked_objects_held_by(long_lap)
    print(f"GC-tracked objects held by a 10,000-frame {frame_type.__name__} lap: {tracked}")
    assert tracked == _tracked_objects_held_by(short_lap)
    assert tracked < most_objects


@pytest.mark.parametrize(
    "frame_type, most_us",
    [(DriverTelemetry, 20.0), (PlayerTelemetry, 60.0)],
    ids=["DriverTelemetry", "PlayerTelemetry"],
)
def test_an_append_stays_cheap_enough_for_the_realtime_thread(frame_type, most_us):
    frames = [FRAME_BUILDERS[frame_type](i) for i in range(10_000)]
    best_s = float("inf")
    for _ in range(3):
        lap_frames = LapFrames(frame_type)
        started = time.perf_counter()
        for frame in frames:
            lap_frames.append(frame)
        best_s = min(best_s, time.perf_counter() - started)
    per_append_us = best_s / len(frames) * 1e6
    print(f"LapFrames.append of {frame_type.__name__}: {per_append_us:.2f} us per frame")
    assert per_append_us < most_us
