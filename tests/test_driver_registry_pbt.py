# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later


import dataclasses
import math
import uuid
from uuid import UUID

from hypothesis import example, given, strategies as st

from game_monitor.tracking.driver_registry import DriverRegistry
from models.telemetry.telemetry_models import DriverTelemetry, WheelCompoundData
from utils.constants import SEGMENT_LENGTH_M

def valid_floats(min_value=None, max_value=None, exclude_min=False, exclude_max=False):
    return st.floats(
        min_value=min_value,
        max_value=max_value,
        exclude_min=exclude_min,
        exclude_max=exclude_max,
        allow_nan=False,
        allow_infinity=False
    )

@st.composite
def driver_telemetry_strategy(draw, driver_id: str, track_length: float, class_uuid: UUID = None):
    if class_uuid is None:
        class_uuid = draw(st.uuids())

    lap_distance = draw(valid_floats(min_value=0.0, max_value=track_length, exclude_max=True))

    return DriverTelemetry(
        driver_id=driver_id,
        driver_name=draw(st.one_of(st.none(), st.text())),
        is_player=False,
        car_name="TestCar",
        class_uuid=class_uuid,
        class_label="TestClass",
        position_x=draw(valid_floats()),
        position_y=draw(valid_floats()),
        position_z=draw(valid_floats()),
        speed_kph=draw(valid_floats(min_value=0.0)),
        lap_progress=lap_distance / track_length if track_length > 0 else 0,
        lap_distance_meters=lap_distance,
        lap_number=draw(st.integers(min_value=0)),
        is_valid_lap=draw(st.booleans()),
        is_in_pit=draw(st.booleans()),
        time_from_lap_start_ms=draw(valid_floats(min_value=0.0)),
        session_time_s=draw(valid_floats(min_value=0.0)),
        velocity_x=draw(valid_floats()),
        velocity_y=draw(valid_floats()),
        velocity_z=draw(valid_floats()),
        race_position=draw(st.one_of(st.none(), st.integers(min_value=1, max_value=100))),
        wheel_compounds=[
            WheelCompoundData(index=0, tyre_compound="Soft"),
            WheelCompoundData(index=1, tyre_compound="Soft"),
            WheelCompoundData(index=2, tyre_compound="Soft"),
            WheelCompoundData(index=3, tyre_compound="Soft"),
        ]
    )

@given(
    data=st.data(),
    track_length=valid_floats(min_value=100.0, max_value=10000.0),
    driver_id=st.text(min_size=1, max_size=10),
)
def test_update_segment_consistency(data, track_length, driver_id):
    registry = DriverRegistry(track_length_m=track_length)

    telemetry = data.draw(driver_telemetry_strategy(driver_id=driver_id, track_length=track_length))

    registry.update(telemetry)

    actual_segment = registry.get_driver_segment(driver_id)

    expected_segment = int(telemetry.lap_distance_meters // SEGMENT_LENGTH_M)
    if expected_segment >= registry._segment_count:
        expected_segment = registry._segment_count - 1

    assert actual_segment == expected_segment
    assert registry[driver_id].driver_id == driver_id


@given(
    track_length=valid_floats(min_value=100.0, max_value=10000.0),
    driver_id=st.text(min_size=1, max_size=10),
    lap_dist_fraction=valid_floats(min_value=0.0, max_value=1.0, exclude_max=True)
)
def test_driver_segment_assignment(track_length, driver_id, lap_dist_fraction):
    registry = DriverRegistry(track_length_m=track_length)
    lap_distance = lap_dist_fraction * track_length

    telemetry = DriverTelemetry(
        driver_id=driver_id,
        is_player=False,
        car_name="TestCar",
        class_uuid=uuid.uuid4(),
        class_label="C",
        position_x=0, position_y=0, position_z=0,
        speed_kph=0,
        lap_progress=lap_dist_fraction,
        lap_distance_meters=lap_distance,
        lap_number=1,
        is_valid_lap=True,
        is_in_pit=False,
        time_from_lap_start_ms=0,
        session_time_s=0,
        velocity_x=0, velocity_y=0, velocity_z=0,
        wheel_compounds=[WheelCompoundData(index=i, tyre_compound="S") for i in range(4)]
    )

    registry.update(telemetry)

    # DriverRegistry clamps to segment_count - 1.
    expected_segment = int(lap_distance // SEGMENT_LENGTH_M)
    segment_count = registry._segment_count
    if expected_segment >= segment_count:
        expected_segment = segment_count - 1

    actual_segment = registry.get_driver_segment(driver_id)
    assert actual_segment == expected_segment, f"Expected segment {expected_segment}, got {actual_segment}"

    drivers_in_segment = registry.get_by_segment(actual_segment)
    assert any(d.driver_id == driver_id for d in drivers_in_segment)


@given(
    track_length=valid_floats(min_value=100.0, max_value=10000.0),
    driver_data=st.lists(
        st.tuples(
            st.text(min_size=1, max_size=5), # driver_id
            valid_floats(min_value=0.0, max_value=1.0, exclude_max=True) # lap_dist_fraction
        ),
        min_size=1, max_size=20, unique_by=lambda x: x[0]
    )
)
def test_get_by_segment_multiple_drivers(track_length, driver_data):
    registry = DriverRegistry(track_length_m=track_length)

    expected_segments = {}

    for driver_id, fraction in driver_data:
        lap_distance = fraction * track_length
        telemetry = DriverTelemetry(
            driver_id=driver_id,
            is_player=False,
            car_name="TestCar",
            class_uuid=uuid.uuid4(),
            class_label="C",
            position_x=0, position_y=0, position_z=0,
            speed_kph=0,
            lap_progress=fraction,
            lap_distance_meters=lap_distance,
            lap_number=1,
            is_valid_lap=True,
            is_in_pit=False,
            time_from_lap_start_ms=0,
            session_time_s=0,
            velocity_x=0, velocity_y=0, velocity_z=0,
            wheel_compounds=[WheelCompoundData(index=i, tyre_compound="S") for i in range(4)]
        )
        registry.update(telemetry)

        expected_segment = int(lap_distance // SEGMENT_LENGTH_M)
        if expected_segment >= registry._segment_count:
            expected_segment = registry._segment_count - 1
        expected_segments[driver_id] = expected_segment

    segment_drivers = {}
    for seg_idx in range(registry._segment_count):
        drivers = registry.get_by_segment(seg_idx)
        segment_drivers[seg_idx] = {d.driver_id for d in drivers}

    for driver_id, expected_seg in expected_segments.items():
        assert driver_id in segment_drivers[expected_seg], \
            f"Driver {driver_id} missing from segment {expected_seg}"

@given(
    track_length=valid_floats(min_value=1000.0, max_value=10000.0),
    center_fraction=valid_floats(min_value=0.0, max_value=1.0, exclude_max=True),
    radius_m=valid_floats(min_value=10.0, max_value=500.0)
)
# A radius a hair under half the track: both window ends round onto 750.0.
@example(track_length=1000.0, center_fraction=0.25, radius_m=499.99999999999994)
def test_get_within_distance(track_length, center_fraction, radius_m):
    registry = DriverRegistry(track_length_m=track_length)

    player_id = "PLAYER"
    player_dist = center_fraction * track_length
    player = DriverTelemetry(
        driver_id=player_id,
        is_player=True,
        car_name="PlayerCar",
        class_uuid=uuid.uuid4(),
        class_label="P",
        position_x=0, position_y=0, position_z=0,
        speed_kph=0,
        lap_progress=center_fraction,
        lap_distance_meters=player_dist,
        lap_number=1,
        is_valid_lap=True,
        is_in_pit=False,
        time_from_lap_start_ms=0,
        session_time_s=0,
        velocity_x=0, velocity_y=0, velocity_z=0,
        wheel_compounds=[WheelCompoundData(index=i, tyre_compound="S") for i in range(4)]
    )
    registry.update(player)

    def create_driver(uid, dist):
        return dataclasses.replace(player, driver_id=uid, is_player=False, lap_distance_meters=dist)

    # Inside radius (forward)
    d1_dist = (player_dist + radius_m * 0.5) % track_length
    d1 = create_driver("D1", d1_dist)
    registry.update(d1)

    # Inside radius (backward / wrap)
    d2_dist = (player_dist - radius_m * 0.5) % track_length
    if d2_dist < 0: d2_dist += track_length
    d2 = create_driver("D2", d2_dist)
    registry.update(d2)

    # Outside radius
    d3_dist = (player_dist + radius_m * 1.5) % track_length
    d3 = create_driver("D3", d3_dist)
    registry.update(d3)

    # Far away
    d4_dist = (player_dist + track_length * 0.5) % track_length
    d4 = create_driver("D4", d4_dist)
    registry.update(d4)

    nearby = registry.get_within_distance(player, radius_m)
    nearby_ids = {d.driver_id for d in nearby}

    def is_close(d_dist):
        delta = abs(d_dist - player_dist)
        wrapped = min(delta, track_length - delta)
        # Use epsilon for float comparison safety if needed, but registry uses direct comparison
        return wrapped <= distance_limit

    distance_limit = radius_m

    if is_close(d1_dist):
        assert "D1" in nearby_ids
    else:
        assert "D1" not in nearby_ids

    if is_close(d2_dist):
        assert "D2" in nearby_ids
    else:
        assert "D2" not in nearby_ids

    if is_close(d3_dist):
        assert "D3" in nearby_ids
    else:
        assert "D3" not in nearby_ids

    if is_close(d4_dist):
        assert "D4" in nearby_ids
    else:
        assert "D4" not in nearby_ids
