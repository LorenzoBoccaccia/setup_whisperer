# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

import dataclasses
import math
import pickle
import unittest
from uuid import uuid4

from pydantic import ValidationError

from models.telemetry import LapFrames, PlayerTelemetry, WheelCompoundData, WheelData
from models.telemetry.telemetry_models import PlayerTelemetrySchema, WheelDataSchema


def _player_frame(**overrides) -> PlayerTelemetry:
    kwargs = dict(
        driver_id="p1",
        is_player=True,
        car_name="test_car",
        class_uuid=uuid4(),
        class_label="GT3",
        position_x=1.0,
        position_y=2.0,
        position_z=3.0,
        speed_kph=120.0,
        lap_progress=0.25,
        lap_distance_meters=1000.0,
        lap_number=3,
        is_valid_lap=True,
        is_in_pit=False,
        time_from_lap_start_ms=30000.0,
        session_time_s=600.0,
        velocity_x=33.0,
        velocity_y=0.0,
        velocity_z=1.0,
        wheel_compounds=[WheelCompoundData(index=i, tyre_compound="soft") for i in range(4)],
        ride_height_front_mm=50.0,
        ride_height_rear_mm=55.0,
        heading_x=1.0,
        heading_z=0.0,
    )
    kwargs.update(overrides)
    return PlayerTelemetry(**kwargs)


class TestPlayerTelemetryAidFlags(unittest.TestCase):
    def test_construction_without_kwargs_defaults_to_none(self):
        frame = _player_frame()
        self.assertIsNone(frame.abs_active)
        self.assertIsNone(frame.tc_active)

    def test_setstate_backfills_none_when_keys_absent(self):
        # PEP-307 (dict_state, slot_state) restore of a frame captured before
        # abs_active/tc_active existed: the slot dict lacks the new keys, so
        # __setstate__ must backfill their defaults instead of leaving the
        # slots unset (which would raise AttributeError on access/replace).
        frame = _player_frame()
        slots = {f.name: getattr(frame, f.name) for f in dataclasses.fields(frame)}
        del slots["abs_active"]
        del slots["tc_active"]

        restored = object.__new__(PlayerTelemetry)
        restored.__setstate__((None, slots))

        self.assertEqual(restored.driver_id, frame.driver_id)
        self.assertEqual(restored.heading_x, frame.heading_x)
        self.assertIsNone(restored.abs_active)
        self.assertIsNone(restored.tc_active)
        self.assertIsNone(dataclasses.replace(restored).abs_active)

    def test_pickle_round_trip_preserves_values(self):
        frame = _player_frame(abs_active=True, tc_active=False)
        restored = pickle.loads(pickle.dumps(frame))
        self.assertIs(restored.abs_active, True)
        self.assertIs(restored.tc_active, False)

    def test_schema_accepts_none_values(self):
        validated = PlayerTelemetrySchema.model_validate(dataclasses.asdict(_player_frame()))
        self.assertIsNone(validated.abs_active)
        self.assertIsNone(validated.tc_active)

    def test_schema_accepts_bool_values(self):
        frame = _player_frame(abs_active=True, tc_active=False)
        validated = PlayerTelemetrySchema.model_validate(dataclasses.asdict(frame))
        self.assertIs(validated.abs_active, True)
        self.assertIs(validated.tc_active, False)


class TestWheelDataAppendedFields(unittest.TestCase):
    """Fields appended to WheelData must not strand laps already on disk."""

    @staticmethod
    def _wheel(**overrides) -> WheelData:
        kwargs = dict(
            index=0,
            tyre_overall_temp_celsius=80.0,
            brake_temp_celsius=300.0,
            tyre_pressure_kpa=170.0,
            suspension_travel_mm=10.0,
            slip_ratio=0.01,
            slip_angle_rad=0.02,
            rps=30.0,
        )
        kwargs.update(overrides)
        return WheelData(**kwargs)

    def test_short_tuple_state_defaults_the_trailing_fields(self):
        """The pickle format is a bare tuple of field values in order; older tuples default trailing fields."""
        wheel = self._wheel(
            tyre_temp_inner_celsius=95.0,
            tyre_temp_middle_celsius=90.0,
            tyre_temp_outer_celsius=85.0,
            tyre_temp_core_celsius=99.0,
        )
        names = [f.name for f in dataclasses.fields(wheel)]
        full_state = tuple(getattr(wheel, name) for name in names)
        legacy_state = full_state[: names.index("tyre_temp_inner_celsius")]

        restored = object.__new__(WheelData)
        restored.__setstate__(legacy_state)

        self.assertEqual(restored.tyre_overall_temp_celsius, 80.0)
        self.assertEqual(restored.rps, 30.0)
        self.assertIsNone(restored.tyre_temp_core_celsius)
        self.assertEqual(restored.core_temp_celsius(), 80.0)
        self.assertEqual(restored.surface_temps_celsius(), (80.0, 80.0, 80.0))

    def test_pickle_round_trip_preserves_the_bands(self):
        wheel = self._wheel(
            tyre_temp_inner_celsius=95.0,
            tyre_temp_middle_celsius=90.0,
            tyre_temp_outer_celsius=85.0,
            tyre_temp_core_celsius=99.0,
        )
        restored = pickle.loads(pickle.dumps(wheel))
        self.assertEqual(restored.surface_temps_celsius(), (95.0, 90.0, 85.0))
        self.assertEqual(restored.core_temp_celsius(), 99.0)

    def test_schema_rejects_a_non_finite_band(self):
        wheel = self._wheel(tyre_temp_core_celsius=float("nan"))
        with self.assertRaises(ValidationError):
            WheelDataSchema.model_validate(dataclasses.asdict(wheel))

    def test_schema_accepts_a_lap_without_bands(self):
        validated = WheelDataSchema.model_validate(dataclasses.asdict(self._wheel()))
        self.assertIsNone(validated.tyre_temp_core_celsius)


class TestReportOnlyChannels(unittest.TestCase):
    """Wheel angle and g-forces are checked like every other channel when present."""

    def test_schema_accepts_frames_without_them(self):
        validated = PlayerTelemetrySchema.model_validate(dataclasses.asdict(_player_frame()))
        self.assertIsNone(validated.lateral_g)
        self.assertIsNone(validated.longitudinal_g)

    def test_schema_rejects_a_non_finite_g(self):
        with self.assertRaises(ValidationError):
            PlayerTelemetrySchema.model_validate(dataclasses.asdict(_player_frame(lateral_g=float("nan"))))
        with self.assertRaises(ValidationError):
            PlayerTelemetrySchema.model_validate(dataclasses.asdict(_player_frame(vertical_g=float("inf"))))

    def test_schema_rejects_a_wheel_pointing_sideways(self):
        wheel = TestWheelDataAppendedFields._wheel(steer_angle_rad=math.pi / 2)
        with self.assertRaises(ValidationError):
            WheelDataSchema.model_validate(dataclasses.asdict(wheel))

    def test_schema_rejects_a_non_finite_corner_load(self):
        wheel = TestWheelDataAppendedFields._wheel(load_n=float("nan"))
        with self.assertRaises(ValidationError):
            WheelDataSchema.model_validate(dataclasses.asdict(wheel))


class TestAxleDownforce(unittest.TestCase):
    """The air's load on each axle, where the sim publishes it."""

    def test_schema_accepts_frames_without_it(self):
        validated = PlayerTelemetrySchema.model_validate(dataclasses.asdict(_player_frame()))
        self.assertIsNone(validated.downforce_front_n)
        self.assertIsNone(validated.downforce_rear_n)

    def test_schema_accepts_an_axle_the_air_lifts(self):
        frame = _player_frame(downforce_front_n=1800.0, downforce_rear_n=-250.0)
        validated = PlayerTelemetrySchema.model_validate(dataclasses.asdict(frame))
        self.assertEqual((validated.downforce_front_n, validated.downforce_rear_n), (1800.0, -250.0))

    def test_schema_rejects_a_non_finite_load(self):
        with self.assertRaises(ValidationError):
            PlayerTelemetrySchema.model_validate(dataclasses.asdict(_player_frame(downforce_rear_n=float("inf"))))

    def test_a_lap_restored_from_storage_reads_it_as_none(self):
        live = LapFrames.of(PlayerTelemetry, [_player_frame(downforce_front_n=1800.0, downforce_rear_n=900.0)])
        stored = pickle.loads(pickle.dumps(live))
        self.assertEqual((live[0].downforce_front_n, live[0].downforce_rear_n), (1800.0, 900.0))
        self.assertEqual((stored[0].downforce_front_n, stored[0].downforce_rear_n), (None, None))


if __name__ == "__main__":
    unittest.main()
