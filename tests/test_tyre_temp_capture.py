# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tyre temperature capture across the four connectors and its fallbacks.

Every wheel ends up with all four readings; a missing family is substituted and declared as a quirk."""

import unittest
from unittest.mock import MagicMock

from game_monitor.connectors.assetto_corsa.memory_layout import ACPhysics
from game_monitor.connectors.assetto_corsa.tyre_temps import read_tyre_temps
from game_monitor.connectors.assetto_corsa_competizione.memory_layout import ACCPhysics
from game_monitor.connectors.beamng import car_packet
from game_monitor.connectors.beamng.beamng_connector import BeamNGConnector
from game_monitor.connectors.lmu.lmu_connector import LMUConnector
from game_monitor.connectors.lmu.rfactor2_shared_memory import rF2VehicleTelemetry
from models.core.game_quirks import (
    TYRE_SURFACE_TEMPS_UNAVAILABLE,
    TYRE_TEMPS_NOT_MEASURED,
    CapabilityLatch,
    GameContext,
    GameQuirk,
    format_quirk_lines,
    values_look_populated,
)
from models.telemetry import WheelData, resolve_tyre_temps
from voice.voice_client import VoiceClient

KELVIN = 273.15


class ResolveTyreTempsTest(unittest.TestCase):
    def test_core_only_sim_fills_every_band_from_the_core(self):
        temps = resolve_tyre_temps(core=88.0)
        self.assertEqual((temps.inner, temps.middle, temps.outer), (88.0, 88.0, 88.0))
        self.assertEqual(temps.core, 88.0)
        self.assertTrue(temps.derived_surface)
        self.assertFalse(temps.derived_core)

    def test_band_only_sim_uses_the_middle_band_as_the_core(self):
        temps = resolve_tyre_temps(inner=95.0, middle=90.0, outer=85.0)
        self.assertEqual(temps.core, 90.0)
        self.assertTrue(temps.derived_core)
        self.assertFalse(temps.derived_surface)
        # The reported bands must survive the substitution untouched.
        self.assertEqual((temps.inner, temps.outer), (95.0, 85.0))

    def test_edges_without_a_middle_average_into_the_core(self):
        temps = resolve_tyre_temps(inner=100.0, outer=80.0)
        self.assertEqual(temps.core, 90.0)
        self.assertEqual(temps.middle, 90.0)
        self.assertTrue(temps.derived_core)

    def test_a_missing_band_is_filled_from_the_other_bands_not_the_core(self):
        # Filling from the core would import a different measurement into a
        # tread profile and quietly flatten or exaggerate the spread.
        temps = resolve_tyre_temps(inner=100.0, outer=80.0, core=60.0)
        self.assertEqual(temps.middle, 90.0)
        self.assertEqual(temps.core, 60.0)
        self.assertFalse(temps.derived_core)
        self.assertFalse(temps.derived_surface)

    def test_a_sim_reporting_both_derives_nothing(self):
        temps = resolve_tyre_temps(inner=95.0, middle=90.0, outer=85.0, core=99.0)
        self.assertFalse(temps.derived_core)
        self.assertFalse(temps.derived_surface)
        self.assertEqual(temps.core, 99.0)

    def test_non_finite_readings_count_as_not_reported(self):
        temps = resolve_tyre_temps(
            inner=float("nan"), middle=float("nan"), outer=float("inf"), core=77.0
        )
        self.assertTrue(temps.derived_surface)
        self.assertEqual((temps.inner, temps.middle, temps.outer), (77.0, 77.0, 77.0))

    def test_nothing_reported_is_an_error_not_a_zero(self):
        with self.assertRaises(ValueError):
            resolve_tyre_temps()


class WheelDataAccessorTest(unittest.TestCase):
    @staticmethod
    def _wheel(**overrides) -> WheelData:
        kwargs = dict(
            index=0,
            tyre_overall_temp_celsius=80.0,
            brake_temp_celsius=300.0,
            tyre_pressure_kpa=170.0,
            suspension_travel_mm=10.0,
            slip_ratio=0.0,
            slip_angle_rad=0.0,
            rps=30.0,
        )
        kwargs.update(overrides)
        return WheelData(**kwargs)

    def test_bands_are_read_back_as_captured(self):
        wheel = self._wheel(
            tyre_temp_inner_celsius=95.0,
            tyre_temp_middle_celsius=90.0,
            tyre_temp_outer_celsius=85.0,
            tyre_temp_core_celsius=99.0,
        )
        self.assertEqual(wheel.surface_temps_celsius(), (95.0, 90.0, 85.0))
        self.assertEqual(wheel.core_temp_celsius(), 99.0)

    def test_a_lap_captured_before_the_bands_existed_falls_back(self):
        # Laps stored before this capture restore with the new fields at None;
        # the accessors must serve the sim's headline number rather than raise
        # or hand back None into arithmetic.
        wheel = self._wheel()
        self.assertEqual(wheel.surface_temps_celsius(), (80.0, 80.0, 80.0))
        self.assertEqual(wheel.core_temp_celsius(), 80.0)


class CapabilityLatchTest(unittest.TestCase):
    def test_unobserved_is_neither_present_nor_absent(self):
        latch = CapabilityLatch()
        self.assertIsNone(latch.resolved)
        self.assertFalse(latch.known_absent)

    def test_absent_until_the_first_working_frame(self):
        latch = CapabilityLatch()
        latch.observe(False)
        self.assertTrue(latch.known_absent)
        latch.observe(True)
        self.assertFalse(latch.known_absent)

    def test_a_capability_once_seen_is_never_retracted(self):
        # A car at exactly ambient, or one garbled frame, must not withdraw a
        # capability the sim has already demonstrated.
        latch = CapabilityLatch()
        latch.observe(True)
        for _ in range(10):
            latch.observe(False)
        self.assertIs(latch.resolved, True)


class ValuesLookPopulatedTest(unittest.TestCase):
    def test_an_all_zero_batch_is_an_unwritten_field(self):
        self.assertFalse(values_look_populated([0.0] * 12))

    def test_one_real_reading_is_enough(self):
        self.assertTrue(values_look_populated([0.0] * 11 + [78.4]))

    def test_non_finite_junk_does_not_count_as_data(self):
        self.assertFalse(values_look_populated([float("nan"), float("inf"), 0.0]))


class AcFamilyTyreTempTest(unittest.TestCase):
    """AC and ACC share one physics page, so they share one reader."""

    def _populated(self, physics):
        for i in range(4):
            physics.tyreCoreTemperature[i] = 90.0 + i
            physics.tyreTempI[i] = 95.0 + i
            physics.tyreTempM[i] = 90.0 + i
            physics.tyreTempO[i] = 85.0 + i
        return physics

    def _core_only(self, physics):
        # A build that never writes the band channels leaves them as the zeroed
        # region the mapping was created with.
        for i in range(4):
            physics.tyreCoreTemperature[i] = 90.0 + i
        return physics

    def test_populated_bands_are_passed_through_and_latch_the_capability(self):
        latch = CapabilityLatch()
        temps = read_tyre_temps(self._populated(ACPhysics()), latch)
        self.assertEqual((temps[0].inner, temps[0].middle, temps[0].outer), (95.0, 90.0, 85.0))
        self.assertEqual(temps[0].core, 90.0)
        self.assertFalse(any(t.derived_surface for t in temps))
        self.assertIs(latch.resolved, True)

    def test_zeroed_bands_fall_back_to_the_core_and_mark_the_capability_absent(self):
        latch = CapabilityLatch()
        temps = read_tyre_temps(self._core_only(ACCPhysics()), latch)
        self.assertEqual((temps[0].inner, temps[0].middle, temps[0].outer), (90.0, 90.0, 90.0))
        self.assertTrue(all(t.derived_surface for t in temps))
        self.assertTrue(latch.known_absent)

    def test_one_wheel_reading_zero_does_not_condemn_the_car(self):
        # A single wheel off the ground reads zero; the decision is taken across
        # all twelve samples so it takes the whole set to mean "unwritten".
        latch = CapabilityLatch()
        physics = self._populated(ACPhysics())
        physics.tyreTempI[2] = 0.0
        physics.tyreTempM[2] = 0.0
        physics.tyreTempO[2] = 0.0
        temps = read_tyre_temps(physics, latch)
        self.assertIs(latch.resolved, True)
        self.assertFalse(temps[0].derived_surface)


class BeamNGTyreTempTest(unittest.TestCase):
    @staticmethod
    def _car(**overrides):
        car = car_packet.decode_car(bytes(car_packet.CAR_PACKET_BYTES))
        car["magic"] = "SWT1"
        car.update(overrides)
        return car

    def test_the_mods_four_bands_reach_the_wheel_data(self):
        car = self._car(
            flags=car_packet.SW_TYRE_MEASURED,
            tyreTemp=[88.0] * 4,
            tyreTempInner=[95.0] * 4,
            tyreTempMiddle=[90.0] * 4,
            tyreTempOuter=[85.0] * 4,
            tyreTempCore=[99.0] * 4,
        )
        wheels = BeamNGConnector._build_wheels(car)
        self.assertEqual(wheels[0].surface_temps_celsius(), (95.0, 90.0, 85.0))
        self.assertEqual(wheels[0].core_temp_celsius(), 99.0)
        # BeamNG's headline number is a skin average, not the core, so the two
        # are deliberately different readings.
        self.assertEqual(wheels[0].tyre_overall_temp_celsius, 88.0)

    def test_without_the_thermals_mod_the_connector_reports_the_quirk(self):
        connector = BeamNGConnector(voice_client=MagicMock(spec=VoiceClient))
        connector._build_wheels(self._car(flags=0), tyre_thermals=connector._tyre_thermals)
        self.assertIn(TYRE_TEMPS_NOT_MEASURED, connector.game_quirks())

    def test_with_the_thermals_mod_the_quirk_is_absent(self):
        connector = BeamNGConnector(voice_client=MagicMock(spec=VoiceClient))
        connector._build_wheels(
            self._car(flags=car_packet.SW_TYRE_MEASURED),
            tyre_thermals=connector._tyre_thermals,
        )
        self.assertNotIn(TYRE_TEMPS_NOT_MEASURED, connector.game_quirks())

    def test_nothing_is_claimed_before_a_packet_arrives(self):
        connector = BeamNGConnector(voice_client=MagicMock(spec=VoiceClient))
        self.assertNotIn(TYRE_TEMPS_NOT_MEASURED, connector.game_quirks())


class LmuTreadBandOrderTest(unittest.TestCase):
    """rF2 reports the tread left-to-right in car coordinates, not in/out."""

    @staticmethod
    def _wheel_with_tread(left_c, centre_c, right_c):
        veh = rF2VehicleTelemetry()
        wheel = veh.mWheels[0]
        wheel.mTemperature[0] = left_c + KELVIN
        wheel.mTemperature[1] = centre_c + KELVIN
        wheel.mTemperature[2] = right_c + KELVIN
        return wheel

    def test_left_hand_wheels_are_flipped_so_inner_is_inboard(self):
        wheel = self._wheel_with_tread(80.0, 90.0, 100.0)
        for left_index in (0, 2):
            inner, middle, outer = LMUConnector._tread_bands_celsius(wheel, left_index)
            self.assertAlmostEqual(inner, 100.0, places=3)
            self.assertAlmostEqual(middle, 90.0, places=3)
            self.assertAlmostEqual(outer, 80.0, places=3)

    def test_right_hand_wheels_already_run_inboard_first(self):
        wheel = self._wheel_with_tread(80.0, 90.0, 100.0)
        for right_index in (1, 3):
            inner, middle, outer = LMUConnector._tread_bands_celsius(wheel, right_index)
            self.assertAlmostEqual(inner, 80.0, places=3)
            self.assertAlmostEqual(outer, 100.0, places=3)

    def test_a_symmetric_car_reads_symmetric_across_the_axle(self):
        # The point of the flip: an evenly loaded axle must not look like it is
        # running opposite camber left and right.
        left_wheel = self._wheel_with_tread(80.0, 90.0, 100.0)
        right_wheel = self._wheel_with_tread(100.0, 90.0, 80.0)
        self.assertEqual(
            LMUConnector._tread_bands_celsius(left_wheel, 0),
            LMUConnector._tread_bands_celsius(right_wheel, 1),
        )

    def test_wheel_data_carries_all_four_readings(self):
        connector = LMUConnector.__new__(LMUConnector)
        connector._preflight_check = MagicMock()
        connector._compute_slip = MagicMock(return_value=(0.0, 0.0))
        veh = rF2VehicleTelemetry()
        for idx in range(4):
            wheel = veh.mWheels[idx]
            wheel.mTemperature[0] = 80.0 + KELVIN
            wheel.mTemperature[1] = 90.0 + KELVIN
            wheel.mTemperature[2] = 100.0 + KELVIN
            wheel.mTireCarcassTemperature = 95.0 + KELVIN
            wheel.mBrakeTemp = 300.0 + KELVIN
            wheel.mPressure = 170.0
            wheel.mRotation = 30.0

        wheels = connector._build_player_wheel_data(veh)
        self.assertAlmostEqual(wheels[0].core_temp_celsius(), 95.0, places=3)
        self.assertAlmostEqual(wheels[0].surface_temps_celsius()[0], 100.0, places=3)
        self.assertAlmostEqual(wheels[1].surface_temps_celsius()[0], 80.0, places=3)


class QuirkReportingTest(unittest.TestCase):
    def test_the_origin_is_stated_even_when_there_are_no_quirks(self):
        # "No caveats" and "nobody asked" lead to different readings of the same
        # numbers, so silence is not an acceptable rendering of either.
        lines = format_quirk_lines(GameContext(game_name="Some Sim", connector="SomeConnector"))
        self.assertIn("Telemetry Source: Some Sim via SomeConnector", lines)
        self.assertTrue(any("none reported" in line for line in lines))

    def test_every_quirk_is_listed_with_its_code(self):
        context = GameContext(
            game_name="Some Sim",
            connector="SomeConnector",
            quirks=(TYRE_SURFACE_TEMPS_UNAVAILABLE, GameQuirk("x", "Does something odd.")),
        )
        text = "\n".join(format_quirk_lines(context))
        self.assertIn(TYRE_SURFACE_TEMPS_UNAVAILABLE.code, text)
        self.assertIn(TYRE_SURFACE_TEMPS_UNAVAILABLE.description, text)
        self.assertIn("x: Does something odd.", text)

    def test_no_context_produces_no_block(self):
        self.assertEqual(format_quirk_lines(None), [])


class ConnectorGameContextTest(unittest.TestCase):
    def test_every_connector_names_its_game_and_its_origin(self):
        from game_monitor.connectors.assetto_corsa.ac_connector import AssettoCorsaConnector
        from game_monitor.connectors.assetto_corsa_competizione.acc_connector import (
            AssettoCorsaCompetizioneConnector,
        )

        expected = {
            AssettoCorsaConnector: "Assetto Corsa",
            AssettoCorsaCompetizioneConnector: "Assetto Corsa Competizione",
            LMUConnector: "Le Mans Ultimate",
            BeamNGConnector: "BeamNG.drive",
        }
        for connector_cls, game_name in expected.items():
            with self.subTest(connector=connector_cls.__name__):
                self.assertEqual(connector_cls.GAME_NAME, game_name)

    def test_the_context_carries_the_name_the_origin_and_the_quirks(self):
        connector = BeamNGConnector(voice_client=MagicMock(spec=VoiceClient))
        context = connector.game_context()
        self.assertEqual(context.game_name, "BeamNG.drive")
        self.assertEqual(context.connector, "BeamNGConnector")
        self.assertIn("no-floor-aerodynamics", context.codes())

    def test_acc_keeps_its_historic_name_attribute_in_step(self):
        from game_monitor.connectors.assetto_corsa_competizione.acc_connector import (
            AssettoCorsaCompetizioneConnector as ACC,
        )

        # Two spellings of one fact; the session emitter reads one and the
        # report reads the other, so they must not be allowed to drift.
        self.assertEqual(ACC.SIMULATOR_NAME, ACC.GAME_NAME)

    def test_quirk_codes_are_unique_within_a_connector(self):
        for connector_cls in (LMUConnector, BeamNGConnector):
            with self.subTest(connector=connector_cls.__name__):
                codes = [q.code for q in connector_cls.STATIC_QUIRKS]
                self.assertEqual(len(codes), len(set(codes)))


if __name__ == "__main__":
    unittest.main()
