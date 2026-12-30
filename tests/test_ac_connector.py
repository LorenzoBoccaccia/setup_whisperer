# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for AssettoCorsaConnector session reset, replay handling, SecondMonitor
focus semantics, and the pre-flight validation gate."""

import math
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from game_monitor.connectors.assetto_corsa import car_class_mapping
from game_monitor.connectors.assetto_corsa.ac_connector import AssettoCorsaConnector
from game_monitor.connectors.assetto_corsa.memory_layout import (
    ACGraphics,
    ACPhysics,
    ACStatic,
    AcStatus,
    AcsVec3,
    SetupWhispererConditions,
    SmShared,
    SmVec3,
)
from kunos_physics import rolling_straight
from models.core import GameState
from voice.voice_client import VoiceClient


NAN = float("nan")


def _make_connector() -> AssettoCorsaConnector:
    return AssettoCorsaConnector(MagicMock(spec=VoiceClient))


def _make_player_telemetry_args(physics: ACPhysics) -> dict:
    """Minimal valid argument set for _build_player_telemetry."""
    graphics = ACGraphics()
    graphics.tyreCompound = "Soft"
    static = ACStatic()
    static.playerName = "Player One"
    raw = {
        "speed_kph": 0.0,
        "race_position": 1,
        "car_coordinates": [0.0, 0.0, 0.0],
        "car_model": "ks_ferrari_488_gt3",
    }
    return dict(
        raw=raw,
        physics=physics,
        static=static,
        graphics=graphics,
        lap_progress=0.0,
        lap_distance=0.0,
        lap_number=1,
        adjusted_time_ms=0,
        session_time_s=0.0,
        session_time_remaining_s=None,
        in_pit_now=False,
        out_track_limit=False,
    )


def _make_sm_shared(vehicles, focus=0) -> SmShared:
    """Build an SmShared struct from a list of per-vehicle field dicts."""
    shared = SmShared()
    shared.numVehicles = len(vehicles)
    shared.focusVehicle = focus
    for idx, fields in enumerate(vehicles):
        for name, value in fields.items():
            setattr(shared.vehicleInfo[idx], name, value)
    return shared


class TestNormalizeAcString(unittest.TestCase):
    def test_str_input(self):
        self.assertEqual(AssettoCorsaConnector._normalize_ac_string("Monza\x00\x00"), "Monza")
        self.assertEqual(AssettoCorsaConnector._normalize_ac_string(" Monza "), "Monza")

    def test_bytes_input(self):
        self.assertEqual(AssettoCorsaConnector._normalize_ac_string(b"ks_ferrari\x00"), "ks_ferrari")


class TestParseStatus(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(AssettoCorsaConnector._parse_status(2), AcStatus.AC_LIVE)

    def test_invalid(self):
        self.assertIsNone(AssettoCorsaConnector._parse_status(99))


class TestReplayHandling(unittest.TestCase):
    def setUp(self):
        self.connector = _make_connector()

    def test_readiness_refused_during_replay(self):
        graphics = SimpleNamespace(tyreCompound="Soft", status=int(AcStatus.AC_REPLAY))
        static = SimpleNamespace(track="Monza", carModel="ks_ferrari_488_gt3", trackSPlineLength=5000.0)
        is_ready, reason = self.connector._check_readiness(graphics, static, None, None)
        self.assertFalse(is_ready)
        self.assertEqual(reason, "replay active")

    def test_loaded_with_replay_holds_idle_not_disconnected(self):
        result = self.connector._sync_state_with_status(GameState.LOADED, AcStatus.AC_REPLAY)
        self.assertIsNone(result)
        self.assertEqual(self.connector.get_game_state(), GameState.IDLE)

    def test_loaded_with_off_still_disconnects(self):
        result = self.connector._sync_state_with_status(GameState.LOADED, AcStatus.AC_OFF)
        self.assertIsNone(result)
        self.assertEqual(self.connector.get_game_state(), GameState.DISCONNECTED)


class TestReadinessFollowsSessionStatus(unittest.TestCase):
    """AC reports OFF while it loads a session and after it exits, with the
    static page still filled and leftovers in the graphics page."""

    def _states_visited(self, status: AcStatus, ticks: int) -> list[GameState]:
        connector = _make_connector()
        graphics = ACGraphics()
        graphics.status = int(status)
        graphics.tyreCompound = "恮"
        static = ACStatic()
        static.track = "road_atlanta2018"
        static.carModel = "ks_ferrari_488_gt3"
        static.playerName = "Player One"
        static.trackSPlineLength = 4040.0
        connector._graphics_map = connector._static_map = connector._physics_map = object()

        visited = []
        with patch.object(connector, "_read_shared_memory", return_value=(graphics, static, ACPhysics())), \
             patch.object(connector, "_read_second_monitor_shared", return_value=None):
            for _ in range(ticks):
                connector.update_state()
                visited.append(connector.get_game_state())
        return visited

    def test_off_frame_never_reaches_loaded(self):
        self.assertEqual(set(self._states_visited(AcStatus.AC_OFF, ticks=6)), {GameState.IDLE})

    def test_live_frame_reaches_loaded(self):
        self.assertEqual(self._states_visited(AcStatus.AC_LIVE, ticks=2), [GameState.IDLE, GameState.LOADED])

    def test_ac_cars_are_always_solid(self):
        connector = _make_connector()
        connector.emit_session = MagicMock()
        connector.emit_weather = MagicMock()
        graphics = ACGraphics()
        graphics.status = int(AcStatus.AC_LIVE)
        graphics.tyreCompound = "恮"
        static = ACStatic()
        static.track = "road_atlanta2018"
        static.carModel = "ks_ferrari_488_gt3"
        static.playerName = "Player One"
        static.trackSPlineLength = 4040.0
        physics = ACPhysics()
        physics.tyreContactHeading[0].x = 1.0
        connector._graphics_map = connector._static_map = connector._physics_map = object()

        with patch.object(connector, "_read_shared_memory", return_value=(graphics, static, physics)), \
             patch.object(connector, "_read_second_monitor_shared", return_value=None), \
             patch.object(connector, "_maybe_create_telemetry_receiver"), \
             patch.object(connector, "_build_player_telemetry"), \
             patch.object(connector, "ingest_telemetry_frame"):
            for _ in range(4):
                connector.update_state()

        self.assertTrue(connector.emit_session.call_args.args[0].cars_collide)


class TestSessionResetCompleteness(unittest.TestCase):
    def setUp(self):
        self.connector = _make_connector()

    def _dirty_session_state(self):
        c = self.connector
        c._session_elapsed_time = 123.0
        c._initial_session_total_time = 600.0
        c._last_lap_number = 7
        c._current_tyre_age_laps = 3.5
        c._last_tyre_wear = [1.0, 2.0, 3.0, 4.0]
        c._last_distance_traveled = 9999.0
        c._last_tyres_out = 2
        c._leader_lap = 9
        c._second_monitor_last_lap["3"] = 5
        c._second_monitor_prev["3"] = (0.0, 0.0, 0.0, 1.0, 2.0, 3.0)
        c._roster_cache = []
        c._roster_basis = (0, "x", ())
        c._last_player_lap_number = 7
        c._last_player_raw_time_ms = 1000
        c._under_way_latched = True
        c._session_time_left_at_entry = 42.0
        c._second_monitor_start_logged = True

    def _assert_session_state_reset(self):
        c = self.connector
        self.assertEqual(c._session_elapsed_time, 0.0)
        self.assertIsNone(c._initial_session_total_time)
        self.assertEqual(c._last_lap_number, 0)
        self.assertEqual(c._current_tyre_age_laps, 0.0)
        self.assertEqual(c._last_tyre_wear, [0.0] * 4)
        self.assertEqual(c._last_distance_traveled, 0.0)
        self.assertEqual(c._last_tyres_out, 0)
        self.assertIsNone(c._leader_lap)
        self.assertEqual(c._second_monitor_last_lap, {})
        self.assertEqual(c._second_monitor_prev, {})
        self.assertIsNone(c._roster_cache)
        self.assertIsNone(c._roster_basis)
        self.assertIsNone(c._last_player_lap_number)
        self.assertIsNone(c._last_player_raw_time_ms)
        # The under-way inference is a MONOTONE LATCH within one session; it
        # must clear with the session or a restarted grid reads as running.
        self.assertFalse(c._under_way_latched)
        self.assertIsNone(c._session_time_left_at_entry)
        self.assertFalse(c._second_monitor_start_logged)

    def test_reset_session_tracking_clears_all_session_scoped_fields(self):
        self._dirty_session_state()
        self.connector._reset_session_tracking(now=None)
        self._assert_session_state_reset()

    def test_base_reset_session_state_clears_connector_fields(self):
        self._dirty_session_state()
        self.connector.reset_session_state()
        self._assert_session_state_reset()


class TestSecondMonitorFocusSemantics(unittest.TestCase):
    def test_focus_row_skipped_by_index_even_when_car_id_differs(self):
        """focusVehicle is an index; the focused row is the player even if its
        carId does not equal the focus value."""
        connector = _make_connector()
        shared = _make_sm_shared(
            [{"carId": 7, "isConnected": 1, "driverName": b"Me", "carModel": b"ks_ferrari_488_gt3"}],
            focus=0,
        )
        physics = SimpleNamespace(numberOfTyresOut=0)
        batch, stats = connector._collect_second_monitor_telemetry(
            shared=shared,
            track_length=5000.0,
            session_time_s=1.0,
            session_time_remaining_s=None,
            physics=physics,
            wheel_compounds=[],
            num=1,
        )
        self.assertEqual(batch, [])
        self.assertEqual(stats[0], 1)  # connected count includes the player row


class TestSecondMonitorUnplacedCar(unittest.TestCase):
    """AC publishes NaN world coordinates for a car whose physics is not
    running; that car has no place on track, so it must never become a frame."""

    def _collect_with_opponent_at(self, connector, world_position):
        shared = _make_sm_shared(
            [
                {"carId": 0, "isConnected": 1, "driverName": b"Me", "carModel": b"ks_ferrari_488_gt3"},
                {
                    "carId": 8,
                    "isConnected": 1,
                    "driverName": b"AI",
                    "carModel": b"ks_ferrari_488_gt3",
                    "currentLapTimeMS": 2000,
                    "worldPosition": world_position,
                },
            ],
            focus=0,
        )
        batch, _ = connector._collect_second_monitor_telemetry(
            shared=shared,
            track_length=5000.0,
            session_time_s=2.0,
            session_time_remaining_s=None,
            physics=SimpleNamespace(numberOfTyresOut=0),
            wheel_compounds=[],
            num=2,
        )
        return batch

    def test_car_without_world_position_yields_no_frame(self):
        connector = _make_connector()
        connector._second_monitor_prev["8"] = (10.0, 0.0, 10.0, 1000.0, 1.0, 100.0)

        batch = self._collect_with_opponent_at(connector, SmVec3(NAN, NAN, NAN))

        self.assertEqual(batch, [])

    def test_motion_history_restarts_once_the_car_is_placed(self):
        connector = _make_connector()
        connector._second_monitor_prev["8"] = (10.0, 0.0, 10.0, 1000.0, 1.0, 100.0)

        self._collect_with_opponent_at(connector, SmVec3(NAN, NAN, NAN))
        self.assertNotIn("8", connector._second_monitor_prev)

        batch = self._collect_with_opponent_at(connector, SmVec3(50.0, 0.0, 50.0))
        self.assertEqual(batch, [])
        self.assertEqual(connector._second_monitor_prev["8"][:3], (50.0, 0.0, 50.0))


class TestNoWetnessQuirk(unittest.TestCase):
    """AC laps carry the no-wetness caveat exactly while the CSP app has not
    been seen live."""

    def _quirk_codes(self, connector):
        return {quirk.code for quirk in connector.game_quirks()}

    def test_flagged_while_the_app_has_never_been_live(self):
        connector = _make_connector()
        with patch.object(connector._csp_conditions._page, "read", return_value=None):
            connector._csp_conditions.track_wetness()
        self.assertIn("no-wetness-signal", self._quirk_codes(connector))

    def test_not_flagged_once_the_app_has_been_live(self):
        connector = _make_connector()
        pages = [SetupWhispererConditions(sequence=1), SetupWhispererConditions(sequence=2, rainWetness=0.4)]
        with patch.object(connector._csp_conditions._page, "read", side_effect=pages):
            connector._csp_conditions.track_wetness()
            connector._csp_conditions.track_wetness()
        self.assertNotIn("no-wetness-signal", self._quirk_codes(connector))


class TestDriverRosterCaching(unittest.TestCase):
    def setUp(self):
        self.connector = _make_connector()
        self.static = SimpleNamespace(playerName="Player One")
        self.vehicles = [
            {
                "carId": 0,
                "isConnected": 1,
                "driverName": b"Me",
                "carModel": b"ks_ferrari_488_gt3",
                "carRealTimeLeaderboardPosition": 1,
            },
            {
                "carId": 1,
                "isConnected": 1,
                "driverName": b"Bob",
                "carModel": b"ks_nissan_gtr_gt3",
                "carRealTimeLeaderboardPosition": 2,
            },
        ]

    def test_roster_reused_when_basis_unchanged(self):
        first = self.connector._build_driver_roster(self.static, _make_sm_shared(self.vehicles))
        second = self.connector._build_driver_roster(self.static, _make_sm_shared(self.vehicles))
        self.assertIsNotNone(first)
        self.assertIs(first, second)
        self.assertEqual(len(first), 2)
        self.assertTrue(first[0].is_player)
        self.assertEqual(first[1].driver_name, "Bob")

    def test_roster_rebuilt_when_driver_set_changes(self):
        first = self.connector._build_driver_roster(self.static, _make_sm_shared(self.vehicles))
        changed = [dict(v) for v in self.vehicles]
        changed[1]["driverName"] = b"Alice"
        second = self.connector._build_driver_roster(self.static, _make_sm_shared(changed))
        self.assertIsNot(first, second)
        self.assertEqual(second[1].driver_name, "Alice")

    def test_roster_none_without_second_monitor(self):
        self.assertIsNone(self.connector._build_driver_roster(self.static, None))


class TestPreflightSecondMonitorDeclaration(unittest.TestCase):
    def setUp(self):
        self.connector = _make_connector()

    def test_not_declared_without_opponents(self):
        shared = _make_sm_shared([{"carId": 0, "isConnected": 1}], focus=0)
        self.connector._maybe_declare_second_monitor_source(shared)
        self.assertNotIn("second_monitor", self.connector._required_validations)

    def test_not_declared_without_shared_memory(self):
        self.connector._maybe_declare_second_monitor_source(None)
        self.assertNotIn("second_monitor", self.connector._required_validations)

    def test_declared_with_opponents_and_dropped_on_validation_reset(self):
        shared = _make_sm_shared(
            [{"carId": 0, "isConnected": 1}, {"carId": 1, "isConnected": 1}],
            focus=0,
        )
        self.connector._maybe_declare_second_monitor_source(shared)
        self.assertIn("second_monitor", self.connector._required_validations)
        self.assertFalse(self.connector._validated_packet["second_monitor"])
        # Class-level declaration must stay untouched.
        self.assertNotIn("second_monitor", AssettoCorsaConnector._required_validations)

        self.connector._reset_validation_state()
        self.assertNotIn("second_monitor", self.connector._required_validations)
        self.assertNotIn("second_monitor", self.connector._validated_packet)

    def test_player_source_declared_statically(self):
        self.assertIn("shared_memory", AssettoCorsaConnector._required_validations)


class TestBuildPlayerTelemetryAidFlags(unittest.TestCase):
    """Live ABS/TC come from the UDP remote-telemetry stream. Shared memory
    only carries the aid *setting* (slip-ratio limit, 0 = off), so
    physics.abs/tc must never drive the flags, and without a stream the
    flags stay None."""

    def setUp(self):
        self.connector = _make_connector()

    def _telemetry_with_stream(self, aid_flags, physics=None):
        self.connector._remote_telemetry = MagicMock()
        self.connector._remote_telemetry.poll_aid_flags.return_value = aid_flags
        return self.connector._build_player_telemetry(
            **_make_player_telemetry_args(physics or rolling_straight(ACPhysics()))
        )

    # Complementary states so swapped abs/tc wiring fails both tests.
    def test_abs_intervening_tc_idle(self):
        telemetry = self._telemetry_with_stream((True, False))
        self.assertIs(telemetry.abs_active, True)
        self.assertIs(telemetry.tc_active, False)

    def test_tc_intervening_abs_idle(self):
        telemetry = self._telemetry_with_stream((False, True))
        self.assertIs(telemetry.abs_active, False)
        self.assertIs(telemetry.tc_active, True)

    def test_stream_down_reports_none(self):
        telemetry = self._telemetry_with_stream(None)
        self.assertIsNone(telemetry.abs_active)
        self.assertIsNone(telemetry.tc_active)

    def test_no_client_reports_none(self):
        self.connector._remote_telemetry = None
        telemetry = self.connector._build_player_telemetry(
            **_make_player_telemetry_args(rolling_straight(ACPhysics()))
        )
        self.assertIsNone(telemetry.abs_active)
        self.assertIsNone(telemetry.tc_active)

    def test_aid_settings_in_shared_memory_never_drive_the_flags(self):
        physics = rolling_straight(ACPhysics())
        physics.abs = 0.9  # enabled setting, aid currently idle
        physics.tc = 0.65
        telemetry = self._telemetry_with_stream((False, False), physics)
        self.assertIs(telemetry.abs_active, False)
        self.assertIs(telemetry.tc_active, False)


class TestBuildPlayerTelemetryChassisChannels(unittest.TestCase):
    """G-forces and front wheel angle for the copy report."""

    def setUp(self):
        self.connector = _make_connector()
        self.connector._telemetry_receiver = MagicMock()
        self.connector._remote_telemetry = None

    def _telemetry(self, physics):
        return self.connector._build_player_telemetry(**_make_player_telemetry_args(physics))

    def test_the_clutch_is_pedal_travel(self):
        # The page reads 1 with the pedal up.
        physics = rolling_straight(ACPhysics())
        physics.clutch = 1.0
        self.assertEqual(self._telemetry(physics).clutch, 0.0)

    def test_gears_count_reverse_as_minus_one_and_neutral_as_zero(self):
        # The page counts reverse as 0, neutral as 1 and first as 2.
        gears = []
        for kunos_gear in (0, 1, 2):
            physics = rolling_straight(ACPhysics())
            physics.gear = kunos_gear
            gears.append(self._telemetry(physics).gear)
        self.assertEqual(gears, [-1, 0, 1])

    def test_yaw_rate_is_the_vertical_angular_velocity(self):
        physics = rolling_straight(ACPhysics())
        physics.localAngularVel[1] = 0.4
        self.assertAlmostEqual(self._telemetry(physics).yaw_rate_rad_s, 0.4, places=6)

    def test_pitch_rate_is_positive_nose_up(self):
        # localAngularVel[0] rises as the nose dives (it tracks the rake rate in AeroLogger laps).
        physics = rolling_straight(ACPhysics())
        physics.localAngularVel[0] = -0.3
        self.assertAlmostEqual(self._telemetry(physics).pitch_rate_rad_s, 0.3, places=6)

    def test_pitch_is_the_noses_angle_above_the_horizon(self):
        physics = rolling_straight(ACPhysics())
        physics.pitch = 0.05
        self.assertAlmostEqual(self._telemetry(physics).pitch_rad, 0.05, places=6)

    def test_acceleration_is_read_in_the_car_frame(self):
        physics = rolling_straight(ACPhysics())
        physics.accG[0] = 1.25
        physics.accG[1] = 0.5
        physics.accG[2] = -0.75
        telemetry = self._telemetry(physics)
        self.assertAlmostEqual(telemetry.lateral_g, 1.25)
        self.assertAlmostEqual(telemetry.longitudinal_g, -0.75)
        self.assertAlmostEqual(telemetry.vertical_g, 0.5)

    def test_a_wheel_turned_left_reads_positive_whichever_way_its_heading_points(self):
        # Heading 0 faces +z, and the car's left is +x.
        physics = rolling_straight(ACPhysics())
        physics.tyreContactHeading[0] = AcsVec3(math.sin(0.1), 0.0, math.cos(0.1))
        physics.tyreContactHeading[1] = AcsVec3(-math.sin(0.1), 0.0, -math.cos(0.1))
        wheels = self._telemetry(physics).wheels
        self.assertAlmostEqual(wheels[0].steer_angle_rad, 0.1, places=6)
        self.assertAlmostEqual(wheels[1].steer_angle_rad, 0.1, places=6)
        self.assertAlmostEqual(wheels[2].steer_angle_rad, 0.0, places=6)

    def test_each_wheel_carries_its_tyre_load(self):
        physics = rolling_straight(ACPhysics())
        physics.wheelLoad[:] = [3100.0, 3200.0, 3900.0, 4000.0]
        wheels = self._telemetry(physics).wheels
        self.assertEqual([wheel.load_n for wheel in wheels], [3100.0, 3200.0, 3900.0, 4000.0])

    def test_slip_is_where_the_car_goes_against_where_each_wheel_points(self):
        # Heading 0 faces +z. The car travels 0.05 rad to its left (+x); the
        # front left wheel points 0.1 rad left, the others straight ahead.
        physics = rolling_straight(ACPhysics())
        physics.velocity[0], physics.velocity[2] = 30.0 * math.sin(0.05), 30.0 * math.cos(0.05)
        physics.tyreContactHeading[0] = AcsVec3(math.sin(0.1), 0.0, math.cos(0.1))
        slips = [wheel.slip_angle_rad for wheel in self._telemetry(physics).wheels]
        for slip, expected in zip(slips, (-0.05, 0.05, 0.05, 0.05)):
            self.assertAlmostEqual(slip, expected, places=6)

    def test_an_unread_contact_heading_is_loud(self):
        with self.assertRaises(ZeroDivisionError):
            self._telemetry(ACPhysics())


class TestCarClassMappingWarnOnce(unittest.TestCase):
    def test_unmapped_model_warns_once(self):
        model = "test_only_unmapped_mod_car"
        car_class_mapping._warned_unmapped_models.discard(model)
        try:
            with patch.object(car_class_mapping.logger, "warning") as mock_warning:
                info_first = car_class_mapping.get_car_info(model)
                info_second = car_class_mapping.get_car_info(model)
            self.assertEqual(info_first, (model, "DEF"))
            self.assertEqual(info_second, (model, "DEF"))
            self.assertEqual(mock_warning.call_count, 1)
        finally:
            car_class_mapping._warned_unmapped_models.discard(model)


if __name__ == "__main__":
    unittest.main()


class TestUnderWayInference(unittest.TestCase):
    """Classic AC publishes no pre-session ordinal, so 'under way' is inferred
    and must be latched monotone within a session."""

    def setUp(self):
        self.connector = _make_connector()
        self.connector._under_way_latched = False
        self.connector._session_time_left_at_entry = None

    @staticmethod
    def _raw(**overrides):
        raw = {
            "completed_laps": 0,
            "speed_kph": 0.0,
            "session_time_left": 600.0,
            "status_id": AcStatus.AC_LIVE,
            "flag_id": 0,
        }
        raw.update(overrides)
        return raw

    def test_stationary_car_with_no_lap_is_not_under_way(self):
        self.assertFalse(self.connector._infer_under_way(self._raw()))

    def test_moving_car_is_under_way(self):
        self.assertTrue(self.connector._infer_under_way(self._raw(speed_kph=40.0)))

    def test_completed_lap_means_under_way(self):
        self.assertTrue(self.connector._infer_under_way(self._raw(completed_laps=3)))

    def test_clock_counting_down_means_under_way(self):
        self.connector._infer_under_way(self._raw(session_time_left=600.0))
        self.assertTrue(self.connector._infer_under_way(self._raw(session_time_left=580.0)))

    def test_a_mid_session_garage_stop_does_not_read_as_pre_session(self):
        """A driver who has run laps and then parks in the garage stays RUNNING,
        never falling back to a pre-session stage."""
        self.assertTrue(self.connector._infer_under_way(self._raw(completed_laps=2, speed_kph=50.0)))
        stopped_in_garage = self._raw(completed_laps=2, speed_kph=0.0)
        self.assertTrue(self.connector._infer_under_way(stopped_in_garage))

    def test_latch_clears_with_the_session(self):
        """A restarted grid must not inherit the previous session's latch."""
        self.connector._infer_under_way(self._raw(speed_kph=40.0))
        self.connector._reset_session_tracking(now=None)
        self.assertFalse(self.connector._infer_under_way(self._raw()))


class TestSessionScopePrecedesTheLifecycle(unittest.TestCase):
    """The observation for the first frame of a new AC session must not carry
    the previous session's under-way latch, or the session opens in RUNNING
    and never reports a PRE_* stage."""

    def setUp(self):
        from models.session import SessionRunState

        self.run_state = SessionRunState
        self.connector = _make_connector()
        self.connector._game_state = GameState.LOADED
        self.connector._graphics_map = object()
        self.connector._static_map = object()
        self.connector._physics_map = object()
        self.connector._read_second_monitor_shared = lambda: None
        self.connector._advance_connection_state = lambda *args: GameState.LOADED
        self.connector._resolve_status = lambda *args: AcStatus.AC_LIVE
        self.connector._sync_state_with_status = lambda state, status: state
        self.connector._maybe_create_telemetry_receiver = lambda track_length: None

        self.observed = []

        def spy(observation):
            self.observed.append(observation)
            # NO_SESSION stops update_state right after the lifecycle call, so
            # the frame under test is the observation and nothing downstream.
            from models.session import SessionStatus
            from models.session.session_observation import SessionSnapshot

            return SessionSnapshot(
                status=SessionStatus.NO_SESSION, session_id=None, is_new_session=False
            )

        self.connector._lifecycle.observe = spy

    def _run_frame(self, track: str, *, speed_kph: float) -> None:
        graphics = ACGraphics()
        graphics.session = 2  # AC_RACE
        graphics.status = int(AcStatus.AC_LIVE)
        graphics.sessionTimeLeft = 600_000.0
        graphics.normalizedCarPosition = 0.0
        static = ACStatic()
        static.track = track
        static.trackConfiguration = ""
        static.trackSPlineLength = 5000.0
        static.carModel = "ks_ferrari_488_gt3"
        static.playerName = "Player One"
        physics = ACPhysics()
        physics.speedKmh = speed_kph
        self.connector._read_shared_memory = lambda: (graphics, static, physics)
        self.connector.update_state()

    def test_new_session_key_reports_not_started_despite_the_old_latch(self):
        # State the previous session leaves behind: it ran, so the latch is set
        # and the tracking fields belong to that session's key.
        self.connector._under_way_latched = True
        self.connector._tracked_session_key = "ac_Monza__5000_2"

        self._run_frame("Spa", speed_kph=0.0)

        self.assertEqual(len(self.observed), 1)
        self.assertEqual(self.observed[0].run_state, self.run_state.NOT_STARTED)

    def test_the_new_session_opens_in_a_pre_stage(self):
        """The captured frame, fed to the real lifecycle exactly as
        _begin_session would, must mint the session in PRE_RACE, not RACE."""
        from game_monitor.tracking.session_lifecycle import SessionLifecycle
        from models.session import SessionStatus

        self.connector._under_way_latched = True
        self.connector._tracked_session_key = "ac_Monza__5000_2"

        self._run_frame("Spa", speed_kph=0.0)

        snapshot = SessionLifecycle().observe(self.observed[0])
        self.assertTrue(snapshot.is_new_session)
        self.assertEqual(snapshot.status, SessionStatus.PRE_RACE)

    def test_scope_is_not_reset_while_the_key_holds(self):
        """A mid-session frame must keep the latch: re-scoping every frame
        would re-announce the grid load in the middle of a session."""
        self.connector._under_way_latched = True
        self.connector._tracked_session_key = "ac_Spa__5000_2"

        self._run_frame("Spa", speed_kph=0.0)

        self.assertEqual(self.observed[0].run_state, self.run_state.RUNNING)


class _PlayerFrameReached(Exception):
    pass


class TestACPhysicsBeforeTheCarSpawns(unittest.TestCase):
    """AC's graphics page reports a new session live on its first frame, while
    the physics page still has every car field zero."""

    def setUp(self):
        from models.session import SessionStatus
        from models.session.session_observation import SessionSnapshot

        self.connector = _make_connector()
        self.connector._game_state = GameState.LOADED
        self.connector._graphics_map = object()
        self.connector._static_map = object()
        self.connector._physics_map = object()
        self.connector._read_second_monitor_shared = lambda: None
        self.connector._advance_connection_state = lambda *args: GameState.LOADED
        self.connector._resolve_status = lambda *args: AcStatus.AC_LIVE
        self.connector._sync_state_with_status = lambda state, status: state
        self.connector._maybe_create_telemetry_receiver = lambda track_length: None
        self.connector._lifecycle.observe = lambda observation: SessionSnapshot(
            status=SessionStatus.PRACTICE, session_id="session", is_new_session=False
        )

        def reached(**kwargs):
            raise _PlayerFrameReached()

        self.connector._build_player_telemetry = reached

    def _update(self, physics):
        graphics = ACGraphics()
        graphics.session = 0  # AC_PRACTICE
        graphics.status = int(AcStatus.AC_LIVE)
        graphics.sessionTimeLeft = 600_000.0
        graphics.normalizedCarPosition = 0.0
        static = ACStatic()
        static.track = "spa"
        static.trackConfiguration = ""
        static.trackSPlineLength = 7000.0
        static.carModel = "ks_ferrari_488_gt3"
        static.playerName = "Player One"
        self.connector._read_shared_memory = lambda: (graphics, static, physics)
        self.connector.update_state()

    def test_a_page_with_every_car_field_zero_builds_no_player_frame(self):
        self._update(ACPhysics())

    def test_the_car_is_tracked_once_it_spawns(self):
        self._update(ACPhysics())
        with self.assertRaises(_PlayerFrameReached):
            self._update(rolling_straight(ACPhysics()))


class TestACObservation(unittest.TestCase):
    """AC's readings must fold into the same lifecycle every other sim uses."""

    def setUp(self):
        self.connector = _make_connector()
        self.connector._game_state = GameState.LOADED
        self.connector._under_way_latched = False
        self.connector._session_time_left_at_entry = None

    @staticmethod
    def _raw(**overrides):
        raw = {
            "completed_laps": 0,
            "speed_kph": 0.0,
            "session_time_left": 600.0,
            "status_id": AcStatus.AC_LIVE,
            "flag_id": 0,
            "session_type_id": 2,  # AC_RACE
            "is_in_pit": False,
            "is_in_pit_lane": False,
            "race_position": 1,
        }
        raw.update(overrides)
        return raw

    def test_replay_reports_no_session(self):
        """A replay is the ABSENCE of a session, not a session that ended."""
        obs = self.connector._build_observation(self._raw(status_id=AcStatus.AC_REPLAY), "ac_key")
        self.assertIsNone(obs.session_key)
        self.assertIsNone(obs.session_type)

    def test_unknown_session_type_reports_no_session(self):
        obs = self.connector._build_observation(self._raw(session_type_id=-1), "ac_key")
        self.assertIsNone(obs.session_key)

    def test_stationary_pre_grid_frame_is_not_started(self):
        from models.session import SessionRunState
        obs = self.connector._build_observation(self._raw(), "ac_key")
        self.assertEqual(obs.run_state, SessionRunState.NOT_STARTED)

    def test_checkered_flag_reports_finished(self):
        from game_monitor.connectors.assetto_corsa.memory_layout import AcFlagType
        from models.session import SessionRunState
        obs = self.connector._build_observation(
            self._raw(flag_id=AcFlagType.AC_CHECKERED_FLAG, completed_laps=5), "ac_key"
        )
        self.assertEqual(obs.run_state, SessionRunState.FINISHED)

    def test_pause_holds_the_stage(self):
        obs = self.connector._build_observation(self._raw(status_id=AcStatus.AC_PAUSE), "ac_key")
        self.assertIsNone(obs.run_state)

    def test_drift_and_drag_fold_into_practice(self):
        """These session types fold into PRACTICE rather than raising."""
        from models.session import SessionType
        for session_type_id in (3, 4, 5, 6):
            self.assertEqual(
                self.connector._map_session_type(session_type_id), SessionType.PRACTICE
            )

    def test_ac_produces_the_full_race_ladder(self):
        from game_monitor.connectors.assetto_corsa.memory_layout import AcFlagType
        from game_monitor.tracking.session_lifecycle import SessionLifecycle
        from models.session import SessionStatus

        lifecycle = SessionLifecycle()
        pre = lifecycle.observe(self.connector._build_observation(self._raw(), "ac_key"))
        self.assertEqual(pre.status, SessionStatus.PRE_RACE)

        running = lifecycle.observe(
            self.connector._build_observation(self._raw(speed_kph=60.0), "ac_key")
        )
        self.assertEqual(running.status, SessionStatus.RACE)

        flagged = lifecycle.observe(
            self.connector._build_observation(
                self._raw(speed_kph=60.0, completed_laps=5,
                          flag_id=AcFlagType.AC_CHECKERED_FLAG, race_position=2),
                "ac_key",
            )
        )
        self.assertEqual(flagged.status, SessionStatus.RACE_CHECKERED)
