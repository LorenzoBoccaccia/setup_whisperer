# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

import dataclasses
import math
import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from game_monitor.connectors.assetto_corsa.memory_layout import ACStatic, AcsVec3
from game_monitor.connectors.assetto_corsa_competizione.acc_connector import (
    ACC_RIDE_HEIGHT_FROM_SUSPENSION,
    AssettoCorsaCompetizioneConnector,
)
from game_monitor.connectors.assetto_corsa_competizione.memory_layout import ACCGraphics, ACCPhysics
from game_monitor.connectors.assetto_corsa_competizione.udp_high_level_listener import (
    CarInfo,
    CarLocationType,
    DriverInfo,
    GameStatus,
    UDPHighLevelListener,
    LapInfo,
    RealtimeCarUpdate,
    RealtimeUpdate,
    TrackData,
)
from game_monitor.connectors.assetto_corsa_competizione.udp_low_level_listener import (
    UDPLowLevelListener,
)
from kunos_physics import rolling_straight
from models.core import GameState
from models.session import SessionFlag, SessionRunState, SessionStatus, SessionType
from voice.voice_client import VoiceClient


def _make_lap(laptime_ms=None):
    return LapInfo(
        laptime_ms=laptime_ms,
        splits_ms=[None, None, None],
        car_index=0,
        driver_index=0,
        is_invalid=False,
        is_valid_for_best=False,
        lap_type="regular",
    )


def _make_realtime_update(session_type=0, phase=5, session_end_time_ms=3_600_000.0):
    return RealtimeUpdate(
        event_index=0,
        session_index=0,
        session_type=session_type,
        phase=phase,
        session_time_ms=1_000.0,
        session_end_time_ms=session_end_time_ms,
        focused_car_index=0,
        active_camera_set="",
        active_camera="",
        current_hud_page="",
        is_replay_playing=False,
        replay_session_time_ms=None,
        replay_remaining_time_ms=None,
        time_of_day_ms=0.0,
        ambient_temp=20,
        track_temp=25,
        clouds=0.0,
        rain_level=0.0,
        wetness=0.0,
        best_session_lap=_make_lap(),
        remaining_bytes=b"",
    )


def _make_car_update():
    return RealtimeCarUpdate(
        car_index=0,
        driver_index=0,
        driver_count=1,
        gear=3,
        world_pos_x=100.0,
        world_pos_y=200.0,
        yaw=0.0,
        car_location=CarLocationType.TRACK,
        kmh=150,
        position=1,
        cup_position=1,
        track_position=1,
        spline_position=0.25,
        laps=2,
        delta_ms=0,
        best_session_lap=_make_lap(),
        last_lap=_make_lap(),
        current_lap=_make_lap(laptime_ms=45_000),
        remaining_bytes=b"",
    )


class ACCConnectorTestBase(unittest.TestCase):
    def setUp(self):
        self.mock_voice = MagicMock(spec=VoiceClient)

        self.udp_patcher = patch(
            'game_monitor.connectors.assetto_corsa_competizione.acc_connector.UDPHighLevelListener'
        )
        self.mock_udp_cls = self.udp_patcher.start()
        self.mock_udp = self.mock_udp_cls.return_value

        self.config_patcher = patch(
            'game_monitor.connectors.assetto_corsa_competizione.acc_connector.load_broadcasting_config'
        )
        self.mock_config = self.config_patcher.start()
        self.mock_config.return_value.updListenerPort = 9000
        self.mock_config.return_value.connectionPassword = "asd"
        self.mock_config.return_value.commandPassword = ""

        self.connector = AssettoCorsaCompetizioneConnector(self.mock_voice)

    def tearDown(self):
        patch.stopall()


class TestACCSessionMapping(ACCConnectorTestBase):
    def test_map_session_type_broadcast_values(self):
        self.assertEqual(self.connector._map_session_type(0), SessionType.PRACTICE)
        self.assertEqual(self.connector._map_session_type(4), SessionType.QUALIFYING)
        self.assertEqual(self.connector._map_session_type(9), SessionType.QUALIFYING)
        self.assertEqual(self.connector._map_session_type(10), SessionType.RACE)
        # Hotlap variants fold into PRACTICE: open running with no
        # classification.
        self.assertEqual(self.connector._map_session_type(11), SessionType.PRACTICE)
        self.assertEqual(self.connector._map_session_type(12), SessionType.PRACTICE)
        self.assertEqual(self.connector._map_session_type(13), SessionType.PRACTICE)

    def test_map_session_type_unknown_raises(self):
        # AC shared-memory ordinals (1=Qualy, 2=Race) are NOT valid
        # broadcast values.
        for raw in (1, 2, 3, 99):
            with self.assertRaises(ValueError):
                self.connector._map_session_type(raw)

    def test_replay_is_absence_not_a_crash(self):
        """A replay is the absence of a session, not an error."""
        self.assertIsNone(self.connector._map_session_type(14))

    def test_pre_session_ordinals_are_not_started(self):
        """Every ordinal on ACC's pre-session ladder reports NOT_STARTED as its
        own phase value. PRE_PRACTICE and PRE_QUALIFYING exist only because
        the ordinals stay distinct."""
        for phase in (0, 1, 2, 4):
            self.assertEqual(self.connector._map_run_state(phase), SessionRunState.NOT_STARTED)

    def test_formation_and_session_are_running(self):
        """Formation is RUNNING: the car is moving and telemetry is live."""
        for phase in (3, 5):
            self.assertEqual(self.connector._map_run_state(phase), SessionRunState.RUNNING)

    def test_session_over_is_finished(self):
        self.assertEqual(self.connector._map_run_state(6), SessionRunState.FINISHED)

    def test_map_run_state_unknown_raises(self):
        with self.assertRaises(ValueError):
            self.connector._map_run_state(9)


class TestACCPlayerLapTiming(ACCConnectorTestBase):
    def _seed_timing_state(self):
        self.connector._last_player_lap_number = 3
        self.connector._last_player_lap_distance = 1000.0
        self.connector._last_player_lap_progress = 0.5
        self.connector._last_player_raw_time_ms = 50_000
        self.connector._last_player_adjusted_time_ms = 50_000
        self.connector._player_lap_max_raw_time_ms = 50_000
        self.connector._player_time_offset_ms = 0
        self.connector._player_time_offset_lap_number = 3

    def test_small_regression_is_stale_datagram(self):
        self._seed_timing_state()
        result = self.connector._compute_player_lap_timing(
            raw_time_ms=49_500,
            track_length=2000.0,
            lap_progress=0.49,
            lap_distance=980.0,
            lap_number=3,
            completed_laps=2,
        )
        self.assertIsNone(result)
        # Timing state untouched: no offset bump for a reordered packet.
        self.assertEqual(self.connector._player_time_offset_ms, 0)
        self.assertEqual(self.connector._last_player_adjusted_time_ms, 50_000)

    def test_large_regression_is_lap_wrap(self):
        self._seed_timing_state()
        result = self.connector._compute_player_lap_timing(
            raw_time_ms=100,
            track_length=2000.0,
            lap_progress=0.01,
            lap_distance=20.0,
            lap_number=3,
            completed_laps=3,
        )
        self.assertEqual(result, (100, 50_100))
        self.assertEqual(self.connector._player_time_offset_ms, 50_000)


class ACCPlayerFrameTestBase(ACCConnectorTestBase):
    def _player_frame(self, physics):
        """The player frame the connector builds from this physics page."""
        frame = self._feed(physics)
        self.assertIsNotNone(frame)
        return frame

    def _feed(self, physics):
        """Feed one player update over this physics page; the player frame, if one was built."""
        static = ACStatic()
        static.playerName = "Max"
        static.playerSurname = "Power"
        graphics = ACCGraphics()
        graphics.tyreCompound = "dry_compound"

        self.connector._game_state = GameState.ACTIVE
        self.connector._track_data = TrackData(
            connection_id=1,
            track_name="Monza",
            track_id=1,
            track_meters=5790,
            camera_sets={},
            hud_pages=[],
        )
        self.connector._player_car_index = 0
        self.connector._cars = {
            0: CarInfo(car_index=0, car_model_type=2, drivers=[DriverInfo("Max", "Power", "POW", 0, 0)]),
            5: CarInfo(car_index=5, car_model_type=2, drivers=[DriverInfo("Ada", "Lovelace", "LOV", 0, 0)]),
        }
        self.connector._physics_map = bytes(physics)
        self.connector._static_map = bytes(static)
        self.connector._graphics_map = bytes(graphics)

        session = SimpleNamespace(time_remaining_seconds=None)
        with patch.object(self.connector._session_manager, 'get_current_session', return_value=session), \
                patch.object(self.connector, 'ingest_telemetry_frame'):
            self.connector._on_realtime_car(_make_car_update())

        return self.connector._last_player_telemetry


class TestACCPlayerAidFlags(ACCPlayerFrameTestBase):
    """The abs/tc shared-memory floats (live intervention magnitude, >0 while
    the aid works) land on the player frame as abs_active/tc_active booleans.
    The absInAction/tcinAction ints are dead fields ("Not used by ACC") and
    must be ignored even when set."""

    def _aid_frame(self, abs_level, tc_level, dead_ints=0):
        physics = rolling_straight(ACCPhysics())
        physics.abs = abs_level
        physics.tc = tc_level
        # Prove the dead ints have no influence in either direction.
        physics.absInAction = dead_ints
        physics.tcinAction = dead_ints
        return self._player_frame(physics)

    # Complementary states so swapped abs/tc wiring fails both tests.
    def test_abs_intervening_tc_idle(self):
        frame = self._aid_frame(abs_level=0.42, tc_level=0.0)
        self.assertIs(frame.abs_active, True)
        self.assertIs(frame.tc_active, False)

    def test_tc_intervening_abs_idle(self):
        frame = self._aid_frame(abs_level=0.0, tc_level=1.0)
        self.assertIs(frame.abs_active, False)
        self.assertIs(frame.tc_active, True)

    def test_dead_int_flags_do_not_fake_interventions(self):
        frame = self._aid_frame(abs_level=0.0, tc_level=0.0, dead_ints=1)
        self.assertIs(frame.abs_active, False)
        self.assertIs(frame.tc_active, False)


class TestACCRideHeightFromSuspension(ACCPlayerFrameTestBase):
    """ACC publishes no ride height; each axle's suspension travel stands in for it."""

    def _frame_with_travel(self, *travel_m):
        physics = rolling_straight(ACCPhysics())
        for wheel, travel in enumerate(travel_m):
            physics.suspensionTravel[wheel] = travel
        physics.rideHeight[0] = physics.rideHeight[1] = 0.0
        return self._player_frame(physics)

    def test_each_axle_rides_lower_by_its_mean_travel(self):
        frame = self._frame_with_travel(0.020, 0.022, 0.030, 0.034)
        self.assertAlmostEqual(frame.ride_height_front_mm, -21.0, places=4)
        self.assertAlmostEqual(frame.ride_height_rear_mm, -32.0, places=4)

    def test_braking_dive_reads_as_rake(self):
        # The fronts compress more than the rears: the nose drops.
        level = self._frame_with_travel(0.020, 0.020, 0.020, 0.020)
        diving = self._frame_with_travel(0.035, 0.035, 0.015, 0.015)
        rake = lambda frame: frame.ride_height_rear_mm - frame.ride_height_front_mm
        self.assertAlmostEqual(rake(diving) - rake(level), 20.0, places=4)

    def test_the_stand_in_is_declared(self):
        self._frame_with_travel(0.02, 0.02, 0.02, 0.02)
        self.assertIn(ACC_RIDE_HEIGHT_FROM_SUSPENSION, self.connector.game_quirks())


class TestACCDriverNames(ACCPlayerFrameTestBase):
    def test_every_car_carries_its_driver_from_the_entry_list(self):
        self._feed(rolling_straight(ACCPhysics()))
        opponent = dataclasses.replace(_make_car_update(), car_index=5, position=2)
        with patch.object(self.connector, "ingest_telemetry_frame") as ingest,                 patch.object(self.connector._session_manager, "get_current_session",
                             return_value=SimpleNamespace(time_remaining_seconds=None)):
            self.connector._on_realtime_car(opponent)
        self.assertEqual(ingest.call_args.args[0].driver_name, "Ada Lovelace")

    def test_a_driver_the_entry_list_does_not_have_is_loud(self):
        self._feed(rolling_straight(ACCPhysics()))
        unknown_driver = dataclasses.replace(_make_car_update(), car_index=5, driver_index=3)
        with patch.object(self.connector, "ingest_telemetry_frame"),                 patch.object(self.connector._session_manager, "get_current_session",
                             return_value=SimpleNamespace(time_remaining_seconds=None)),                 self.assertRaises(ValueError):
            self.connector._on_realtime_car(unknown_driver)


class TestACCPhysicsBeforeTheCarSpawns(ACCPlayerFrameTestBase):
    def test_a_page_with_every_car_field_zero_builds_no_player_frame(self):
        # ACC ticks the physics page from its menus on, all zeros until the car spawns.
        self.assertIsNone(self._feed(ACCPhysics()))

    def test_the_car_is_tracked_once_it_spawns(self):
        self.assertIsNone(self._feed(ACCPhysics()))
        self.assertIsNotNone(self._feed(rolling_straight(ACCPhysics())))


class TestACCChassisChannels(ACCPlayerFrameTestBase):
    """G-forces and front wheel angle for the copy report."""

    def test_the_clutch_is_pedal_travel(self):
        # The page reads 1 with the pedal up.
        physics = rolling_straight(ACCPhysics())
        physics.clutch = 1.0
        self.assertEqual(self._player_frame(physics).clutch, 0.0)

    def test_gears_count_reverse_as_minus_one_and_neutral_as_zero(self):
        # The page counts reverse as 0, neutral as 1 and first as 2.
        gears = []
        for kunos_gear in (0, 1, 2):
            physics = rolling_straight(ACCPhysics())
            physics.gear = kunos_gear
            gears.append(self._player_frame(physics).gear)
        self.assertEqual(gears, [-1, 0, 1])

    def test_yaw_rate_is_the_vertical_angular_velocity(self):
        physics = rolling_straight(ACCPhysics())
        physics.localAngularVel[1] = 0.4
        self.assertAlmostEqual(self._player_frame(physics).yaw_rate_rad_s, 0.4, places=6)

    def test_pitch_rate_is_positive_nose_up(self):
        physics = rolling_straight(ACCPhysics())
        physics.localAngularVel[0] = -0.3
        self.assertAlmostEqual(self._player_frame(physics).pitch_rate_rad_s, 0.3, places=6)

    def test_pitch_is_the_noses_angle_above_the_horizon(self):
        # On the ACC logger's Spa laps pitch follows the road's slope one for one, uphill positive.
        physics = rolling_straight(ACCPhysics())
        physics.pitch = 0.05
        self.assertAlmostEqual(self._player_frame(physics).pitch_rad, 0.05, places=6)

    def test_acceleration_is_read_in_the_car_frame(self):
        physics = rolling_straight(ACCPhysics())
        physics.accG[0] = 1.25
        physics.accG[1] = 0.5
        physics.accG[2] = -0.75
        frame = self._player_frame(physics)
        self.assertAlmostEqual(frame.lateral_g, 1.25)
        self.assertAlmostEqual(frame.longitudinal_g, -0.75)
        self.assertAlmostEqual(frame.vertical_g, 0.5)

    def test_a_wheel_turned_left_reads_positive_whichever_way_its_heading_points(self):
        # Heading 0 faces +z, and the car's left is +x.
        physics = rolling_straight(ACCPhysics())
        physics.tyreContactHeading[0] = AcsVec3(math.sin(0.1), 0.0, math.cos(0.1))
        physics.tyreContactHeading[1] = AcsVec3(-math.sin(0.1), 0.0, -math.cos(0.1))
        wheels = self._player_frame(physics).wheels
        self.assertAlmostEqual(wheels[0].steer_angle_rad, 0.1, places=6)
        self.assertAlmostEqual(wheels[1].steer_angle_rad, 0.1, places=6)
        self.assertAlmostEqual(wheels[2].steer_angle_rad, 0.0, places=6)

    def test_no_wheel_carries_a_load_acc_does_not_publish(self):
        physics = rolling_straight(ACCPhysics())
        physics.wheelLoad[:] = [3100.0, 3200.0, 3900.0, 4000.0]
        self.assertEqual([wheel.load_n for wheel in self._player_frame(physics).wheels], [None] * 4)


class TestACCEntryListMerge(ACCConnectorTestBase):
    def test_entry_list_merge_keeps_enriched_cars(self):
        enriched = CarInfo(
            car_index=1,
            car_model_type=5,
            drivers=[DriverInfo("Max", "Power", "MPO", 0, 0)],
        )
        self.connector._cars = {1: enriched, 9: CarInfo(car_index=9, car_model_type=3)}

        self.connector._on_session_event([CarInfo(car_index=1), CarInfo(car_index=2)])

        # Existing enriched entry preserved, new shell added, departed dropped
        self.assertIs(self.connector._cars[1], enriched)
        self.assertIsNone(self.connector._cars[2].car_model_type)
        self.assertNotIn(9, self.connector._cars)
        self.assertTrue(self.connector._entry_list_received)
        self.assertFalse(self.connector._entry_list_request_inflight)


class TestACCMetadataRetry(ACCConnectorTestBase):
    def test_inflight_only_set_when_send_happened(self):
        self.connector._low_level._status = UDPLowLevelListener.STATUS_CONNECTED
        self.mock_udp.request_entry_list.return_value = False

        self.connector.update_state()
        self.assertFalse(self.connector._entry_list_request_inflight)
        self.assertEqual(self.mock_udp.request_entry_list.call_count, 1)

        # Retries after promotion to LOADED (not an IDLE-only one-shot)
        self.mock_udp.request_entry_list.return_value = True
        self.connector.update_state()
        self.assertEqual(self.connector.get_game_state(), GameState.LOADED)
        self.assertTrue(self.connector._entry_list_request_inflight)
        self.assertEqual(self.mock_udp.request_entry_list.call_count, 2)

        # In-flight suppresses further requests
        self.connector.update_state()
        self.assertEqual(self.mock_udp.request_entry_list.call_count, 2)


class TestACCBootstrapSession(ACCConnectorTestBase):
    def test_first_session_pends_without_player_telemetry(self):
        """Bootstrap: a realtime update before any player frame must store a
        pending session instead of crashing on the missing telemetry."""
        self.connector._track_data = TrackData(
            connection_id=1,
            track_name="Monza",
            track_id=1,
            track_meters=5790,
            camera_sets={},
            hud_pages=[],
        )
        self.connector._game_state = GameState.LOADED

        with patch.object(self.connector, '_maybe_create_telemetry_receiver'):
            self.connector._handle_realtime_update(_make_realtime_update())

        pending = self.connector._pending_session
        self.assertIsNotNone(pending)
        self.assertEqual(pending.session_type, SessionType.PRACTICE)
        self.assertEqual(pending.status, SessionStatus.PRACTICE)
        self.assertIsNone(self.connector._session_manager.get_current_session())

    def _pending_session(self):
        self.connector._track_data = TrackData(
            connection_id=1,
            track_name="Monza",
            track_id=1,
            track_meters=5790,
            camera_sets={},
            hud_pages=[],
        )
        self.connector._game_state = GameState.LOADED
        with patch.object(self.connector, '_maybe_create_telemetry_receiver'):
            self.connector._handle_realtime_update(_make_realtime_update())
        return self.connector._pending_session

    def test_acc_publishes_no_ghost_flag_so_cars_are_always_solid(self):
        self.assertTrue(self._pending_session().cars_collide)

    def test_lap_race_total_is_unknown(self):
        self.connector._track_data = TrackData(
            connection_id=1,
            track_name="Monza",
            track_id=1,
            track_meters=5790,
            camera_sets={},
            hud_pages=[],
        )
        self.connector._game_state = GameState.LOADED

        with patch.object(self.connector, '_maybe_create_telemetry_receiver'):
            self.connector._handle_realtime_update(
                _make_realtime_update(session_end_time_ms=0.0)
            )

        pending = self.connector._pending_session
        self.assertIsNotNone(pending)
        self.assertIsNone(pending.total_laps)
        self.assertIsNone(pending.session_total)


class TestACCSessionResetHook(ACCConnectorTestBase):
    def test_session_reset_clears_end_of_race_counters(self):
        self.connector._last_player_completed_laps = 12
        self.connector._player_laps_at_checkered = 11

        self.connector.reset_session_state()

        self.assertIsNone(self.connector._last_player_completed_laps)
        self.assertIsNone(self.connector._player_laps_at_checkered)


class TestACCPlayerDisplayName(ACCConnectorTestBase):
    def test_display_name_from_full_identity(self):
        static = SimpleNamespace(playerName="Max", playerSurname="Power", playerNick="MPO")
        self.assertEqual(self.connector._player_display_name(static), "Max Power")

    def test_display_name_falls_back_to_nick(self):
        static = SimpleNamespace(playerName="", playerSurname="", playerNick="MPO")
        self.assertEqual(self.connector._player_display_name(static), "MPO")

    def test_display_name_missing_identity_raises(self):
        static = SimpleNamespace(playerName=" ", playerSurname="", playerNick="")
        with self.assertRaises(ValueError):
            self.connector._player_display_name(static)


class TestHighLevelRegistration(unittest.TestCase):
    def _listener(self, status):
        low_level = MagicMock()
        low_level.status = status
        low_level.last_socket_error_monotonic = None
        return UDPHighLevelListener(low_level)

    def test_an_unanswered_registration_is_sent_again(self):
        listener = self._listener(UDPLowLevelListener.STATUS_CONNECTING)
        listener._tend_registration()
        listener.listener.reconnect.assert_called_once()

    def test_a_stalled_stream_keeps_the_registration(self):
        # A stall of this machine or of ACC's broadcast is a pause, not a lost connection.
        listener = self._listener(UDPLowLevelListener.STATUS_CONNECTED)
        listener._last_realtime_event_monotonic = time.perf_counter() - 60.0
        listener._tend_registration()
        listener.listener.reconnect.assert_not_called()
        self.assertEqual(listener._evaluate_game_status(), (GameStatus.PAUSED, "realtime_update_stalled"))


class TestLowLevelSendSkip(unittest.TestCase):
    def _make_listener(self):
        return UDPLowLevelListener.get_instance(
            host="127.0.0.1",
            port=9000,
            display_name="test_listener",
            connection_password="asd",
        )

    def test_send_skipped_while_disconnected(self):
        listener = self._make_listener()
        listener._socket = MagicMock()
        listener._status = UDPLowLevelListener.STATUS_DISCONNECTED
        listener._connection_id = None

        self.assertFalse(listener.request_entry_list())
        listener._socket.sendto.assert_not_called()

    def test_send_skipped_without_connection_id(self):
        listener = self._make_listener()
        listener._socket = MagicMock()
        listener._status = UDPLowLevelListener.STATUS_CONNECTED
        listener._connection_id = None

        self.assertFalse(listener.request_track_data())
        listener._socket.sendto.assert_not_called()

    def test_send_when_connected(self):
        listener = self._make_listener()
        listener._socket = MagicMock()
        listener._status = UDPLowLevelListener.STATUS_CONNECTED
        listener._connection_id = 7

        self.assertTrue(listener.request_entry_list())
        listener._socket.sendto.assert_called_once()


if __name__ == '__main__':
    unittest.main()


class TestACCLifecycleStages(ACCConnectorTestBase):
    """ACC's pre-session ordinal ladder must produce distinct lifecycle stages;
    the status is a watched field, so a stale countdown flag cannot survive the
    green flag."""

    def _ready_connector(self):
        self.connector._track_data = TrackData(
            connection_id=1,
            track_name="Monza",
            track_id=1,
            track_meters=5790,
            camera_sets={},
            hud_pages=[],
        )
        self.connector._game_state = GameState.LOADED
        return self.connector

    def _drive(self, phase, session_type=10):
        connector = self._ready_connector()
        with patch.object(connector, '_maybe_create_telemetry_receiver'):
            connector._handle_realtime_update(
                _make_realtime_update(session_type=session_type, phase=phase)
            )
        return connector._pending_session

    def test_pre_session_ordinals_produce_a_pre_stage(self):
        session = self._drive(phase=4)
        self.assertEqual(session.status, SessionStatus.PRE_RACE)

    def test_green_flag_changes_the_status(self):
        pre = self._drive(phase=4)
        self.assertEqual(pre.status, SessionStatus.PRE_RACE)
        running = self._drive(phase=5)
        self.assertEqual(running.status, SessionStatus.RACE)

    def test_session_over_is_a_live_checkered_stage(self):
        """SessionOver is a live checkered stage, not a terminal one: the overlay
        stays up so the player's run to the flag is still tracked."""
        self._drive(phase=5)
        session = self._drive(phase=6)
        self.assertEqual(session.status, SessionStatus.RACE_CHECKERED)
        self.assertTrue(session.status.is_live)

    def test_pause_holds_the_stage_and_moves_only_the_flag(self):
        """A paused race is still a race: the pause moves the flag only and leaves
        the lifecycle stage standing, so the connector keeps reporting whether
        it is pre-race, racing or post-flag."""
        connector = self._ready_connector()
        connector._last_game_info = MagicMock(status=GameStatus.PAUSED)
        update = _make_realtime_update(session_type=10, phase=5)

        observation = connector._build_observation(update, "acc_1_0_10")

        # run_state=None means "this frame carries no lifecycle information,
        # hold the current stage" — never "I could not decide".
        self.assertIsNone(observation.run_state)
        self.assertEqual(observation.flag, SessionFlag.PAUSED)

        # And the lifecycle duly holds it: establish the running stage from an
        # unpaused frame, then pause and confirm the stage survives.
        connector._last_game_info = MagicMock(status=GameStatus.ACTIVE)
        running = connector._lifecycle.observe(
            connector._build_observation(update, "acc_1_0_10")
        )
        self.assertEqual(running.status, SessionStatus.RACE)
        held = connector._lifecycle.observe(observation)
        self.assertEqual(held.status, SessionStatus.RACE)
