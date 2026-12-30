# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""BeamNGConnector: the traps the streams do not signal for themselves,
handled inside the connector so nothing downstream has to know about them."""

import math
import struct
import unittest
from unittest.mock import MagicMock

from game_monitor.connectors.beamng import car_packet
from game_monitor.connectors.beamng.beamng_connector import BeamNGConnector
from models.telemetry.car_axes import angle_off_nose
from utils.constants import STANDARD_GRAVITY_MS2
from voice.voice_client import VoiceClient


def _car(**overrides):
    """A decoded car packet facing +x, with everything else zeroed but the named fields."""
    car = car_packet.decode_car(bytes(car_packet.CAR_PACKET_BYTES))
    car["magic"] = "SWT1"
    car["dirX"] = 1.0
    car.update(overrides)
    return car


def _session(**overrides):
    session = {
        "type": "session",
        "sid": 5,
        "racing": True,
        "paused": False,
        "trackLengthM": 3298.6,
        "level": "hirochi_raceway",
        "layoutKey": "deadbeef",
        "missionId": "hirochi_raceway/timeTrial/005-longcourse",
        "lapCount": 20,
        "raceTime": 120.0,
        "playerVehId": 23691,
        "vehicles": [
            {"id": 23691, "isPlayer": True, "jbeam": "etkc",
             "model": "K-Series", "config": "GT-IV (DCT)", "name": "thePlayer"}
        ],
        "env": {"temperatureC": 15},
    }
    session.update(overrides)
    return session


def _frame(**overrides):
    frame = {
        "id": 23691, "player": True, "lap": 1, "s": 1228.4, "prog": 0.372,
        "lapT": 42.0, "invalid": False, "onRoad": True, "place": 1,
        "pos": [10.0, 20.0, 30.0], "vel": [1.0, 2.0, 3.0],
    }
    frame.update(overrides)
    return frame


class BeamNGConnectorTest(unittest.TestCase):
    def setUp(self):
        self.connector = BeamNGConnector(voice_client=MagicMock(spec=VoiceClient))
        self.connector._streams.open = MagicMock()
        self.connector._streams.drain = MagicMock()
        self.connector.ingest_telemetry_frame = MagicMock()
        self.connector.emit_session = MagicMock()
        self.connector.emit_weather = MagicMock()
        self.connector._maybe_create_telemetry_receiver = MagicMock()

    def _arrange(self, session=None, frame=None, car=None, previous_car=None):
        streams = self.connector._streams
        streams.session = _session() if session is None else session
        # frames is a per-vehicle queue; latest_frame is what survives a drain.
        pending = _frame() if frame is None else frame
        streams.player_frames.clear()
        streams.player_frames.append(pending)
        streams.latest_frame = {23691: pending}
        car = _car() if car is None else car
        # A running stream: the vehicle's previous car packet has been seen.
        self.connector._rotation.observe(previous_car or {**car, "timeMs": car["timeMs"] - 16})
        streams.cars = {23691: car}

    def test_a_normal_frame_is_ingested(self):
        self._arrange()
        self.connector.update_state()
        self.connector.ingest_telemetry_frame.assert_called_once()
        player = self.connector.ingest_telemetry_frame.call_args.args[0]
        self.assertEqual(player.lap_distance_meters, 1228.4)
        self.assertEqual(len(player.wheels), 4)

    def test_the_world_is_rotated_into_the_shared_frame_not_mirrored(self):
        # BeamNG is right-handed with z up; the shared frame is right-handed with y up.
        self._arrange(frame=_frame(pos=[10.0, 20.0, 30.0], vel=[1.0, 2.0, 3.0]), car=_car(dirX=0.6, dirY=0.8))
        self.connector.update_state()
        player = self.connector.ingest_telemetry_frame.call_args.args[0]
        self.assertEqual((player.position_x, player.position_y, player.position_z), (10.0, 30.0, -20.0))
        self.assertEqual((player.velocity_x, player.velocity_y, player.velocity_z), (1.0, 3.0, -2.0))
        self.assertAlmostEqual(player.heading_x, 0.6)
        self.assertAlmostEqual(player.heading_z, -0.8)

    def test_a_left_turn_in_beamng_reads_left(self):
        # From +x towards +y is anticlockwise seen from BeamNG's +z: a left turn.
        headings = []
        for yaw in (0.0, 0.1):
            self._arrange(car=_car(dirX=math.cos(yaw), dirY=math.sin(yaw)))
            self.connector.update_state()
            player = self.connector.ingest_telemetry_frame.call_args.args[0]
            headings.append((player.heading_x, player.heading_z))
        (x0, z0), (x1, z1) = headings
        self.assertAlmostEqual(angle_off_nose(x0, z0, x1, z1), 0.1, places=6)

    def test_the_turn_rate_is_timed_on_the_car_packets_own_clock(self):
        # 0.02 rad towards +y, BeamNG's left, over 20 ms of the vehicle's clock.
        self._arrange(
            previous_car=_car(dirX=1.0, timeMs=1000),
            car=_car(dirX=math.cos(0.02), dirY=math.sin(0.02), timeMs=1020),
        )
        self.connector.update_state()
        player = self.connector.ingest_telemetry_frame.call_args.args[0]
        self.assertAlmostEqual(player.yaw_rate_rad_s, 1.0, places=6)

    def test_the_nose_rising_reads_as_positive_pitch_on_the_same_clock(self):
        # 0.02 rad towards BeamNG's +z, up, over 20 ms of the vehicle's clock.
        self._arrange(
            previous_car=_car(dirX=1.0, timeMs=1000),
            car=_car(dirX=math.cos(0.02), dirZ=math.sin(0.02), timeMs=1020),
        )
        self.connector.update_state()
        player = self.connector.ingest_telemetry_frame.call_args.args[0]
        self.assertAlmostEqual(player.pitch_rate_rad_s, 1.0, places=6)
        self.assertAlmostEqual(player.yaw_rate_rad_s, 0.0, places=6)

    def test_a_nose_pointing_up_reads_as_positive_pitch(self):
        # 0.05 rad towards BeamNG's +z, up.
        self._arrange(previous_car=_car(dirX=1.0, timeMs=1000), car=_car(dirX=math.cos(0.05), dirZ=math.sin(0.05), timeMs=1020))
        self.connector.update_state()
        player = self.connector.ingest_telemetry_frame.call_args.args[0]
        self.assertAlmostEqual(player.pitch_rad, 0.05, places=6)

    def test_a_vehicles_first_car_packet_holds_its_frames_back(self):
        streams = self.connector._streams
        streams.session = _session()
        streams.player_frames.append(_frame())
        streams.latest_frame = {23691: _frame()}
        streams.cars = {23691: _car(dirX=1.0, timeMs=1000)}
        self.connector.update_state()
        self.connector.ingest_telemetry_frame.assert_not_called()

        streams.cars = {23691: _car(dirX=1.0, timeMs=1016)}
        self.connector.update_state()
        self.connector.ingest_telemetry_frame.assert_called_once()

    def test_freeroam_yields_no_position_rather_than_zero(self):
        # The extension attaches on onRaceStarted, so freeroam has no frames and
        # no track length. Ingesting anything would invent a position at 0 m.
        self._arrange(session=_session(racing=False, trackLengthM=None))
        self.connector.update_state()
        self.connector.ingest_telemetry_frame.assert_not_called()

    def test_a_paused_game_is_not_ingested(self):
        # Both streams keep full rate while paused and `racing` stays true, so
        # without the flag the standing time lands in the lap.
        self._arrange(session=_session(paused=True))
        self.connector.update_state()
        self.connector.ingest_telemetry_frame.assert_not_called()

    def test_a_live_race_asks_for_the_overlay(self):
        # BeamNG has no pit lane to hide the overlay behind, so the connector
        # has to say so itself — the field defaults to hidden, and a session
        # emitted from a live race that left it unset would show no delta
        # graph at all.
        self._arrange()
        self.connector.update_state()
        self.assertTrue(self.connector.emit_session.call_args.args[0].show_overlay)

    def test_beamng_cars_are_always_solid(self):
        self._arrange()
        self.connector.update_state()
        self.assertTrue(self.connector.emit_session.call_args.args[0].cars_collide)

    def test_a_session_is_not_even_emitted_without_a_race(self):
        # The other half of the overlay answer: every state where a lap delta
        # means nothing leaves before the session is built, so there is no
        # stale "show it" verdict left standing behind the driver's back.
        self._arrange(session=_session(racing=False, trackLengthM=None))
        self.connector.update_state()
        self.connector.emit_session.assert_not_called()

    def test_off_road_reports_track_limits_since_invalid_never_fires(self):
        self._arrange(frame=_frame(onRoad=False, invalid=False))
        self.connector.update_state()
        player = self.connector.ingest_telemetry_frame.call_args.args[0]
        self.assertTrue(player.out_track_limit)
        self.assertTrue(player.is_valid_lap)

    def test_whole_numbers_spelled_as_floats_arrive_as_ints(self):
        # Lua has one number type, so the JSON may carry a rank or a lap as 3.0.
        self._arrange(frame=_frame(place=3.0, lap=2.0))
        self.connector.update_state()
        player = self.connector.ingest_telemetry_frame.call_args.args[0]
        self.assertIs(type(player.race_position), int)
        self.assertEqual(player.race_position, 3)
        self.assertIs(type(player.lap_number), int)
        self.assertEqual(player.lap_number, 2)

    def test_an_unplaced_car_has_no_race_position(self):
        frame = _frame()
        del frame["place"]
        self._arrange(frame=frame)
        self.connector.update_state()
        self.assertIsNone(self.connector.ingest_telemetry_frame.call_args.args[0].race_position)

    def test_a_fractional_rank_is_loud(self):
        self._arrange(frame=_frame(place=2.5))
        with self.assertRaises(ValueError):
            self.connector.update_state()

    def test_layout_separates_sessions_on_one_map(self):
        # Hotlapping routes are drawn by the driver and all report the same
        # track name, so only the checkpoint hash tells them apart.
        self._arrange()
        self.connector.update_state()
        first = self.connector.emit_session.call_args.args[0].session_id

        self._arrange(session=_session(layoutKey="0badcafe", missionId=None))
        self.connector.update_state()
        second = self.connector.emit_session.call_args.args[0].session_id
        self.assertNotEqual(first, second)

    def test_the_same_layout_keeps_one_session_id(self):
        self._arrange()
        self.connector.update_state()
        first = self.connector.emit_session.call_args.args[0].session_id
        self.connector.update_state()
        self.assertEqual(self.connector.emit_session.call_args.args[0].session_id, first)

    def test_a_backlog_of_frames_is_ingested_in_order_not_collapsed(self):
        # A tick that overruns queues several frames. Keeping only the newest
        # drops the ones behind it, and consecutive drops read downstream as
        # missing segments, which fails the lap's coverage gate.
        backlog = [_frame(s=10.0), _frame(s=20.0), _frame(s=30.0)]
        self._arrange()
        self.connector._streams.player_frames.clear()
        self.connector._streams.player_frames.extend(backlog)
        self.connector._streams.latest_frame = {23691: backlog[-1]}

        self.connector.update_state()
        ingested = [c.args[0].lap_distance_meters
                    for c in self.connector.ingest_telemetry_frame.call_args_list]
        self.assertEqual(ingested, [10.0, 20.0, 30.0])

    def test_a_drained_queue_still_ingests_the_retained_frame(self):
        # Frames arrive at 30 Hz against a 60 Hz poll, so most ticks have an
        # empty queue; those must still report the car's current position.
        self._arrange()
        self.connector._streams.player_frames.clear()
        self.connector.update_state()
        self.connector.ingest_telemetry_frame.assert_called_once()

    def test_the_player_backlog_is_bounded(self):
        # An unbounded queue is worse than dropping frames: a connector that
        # falls behind would grow it forever with no way back.
        from game_monitor.connectors.beamng.beamng_connector import (
            MAX_QUEUED_PLAYER_FRAMES,
            BeamNGStreams,
        )

        streams = BeamNGStreams()
        for i in range(MAX_QUEUED_PLAYER_FRAMES * 3):
            streams.player_frames.append(_frame(s=float(i)))
        self.assertEqual(len(streams.player_frames), MAX_QUEUED_PLAYER_FRAMES)
        # The newest survive; falling behind loses history, never the present.
        self.assertEqual(streams.player_frames[-1]["s"], float(MAX_QUEUED_PLAYER_FRAMES * 3 - 1))

    def test_only_the_player_is_queued(self):
        # Other cars are never consumed, so queueing them would leak.
        streams = self.connector._streams
        streams.session = _session()
        streams.player_frames.clear()
        packet = {"type": "frame", "frames": [_frame(), _frame(id=999)]}
        streams.absorb(packet)
        self.assertEqual(len(streams.player_frames), 1)
        self.assertIn(999, streams.latest_frame)

    def test_going_idle_drops_the_queue_instead_of_hoarding_it(self):
        # Frames keep arriving while paused or respawning, and none of them will
        # be ingested; holding them fills the backlog and reports the connector
        # as behind when it is merely idle.
        self._arrange(session=_session(paused=True))
        self.connector._streams.player_frames.extend([_frame(), _frame(), _frame()])
        self.connector.update_state()
        self.assertEqual(len(self.connector._streams.player_frames), 0)
        self.connector.ingest_telemetry_frame.assert_not_called()

    def test_sid_churn_does_not_mint_a_second_session(self):
        # The mod re-keys sid whenever the race object is rebuilt, more than
        # once per restart; the session must not be keyed on it.
        self._arrange()
        self.connector.update_state()
        first = self.connector.emit_session.call_args.args[0].session_id

        self._arrange(session=_session(sid=9))
        self.connector.update_state()
        self.assertEqual(self.connector.emit_session.call_args.args[0].session_id, first)

    def test_exiting_a_race_takes_the_overlay_down(self):
        # BeamNG has no pit lane, so the overlay's own on-track test cannot work
        # this out: the connector has to say so.
        self._arrange()
        self.connector.update_state()
        self.assertTrue(self.connector.emit_session.call_args.args[0].show_overlay)

        # Exiting leaves the mod still reporting the last track length.
        self._arrange(session=_session(racing=False))
        self.connector.update_state()
        last = self.connector.emit_session.call_args.args[0]
        self.assertFalse(last.show_overlay)
        self.assertEqual(last.session_id, self.connector._session_uuid)

    def test_pausing_takes_the_overlay_down_too(self):
        self._arrange()
        self.connector.update_state()
        self._arrange(session=_session(paused=True))
        self.connector.update_state()
        self.assertFalse(self.connector.emit_session.call_args.args[0].show_overlay)

    def test_nothing_is_published_before_a_session_exists(self):
        # Freeroam from cold: no session was ever emitted, so there is no
        # overlay to take down and no session to invent.
        self._arrange(session=_session(racing=False, trackLengthM=None))
        self.connector.update_state()
        self.connector.emit_session.assert_not_called()

    def test_a_mismatched_struct_is_loud_rather_than_a_dead_stream(self):
        streams = self.connector._streams
        streams.drain = BeamNGConnector.__init__.__globals__["BeamNGStreams"].drain
        sock = MagicMock()
        sock.recvfrom.side_effect = [(bytes(236), None), BlockingIOError()]
        streams._session_sock = None
        streams._car_sock = sock
        with self.assertRaises(ValueError) as caught:
            streams.drain(streams)
        self.assertIn("does not match this build", str(caught.exception))

    def test_slip_is_derived_from_velocity_not_passed_through(self):
        # BeamNG reports slip VELOCITIES; slip_ratio is dimensionless and
        # slip_angle is radians, so both need the patch's ground speed.
        car = _car(wheelSpeed=[40.0] * 4, slip=[-4.0] * 4, slipVelLat=[0.0] * 4)
        ratio, angle = car_packet.slip_ratio_and_angle(car, 0)
        self.assertAlmostEqual(ratio, -0.1)
        self.assertAlmostEqual(angle, 0.0)

    def test_slip_is_zero_when_the_patch_is_barely_moving(self):
        car = _car(wheelSpeed=[0.0] * 4, slip=[-4.0] * 4, slipVelLat=[2.0] * 4)
        self.assertEqual(car_packet.slip_ratio_and_angle(car, 0), (0.0, 0.0))

    def test_acceleration_is_read_in_the_car_frame(self):
        # The mod sends +accX to the car's right, +accY forward and +accZ up.
        self._arrange(car=_car(accX=-STANDARD_GRAVITY_MS2, accY=STANDARD_GRAVITY_MS2 / 2.0, accZ=STANDARD_GRAVITY_MS2 / 4.0))
        self.connector.update_state()
        player = self.connector.ingest_telemetry_frame.call_args.args[0]
        self.assertAlmostEqual(player.lateral_g, 1.0)
        self.assertAlmostEqual(player.longitudinal_g, 0.5)
        self.assertAlmostEqual(player.vertical_g, 0.25)

    def test_wheels_carry_where_they_point(self):
        # Toe-in on both fronts: the left wheel points right, the right wheel left.
        self._arrange(car=_car(toe=[1.0, 1.0, 0.0, 0.0]))
        self.connector.update_state()
        wheels = self.connector.ingest_telemetry_frame.call_args.args[0].wheels
        self.assertAlmostEqual(wheels[0].steer_angle_rad, -math.radians(1.0))
        self.assertAlmostEqual(wheels[1].steer_angle_rad, math.radians(1.0))
        self.assertEqual(wheels[2].steer_angle_rad, 0.0)

    def test_each_wheel_carries_its_tyre_load(self):
        self._arrange(car=_car(load=[3100.0, 3200.0, 3900.0, 4000.0]))
        self.connector.update_state()
        wheels = self.connector.ingest_telemetry_frame.call_args.args[0].wheels
        self.assertEqual([wheel.load_n for wheel in wheels], [3100.0, 3200.0, 3900.0, 4000.0])

    def test_tyre_measurement_is_a_flag_not_a_value(self):
        # A real tyre passing through the default temperature is
        # indistinguishable from a defaulted one.
        self.assertFalse(BeamNGConnector.tyre_data_is_measured(_car(flags=0)))
        self.assertTrue(
            BeamNGConnector.tyre_data_is_measured(_car(flags=car_packet.SW_TYRE_MEASURED))
        )


if __name__ == "__main__":
    unittest.main()
