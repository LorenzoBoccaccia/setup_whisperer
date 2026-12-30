# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

import unittest
from unittest.mock import MagicMock, patch
from uuid import uuid4
from coaching.awareness_manager import AwarenessCoach
from coaching.rejoin_helper import RejoinHelper, RejoinState
from models.session import TelemetrySession
from models.telemetry import PlayerTelemetry, DriverTelemetry
from models.track import SegmentedTrack, SegmentedLap, SegmentSample
from game_monitor.tracking.driver_registry import DriverRegistry
from coaching.coach_base import CoachLapSnapshot

class TestAwarenessCoach(unittest.TestCase):
    def setUp(self):
        self.mock_voice = MagicMock()
        self.coach = AwarenessCoach(voice=self.mock_voice)

    def test_yellow_flag_alert(self):
        track_info = MagicMock(spec=SegmentedTrack)
        laps = MagicMock(spec=CoachLapSnapshot)

        player = MagicMock(spec=PlayerTelemetry)
        player.driver_id = "p1"
        player.lap_distance_meters = 1000.0

        opponent = MagicMock(spec=DriverTelemetry)
        opponent.driver_id = "op1"
        opponent.lap_distance_meters = 1100.0
        opponent.speed_kph = 0.0
        opponent.is_in_pit = False
        opponent.is_player = False

        drivers = MagicMock(spec=DriverRegistry)
        drivers.values.return_value = [player, opponent]
        drivers.get_driver_segment.side_effect = lambda x: 10 if x == "p1" else 11

        current_session = MagicMock(spec=TelemetrySession)

        self.coach.before_graphic_update(track_info, laps, drivers, player, None, None, current_session)

class TestSpotterSides(unittest.TestCase):
    """A car alongside is called on the side the driver sees it.

    Heading +x in the connectors' frame, +z is the driver's right.
    """

    @staticmethod
    def _car(driver_id: str, is_player: bool, z: float) -> DriverTelemetry:
        fields = dict(
            driver_id=driver_id,
            is_player=is_player,
            car_name="GT3",
            class_uuid=uuid4(),
            class_label="GT3",
            position_x=0.0,
            position_y=0.0,
            position_z=z,
            speed_kph=72.0,
            lap_progress=0.1,
            lap_distance_meters=500.0,
            lap_number=2,
            is_valid_lap=True,
            is_in_pit=False,
            time_from_lap_start_ms=10_000.0,
            session_time_s=100.0,
            velocity_x=20.0,
            velocity_y=0.0,
            velocity_z=0.0,
            wheel_compounds=[],
        )
        if is_player:
            return PlayerTelemetry(ride_height_front_mm=50.0, ride_height_rear_mm=60.0, **fields)
        return DriverTelemetry(**fields)

    def _call(self, other_z: float) -> str:
        voice = MagicMock()
        coach = AwarenessCoach(voice=voice)
        session = MagicMock(spec=TelemetrySession)
        session.track_length_meters = 4000.0
        coach.side_warning([self._car("other", False, other_z)], self._car("player", True, 0.0), session)
        return voice.alert.call_args[0][0]

    def test_a_car_on_the_right(self):
        self.assertEqual(self._call(2.0), "Car right.")

    def test_a_car_on_the_left(self):
        self.assertEqual(self._call(-2.0), "Car left.")


class TestRejoinStateMachine(unittest.TestCase):
    """The rejoin machine: ROLLING -> CRASHED -> HOLD -> GO, returning to ROLLING once the speed is back."""

    def _opponent(self, lap_distance_meters: float, speed_kph: float) -> MagicMock:
        opp = MagicMock(spec=DriverTelemetry)
        opp.is_player = False
        opp.lap_distance_meters = lap_distance_meters
        opp.speed_kph = speed_kph
        return opp

    def _behind_by_seconds(self, seconds: float) -> MagicMock:
        """A car 20 m/s behind the player, arriving in `seconds`."""
        speed_kph = 72.0
        return self._opponent(500.0 - seconds * (speed_kph / 3.6), speed_kph)

    def setUp(self):
        self.coach = RejoinHelper(voice_client=MagicMock())

        self.track_info = MagicMock(spec=SegmentedTrack)
        self.track_info.layoutLength = 1000.0
        ref_lap = MagicMock(spec=SegmentedLap)
        self.track_info.reference_lap = ref_lap

        # Track points along +x, so a car with heading (1, 0) is aligned.
        segment = MagicMock(spec=SegmentSample)
        segment.speed = 100.0
        segment.position.x = 0.0
        segment.position.z = 0.0
        next_segment = MagicMock(spec=SegmentSample)
        next_segment.position.x = 1.0
        next_segment.position.z = 0.0
        segment.next_segment = next_segment
        ref_lap.get_segment.return_value = segment

        self.player = MagicMock(spec=PlayerTelemetry)
        self.player.speed_kph = 0.0        # stopped -> off the pace (ref 100)
        self.player.velocity_x = 0.0
        self.player.velocity_z = 0.0
        self.player.lap_distance_meters = 500.0
        self.player.lap_number = 2
        self.player.is_in_pit = False
        self.player.is_valid_lap = True
        self.player.session_time_s = 100.0
        self.player.heading_x = 0.0        # facing across the track -> crashed
        self.player.heading_z = 1.0

        self.drivers = MagicMock(spec=DriverRegistry)
        self.drivers.values.return_value = []
        self.session = MagicMock(spec=TelemetrySession)

    def _tick(self, opponents=None, speed_kph=None, heading=None):
        """Advance one monitor tick (the machine only re-evaluates once a
        second), then return the state it settled in."""
        if opponents is not None:
            self.drivers.values.return_value = opponents
        if speed_kph is not None:
            self.player.speed_kph = speed_kph
        if heading is not None:
            self.player.heading_x, self.player.heading_z = heading
        self.player.session_time_s += 1.0
        self.coach.on_player_telemetry_update(
            self.track_info, self.player, self.drivers, self.session
        )
        return self.coach.state

    def _spoken(self):
        return [str(call.args[0]) for call in self.coach.voice.speak.call_args_list]

    def test_slow_but_aligned_is_not_a_crash(self):
        # Off the pace with the nose straight: a bad lap, not a rejoin.
        state = self._tick(opponents=[self._behind_by_seconds(1.0)], heading=(1.0, 0.0))
        self.assertIs(state, RejoinState.ROLLING)
        self.assertEqual(self._spoken(), [])

    def test_crash_with_empty_track_says_nothing(self):
        # The anti-spam case: crashed, nobody behind, so no "Go go go!".
        state = self._tick(opponents=[])
        self.assertIs(state, RejoinState.CRASHED)
        self.assertEqual(self._spoken(), [])

    def test_go_only_ever_follows_a_hold(self):
        self.assertIs(self._tick(opponents=[]), RejoinState.CRASHED)
        self.assertIs(self._tick(opponents=[self._behind_by_seconds(1.0)]), RejoinState.HOLD)
        self.assertIs(self._tick(opponents=[]), RejoinState.GO)
        self.assertEqual(self._spoken(), [RejoinHelper.HOLD_MESSAGE, RejoinHelper.GO_MESSAGE])

    def test_hold_holds_while_the_car_is_inside_the_window(self):
        self._tick(opponents=[self._behind_by_seconds(1.0)])
        # Still 3s away: inside the 4s window, so no release yet.
        self.assertIs(self._tick(opponents=[self._behind_by_seconds(3.0)]), RejoinState.HOLD)
        # Now 5s away: the window is open.
        self.assertIs(self._tick(opponents=[self._behind_by_seconds(5.0)]), RejoinState.GO)
        self.assertEqual(self._spoken(), [RejoinHelper.HOLD_MESSAGE, RejoinHelper.GO_MESSAGE])

    def test_stationary_car_behind_is_not_a_threat(self):
        # A stopped car 10m back is not closing the gap, so it never triggers a
        # hold -- and without a hold there is nothing to release.
        self.assertIs(self._tick(opponents=[self._opponent(490.0, 0.0)]), RejoinState.CRASHED)
        self.assertEqual(self._spoken(), [])

    def test_missing_heading_counts_as_crashed(self):
        # Pre-heading telemetry: assume the worst rather than miss the rejoin.
        self.player.heading_x = None
        self.player.heading_z = None
        self.assertIs(self._tick(opponents=[]), RejoinState.CRASHED)

    def test_slow_launch_with_new_traffic_goes_back_to_hold(self):
        self._tick(opponents=[self._behind_by_seconds(1.0)])
        self._tick(opponents=[])
        # The driver never actually moved and another car is 2s away.
        self.assertIs(self._tick(opponents=[self._behind_by_seconds(2.0)]), RejoinState.HOLD)
        self.assertEqual(
            self._spoken(),
            [RejoinHelper.HOLD_MESSAGE, RejoinHelper.GO_MESSAGE, RejoinHelper.REHOLD_MESSAGE],
        )

    def test_rehold_uses_a_tighter_window_than_the_release(self):
        self._tick(opponents=[self._behind_by_seconds(1.0)])
        self._tick(opponents=[])
        # 3.5s away: outside the 3s re-hold window, so the driver is left to go.
        self.assertIs(self._tick(opponents=[self._behind_by_seconds(3.5)]), RejoinState.GO)
        self.assertEqual(self._spoken(), [RejoinHelper.HOLD_MESSAGE, RejoinHelper.GO_MESSAGE])

    def test_back_at_speed_returns_to_the_initial_state(self):
        self._tick(opponents=[self._behind_by_seconds(1.0)])
        self._tick(opponents=[])
        # Reference is 100 kph and the threshold 35: 80 kph is back on the pace.
        self.assertIs(self._tick(speed_kph=80.0), RejoinState.ROLLING)
        # Rolling again, so a car right behind is the awareness coach's problem.
        self.assertIs(self._tick(opponents=[self._behind_by_seconds(1.0)]), RejoinState.ROLLING)
        self.assertEqual(self._spoken(), [RejoinHelper.HOLD_MESSAGE, RejoinHelper.GO_MESSAGE])

    def test_a_second_crash_can_hold_again(self):
        self._tick(opponents=[self._behind_by_seconds(1.0)])
        self._tick(opponents=[])
        self._tick(speed_kph=80.0)
        self.player.speed_kph = 0.0
        self.assertIs(self._tick(opponents=[]), RejoinState.CRASHED)
        self.assertIs(self._tick(opponents=[self._behind_by_seconds(1.0)]), RejoinState.HOLD)
        self.assertEqual(
            self._spoken(),
            [RejoinHelper.HOLD_MESSAGE, RejoinHelper.GO_MESSAGE, RejoinHelper.HOLD_MESSAGE],
        )

    def test_pit_entry_disarms_the_machine(self):
        self._tick(opponents=[self._behind_by_seconds(1.0)])
        self.coach.on_pit_entry(self.session, self.track_info, self.player, False)
        self.assertIs(self.coach.state, RejoinState.ROLLING)

    def test_state_is_evaluated_at_most_once_a_second(self):
        self._tick(opponents=[self._behind_by_seconds(1.0)])
        # Same second, traffic gone: too soon to release.
        self.drivers.values.return_value = []
        self.coach.on_player_telemetry_update(
            self.track_info, self.player, self.drivers, self.session
        )
        self.assertIs(self.coach.state, RejoinState.HOLD)


if __name__ == '__main__':
    unittest.main()
