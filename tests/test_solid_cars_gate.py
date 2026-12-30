# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

import unittest
from unittest.mock import MagicMock

import test_more_coaches
from coaching.awareness_manager import AwarenessCoach
from coaching.coach_base import ICoachBase
from coaching.solid_cars_gate import SolidCarsGate
from models.session import TelemetrySession


def _session(*, cars_collide: bool) -> MagicMock:
    session = MagicMock(spec=TelemetrySession)
    session.track_length_meters = 4000.0
    session.cars_collide = cars_collide
    return session


class TestSolidCarsGate(unittest.TestCase):
    """What a coach hears about the cars on track reaches it only where they can touch."""

    def setUp(self):
        self.member = MagicMock(spec=ICoachBase)
        self.gate = SolidCarsGate([self.member])
        self.track = MagicMock()
        self.player = MagicMock()
        self.drivers = MagicMock()

    def test_the_cars_on_track_reach_the_members_where_cars_collide(self):
        session = _session(cars_collide=True)

        self.gate.on_player_telemetry_update(self.track, self.player, self.drivers, session)
        self.gate.before_graphic_update(self.track, MagicMock(), self.drivers, self.player, None, None, session)
        self.gate.on_sector_change(self.track, MagicMock(), self.player, self.drivers, session)
        self.gate.on_player_lap_completed(self.track, MagicMock(), self.player, self.drivers, MagicMock(), session)

        self.member.on_player_telemetry_update.assert_called_once()
        self.member.before_graphic_update.assert_called_once()
        self.member.on_sector_change.assert_called_once()
        self.member.on_player_lap_completed.assert_called_once()

    def test_the_cars_on_track_are_held_back_in_a_ghost_session(self):
        session = _session(cars_collide=False)

        self.gate.on_player_telemetry_update(self.track, self.player, self.drivers, session)
        self.gate.before_graphic_update(self.track, MagicMock(), self.drivers, self.player, None, None, session)
        self.gate.on_sector_change(self.track, MagicMock(), self.player, self.drivers, session)
        self.gate.on_player_lap_completed(self.track, MagicMock(), self.player, self.drivers, MagicMock(), session)

        self.member.on_player_telemetry_update.assert_not_called()
        self.member.before_graphic_update.assert_not_called()
        self.member.on_sector_change.assert_not_called()
        self.member.on_player_lap_completed.assert_not_called()

    def test_the_session_itself_reaches_the_members_in_a_ghost_session(self):
        session = _session(cars_collide=False)

        self.gate.on_session_change(session, self.track, "new")
        self.gate.on_session_update(session, self.track, "status")
        self.gate.on_weather_change(1, 1, session)
        self.gate.on_tyre_changed(MagicMock(), session)
        self.gate.on_pit_entry(session, self.track, self.player, False)
        self.gate.on_pit_exit(session, self.track, self.player)
        self.gate.on_session_end(session, self.track)

        self.member.on_session_change.assert_called_once()
        self.member.on_session_update.assert_called_once()
        self.member.on_weather_change.assert_called_once()
        self.member.on_tyre_changed.assert_called_once()
        self.member.on_pit_entry.assert_called_once()
        self.member.on_pit_exit.assert_called_once()
        self.member.on_session_end.assert_called_once()


class TestSpotterBehindTheGate(unittest.TestCase):
    """The spotter's call for a car alongside, through the gate it is composed behind."""

    def _spoken(self, *, cars_collide: bool) -> list:
        voice = MagicMock()
        gate = SolidCarsGate([AwarenessCoach(voice=voice)])
        player = test_more_coaches.TestSpotterSides._car("player", True, 0.0)
        other = test_more_coaches.TestSpotterSides._car("other", False, 2.0)
        drivers = MagicMock()
        drivers.player_has_reached_timed_track.return_value = True
        drivers.get_within_distance.return_value = [other]

        gate.on_player_telemetry_update(MagicMock(), player, drivers, _session(cars_collide=cars_collide))

        return [call.args[0] for call in voice.alert.call_args_list]

    def test_it_calls_the_car_alongside_where_cars_collide(self):
        self.assertIn("Car right.", self._spoken(cars_collide=True))

    def test_it_is_silent_in_a_ghost_session(self):
        self.assertEqual(self._spoken(cars_collide=False), [])
