# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

import unittest
from unittest.mock import MagicMock
from uuid import uuid4

from game_monitor.tracking.session_state_manager import SessionStateManager
from models.core import GameState
from models.session import RaceType, SessionFlag, SessionStatus, SessionType, TelemetrySession


def _session(**overrides) -> TelemetrySession:
    fields = dict(
        session_id=uuid4(),
        simulator_name="Le Mans Ultimate",
        track_name="Le Mans",
        track_length_meters=13626.0,
        status=SessionStatus.RACE,
        flag=SessionFlag.GREEN,
        session_time_seconds=10.0,
        track_wetness_bucket=0,
        track_temp_bucket=1,
        player_car_name="Porsche 963",
        player_car_class="HY",
        player_name="Player",
        race_type=RaceType.TIME,
        session_progress=10.0,
        session_total=0.0,
    )
    fields.update(overrides)
    return TelemetrySession(**fields)


class TestWatchedFieldReEmit(unittest.TestCase):
    """A session field that consumers act on reaches them through a re-emit."""

    def _manager(self):
        connector = MagicMock()
        connector.get_game_state.return_value = GameState.LOADED
        manager = SessionStateManager(tracking_connector=connector)
        return manager, connector

    def test_late_race_length_triggers_a_reemit(self):
        """A race length arriving after the first session emit triggers a re-emit."""
        manager, connector = self._manager()
        session_id = uuid4()
        manager.emit_session(_session(session_id=session_id, session_total=None))
        connector._append_session_change.reset_mock()

        manager.emit_session(_session(session_id=session_id, session_total=1800.0))

        connector._append_session_change.assert_called_once()

    def test_status_change_triggers_a_reemit(self):
        """PRE_RACE -> RACE and RACE -> RACE_CHECKERED trigger a re-emit."""
        manager, connector = self._manager()
        session_id = uuid4()
        manager.emit_session(_session(session_id=session_id, status=SessionStatus.PRE_RACE))
        connector._append_session_change.reset_mock()

        manager.emit_session(_session(session_id=session_id, status=SessionStatus.RACE))

        connector._append_session_change.assert_called_once()

    def test_flag_change_does_not_reemit(self):
        """Flag changes do not trigger a re-emit."""
        manager, connector = self._manager()
        session_id = uuid4()
        manager.emit_session(_session(session_id=session_id, flag=SessionFlag.GREEN))
        connector._append_session_change.reset_mock()

        manager.emit_session(_session(session_id=session_id, flag=SessionFlag.YELLOW))

        connector._append_session_change.assert_not_called()
        # Patched in place instead, so anyone holding the object sees it.
        self.assertEqual(manager.get_current_session().flag, SessionFlag.YELLOW)

    def test_progress_is_patched_in_place_without_reemit(self):
        manager, connector = self._manager()
        session_id = uuid4()
        manager.emit_session(_session(session_id=session_id, session_progress=10.0))
        connector._append_session_change.reset_mock()

        manager.emit_session(_session(session_id=session_id, session_progress=11.0))

        connector._append_session_change.assert_not_called()
        self.assertEqual(manager.get_current_session().session_progress, 11.0)

    def test_cars_collide_is_patched_in_place_without_reemit(self):
        """cars_collide is patched in place without a re-emit."""
        manager, connector = self._manager()
        session_id = uuid4()
        manager.emit_session(_session(session_id=session_id, cars_collide=True))
        connector._append_session_change.reset_mock()

        manager.emit_session(_session(session_id=session_id, cars_collide=False))

        connector._append_session_change.assert_not_called()
        self.assertFalse(manager.get_current_session().cars_collide)

    def test_ticking_time_remaining_does_not_reemit(self):
        """A ticking time_remaining_seconds does not trigger a re-emit."""
        manager, connector = self._manager()
        session_id = uuid4()
        manager.emit_session(
            _session(session_id=session_id, session_total=1800.0, time_remaining_seconds=1790.0)
        )
        connector._append_session_change.reset_mock()

        for remaining in (1789.9, 1789.8, 1789.7):
            manager.emit_session(
                _session(
                    session_id=session_id,
                    session_total=1800.0,
                    time_remaining_seconds=remaining,
                )
            )

        connector._append_session_change.assert_not_called()
        # Patched in place instead, so the UI and the connectors read it fresh.
        self.assertEqual(manager.get_current_session().time_remaining_seconds, 1789.7)

    def test_change_detection_survives_in_place_mutation(self):
        """Change detection against a store-time snapshot survives in-place mutation."""
        manager, connector = self._manager()
        session_id = uuid4()
        manager.emit_session(_session(session_id=session_id, session_total=None))
        # Simulate another owner mutating the delivered object in place.
        manager.get_current_session().session_total = 1800.0
        connector._append_session_change.reset_mock()

        manager.emit_session(_session(session_id=session_id, session_total=1800.0))

        connector._append_session_change.assert_called_once()

    def test_no_session_status_never_lands_on_a_session(self):
        """NO_SESSION never lands on a stored session."""
        manager, _ = self._manager()
        with self.assertRaises(ValueError):
            manager.emit_session(_session(status=SessionStatus.NO_SESSION))


class TestSessionEndEmission(unittest.TestCase):
    def test_session_end_fires_once_for_the_ended_session(self):
        """SessionEndEvent fires once for the ended session."""
        connector = MagicMock()
        connector.get_game_state.return_value = GameState.ACTIVE
        manager = SessionStateManager(tracking_connector=connector)
        session_id = uuid4()
        manager.emit_session(_session(session_id=session_id))

        manager.emit_session_end(session_id, connector)

        connector._append_session_end.assert_called_once()

    def test_session_end_for_an_unrelated_id_is_ignored(self):
        connector = MagicMock()
        connector.get_game_state.return_value = GameState.ACTIVE
        manager = SessionStateManager(tracking_connector=connector)
        manager.emit_session(_session(session_id=uuid4()))

        manager.emit_session_end(uuid4(), connector)

        connector._append_session_end.assert_not_called()


class TestRawWetnessPercent(unittest.TestCase):
    """The raw 0-100 wetness stays live, because the bucket cannot: WETNESS_BUCKETS[0] is (0, 33)."""

    def _manager(self):
        connector = MagicMock()
        connector.get_game_state.return_value = GameState.LOADED
        manager = SessionStateManager(tracking_connector=connector)
        manager.emit_session(_session())
        return manager, connector

    def test_percent_is_refreshed_when_the_bucket_does_not_change(self):
        """The raw percent is refreshed even when the bucket does not change."""
        manager, _ = self._manager()

        manager.emit_weather(track_wetness=5, air_temp=18.0, track_temp=22.0)
        manager.emit_weather(track_wetness=30, air_temp=18.0, track_temp=22.0)

        session = manager.get_current_session()
        self.assertEqual(0, session.track_wetness_bucket)
        self.assertEqual(30.0, session.track_wetness_percent)

    def test_percent_and_bucket_move_together_on_a_real_change(self):
        manager, _ = self._manager()

        manager.emit_weather(track_wetness=70, air_temp=18.0, track_temp=22.0)

        session = manager.get_current_session()
        self.assertEqual(3, session.track_wetness_bucket)
        self.assertEqual(70.0, session.track_wetness_percent)

    def test_previous_session_in_the_change_event_predates_the_new_percent(self):
        """The snapshot in the change event carries the previous percent."""
        manager, connector = self._manager()
        manager.emit_weather(track_wetness=5, air_temp=18.0, track_temp=22.0)
        connector._append_weather_changed.reset_mock()

        manager.emit_weather(track_wetness=70, air_temp=18.0, track_temp=22.0)

        event = connector._append_weather_changed.call_args[0][0]
        self.assertEqual(5.0, event.session_change.previous.track_wetness_percent)
        self.assertEqual(70.0, event.session_change.current.track_wetness_percent)

    def test_percent_outside_zero_to_one_hundred_is_rejected(self):
        """A percent outside 0-100 is rejected at the producer."""
        connector = MagicMock()
        connector.get_game_state.return_value = GameState.LOADED
        manager = SessionStateManager(tracking_connector=connector)

        with self.assertRaises(ValueError):
            manager.emit_session(_session(track_wetness_percent=101.0))

    def test_percent_may_be_absent(self):
        """The raw percent may be absent when rebuilding from a stored bucket."""
        connector = MagicMock()
        connector.get_game_state.return_value = GameState.LOADED
        manager = SessionStateManager(tracking_connector=connector)

        manager.emit_session(_session(track_wetness_percent=None))

        self.assertIsNone(manager.get_current_session().track_wetness_percent)


if __name__ == "__main__":
    unittest.main()
