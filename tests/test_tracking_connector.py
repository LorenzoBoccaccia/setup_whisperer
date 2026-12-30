# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

import unittest
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest

from game_monitor.connectors.assetto_corsa import AssettoCorsaConnector
from game_monitor.connectors.assetto_corsa_competizione import AssettoCorsaCompetizioneConnector
from game_monitor.connectors.beamng.beamng_connector import BeamNGConnector
from game_monitor.connectors.lmu import LMUConnector
from game_monitor.connectors.tracking_connector import TrackingConnector
from models.core import GameState
from models.core.aero_stall_source import AeroStallFromCompression, AeroStallFromLoads
from models.session import SessionStatus
from models.telemetry import DriverTelemetry, PlayerTelemetry
from storage.lap_recordings import LapRecordings
from voice.voice_client import VoiceClient


class _StubConnector(TrackingConnector):
    def update_state(self) -> None:
        pass


def _make_connector() -> _StubConnector:
    connector = _StubConnector(MagicMock(spec=VoiceClient))
    session = MagicMock()
    session.session_id = uuid4()
    session.status = SessionStatus.RACE
    connector._session_manager = MagicMock()
    connector._session_manager.get_current_session.return_value = session
    receiver = MagicMock()
    receiver.get_player_id.return_value = "player"
    receiver.cleanup_stale_drivers.return_value = []
    connector._telemetry_receiver = receiver
    return connector


def _feed(connector: _StubConnector, start_s: float, end_s: float, step_s: float = 0.5) -> None:
    """Feed continuous player frames from start to end inclusive."""
    t = start_s
    while t <= end_s + 1e-9:
        connector._cleanup_stale_drivers(t)
        t += step_s


class TestStaleDriverCleanupFeedGap(unittest.TestCase):
    """The whole field trailing by the same gap is a feed stall, not a mass disconnect."""

    def test_continuous_feed_runs_cleanup_after_interval(self):
        connector = _make_connector()
        receiver = connector._telemetry_receiver

        connector._cleanup_stale_drivers(0.0)
        self.assertEqual(receiver.cleanup_stale_drivers.call_count, 1)

        _feed(connector, 0.5, 9.5)
        self.assertEqual(receiver.cleanup_stale_drivers.call_count, 1)

        _feed(connector, 10.0, 10.5)
        self.assertEqual(receiver.cleanup_stale_drivers.call_count, 2)

    def test_player_feed_gap_rearms_instead_of_removing(self):
        connector = _make_connector()
        receiver = connector._telemetry_receiver

        connector._cleanup_stale_drivers(0.0)
        self.assertEqual(receiver.cleanup_stale_drivers.call_count, 1)

        # Feed stalls for 12.4s (e.g. pit-stop screen freezes shared memory):
        # the interval has elapsed, but removal must not fire on the gap frame.
        connector._cleanup_stale_drivers(12.4)
        self.assertEqual(receiver.cleanup_stale_drivers.call_count, 1)

        # Cleanup resumes only after a full interval of continuous feed.
        _feed(connector, 12.9, 22.3)
        self.assertEqual(receiver.cleanup_stale_drivers.call_count, 1)
        _feed(connector, 22.4, 23.0)
        self.assertEqual(receiver.cleanup_stale_drivers.call_count, 2)

    def test_player_clock_rewind_rearms(self):
        connector = _make_connector()
        receiver = connector._telemetry_receiver

        connector._cleanup_stale_drivers(900.0)
        self.assertEqual(receiver.cleanup_stale_drivers.call_count, 1)

        connector._cleanup_stale_drivers(0.0)  # A backwards clock rebase restarts the timer.
        self.assertEqual(receiver.cleanup_stale_drivers.call_count, 1)

        _feed(connector, 0.5, 10.0)
        self.assertEqual(receiver.cleanup_stale_drivers.call_count, 2)

    def test_session_change_resets_gap_tracking(self):
        connector = _make_connector()
        receiver = connector._telemetry_receiver

        connector._cleanup_stale_drivers(500.0)
        self.assertEqual(receiver.cleanup_stale_drivers.call_count, 1)

        # New session: time restarts at 0; the jump must not read as a gap
        # carried across sessions, and the first frame primes-and-runs again.
        new_session = MagicMock()
        new_session.session_id = uuid4()
        new_session.status = SessionStatus.RACE
        connector._session_manager.get_current_session.return_value = new_session

        connector._cleanup_stale_drivers(0.0)
        self.assertEqual(receiver.cleanup_stale_drivers.call_count, 2)


class TestReceiverGameContext(unittest.TestCase):
    def test_the_receiver_asks_its_connector_what_game_its_laps_come_from(self):
        connector = _make_connector()
        connector._telemetry_receiver = None
        connector._publish_session_status = MagicMock()
        with patch("game_monitor.connectors.tracking_connector.TelemetryReceiver") as receiver_type:
            connector._maybe_create_telemetry_receiver(3000.0)
        provider = receiver_type.call_args.kwargs["game_context"]
        self.assertEqual(provider(), connector.game_context())

    def test_the_game_context_carries_how_the_sim_shows_an_aero_stall(self):
        source = AeroStallFromLoads(load_name="tyre load", whole_contact_force=True)
        with patch.object(_StubConnector, "AERO_STALL_SOURCE", source):
            connector = _StubConnector(MagicMock(spec=VoiceClient))
            self.assertIs(connector.game_context().aero_stall, source)


@pytest.mark.parametrize(
    "connector_type, source",
    [
        (AssettoCorsaConnector, AeroStallFromLoads(load_name="tyre load", whole_contact_force=True)),
        (LMUConnector, AeroStallFromLoads(load_name="suspension force", whole_contact_force=False)),
        (AssettoCorsaCompetizioneConnector, AeroStallFromCompression(travel_mm=(("gt3", 40.0, 50.0), ("gt4", 50.0, 60.0)))),
        (BeamNGConnector, None),
    ],
)
def test_each_sim_declares_how_its_telemetry_shows_an_aero_stall(connector_type, source):
    assert connector_type.AERO_STALL_SOURCE == source


class TestReceiverLapRecordings(unittest.TestCase):
    @staticmethod
    def _recorder_given_to_the_receiver(connector: TrackingConnector):
        connector._publish_session_status = MagicMock()
        with patch("game_monitor.connectors.tracking_connector.TelemetryReceiver") as receiver_type:
            connector._maybe_create_telemetry_receiver(3000.0)
        return receiver_type.call_args.kwargs["lap_recordings"]

    def test_the_receiver_records_laps_where_its_connector_was_told_to(self):
        recorder = MagicMock(spec=LapRecordings)
        connector = _StubConnector(MagicMock(spec=VoiceClient), lap_recordings=recorder)
        self.assertIs(self._recorder_given_to_the_receiver(connector), recorder)

    def test_a_connector_told_nothing_records_no_laps(self):
        connector = _StubConnector(MagicMock(spec=VoiceClient))
        self.assertIsNone(self._recorder_given_to_the_receiver(connector))


class _BaseReached(Exception):
    """Raised in place of TrackingConnector's own construction."""


@pytest.mark.parametrize(
    "connector_type",
    [AssettoCorsaConnector, AssettoCorsaCompetizioneConnector, BeamNGConnector, LMUConnector],
    ids=lambda connector_type: connector_type.__name__,
)
def test_every_sim_connector_passes_its_lap_recordings_on(connector_type):
    recorder = MagicMock(spec=LapRecordings)
    passed_on = []

    def base_init(self, voice_client, poll_interval_seconds=None, lap_recordings=None):
        passed_on.append(lap_recordings)
        raise _BaseReached

    with patch.object(TrackingConnector, "__init__", base_init), pytest.raises(_BaseReached):
        connector_type(voice_client=MagicMock(spec=VoiceClient), lap_recordings=recorder)

    assert passed_on == [recorder]


class TestReceiverRelease(unittest.TestCase):
    def test_dropping_the_receiver_closes_it(self):
        # Dropping a receiver without closing must stop its engineer's lap worker
        # and release the finished session's graph.
        connector = _make_connector()
        receiver = connector._telemetry_receiver
        connector.reset_session_state()
        receiver.close.assert_called_once_with()
        self.assertIsNone(connector._telemetry_receiver)


class TestSessionStatusPublication(unittest.TestCase):
    """The connector publishes one lifecycle value verbatim."""

    def _connector(self, status: SessionStatus) -> _StubConnector:
        connector = _make_connector()
        connector._game_state = GameState.ACTIVE
        connector._session_manager.get_current_session.return_value.status = status
        return connector

    def test_status_is_published_verbatim(self):
        """The status is published verbatim, without a lossy GameState round trip."""
        for status in (SessionStatus.PRE_RACE, SessionStatus.RACE, SessionStatus.PRACTICE):
            self.assertEqual(self._connector(status).get_session_status(), status)

    def test_checkered_stays_live(self):
        """The checkered state stays live on every sim so the final lap is not dropped."""
        connector = self._connector(SessionStatus.RACE_CHECKERED)
        self.assertTrue(connector.get_session_status().is_checkered)
        self.assertTrue(connector.get_session_status().is_live)

    def test_idle_game_state_reports_no_session(self):
        connector = self._connector(SessionStatus.RACE)
        connector._game_state = GameState.IDLE
        self.assertEqual(connector.get_session_status(), SessionStatus.NO_SESSION)

    def test_no_stored_session_reports_no_session(self):
        connector = self._connector(SessionStatus.RACE)
        connector._session_manager.get_current_session.return_value = None
        self.assertEqual(connector.get_session_status(), SessionStatus.NO_SESSION)

    def test_publish_pushes_status_to_registry(self):
        connector = self._connector(SessionStatus.RACE_CHECKERED)
        connector._publish_session_status()
        connector._telemetry_receiver.registry.set_session_status.assert_called_with(
            SessionStatus.RACE_CHECKERED
        )


class TestPreflightSubclassMatching(unittest.TestCase):
    """A solo-player session still opens the LOADED -> ACTIVE gate."""

    def test_player_sample_satisfies_a_driver_requirement(self):
        chosen = TrackingConnector._declared_type_for(
            PlayerTelemetry.__new__(PlayerTelemetry), {DriverTelemetry}
        )
        self.assertIs(chosen, DriverTelemetry)

    def test_most_derived_declared_type_wins(self):
        chosen = TrackingConnector._declared_type_for(
            PlayerTelemetry.__new__(PlayerTelemetry), {DriverTelemetry, PlayerTelemetry}
        )
        self.assertIs(chosen, PlayerTelemetry)

    def test_unrelated_sample_matches_nothing(self):
        self.assertIsNone(TrackingConnector._declared_type_for(object(), {DriverTelemetry}))


class TestTickPacing(unittest.TestCase):
    """Windows' monotonic clock ticks every 15.6 ms, so only the performance
    counter can hold a 16.7 ms cadence."""

    INTERVAL_S = 0.016

    def _run_one_tick(self, clock_readings: list) -> MagicMock:
        connector = _make_connector()
        connector._poll_interval_seconds = self.INTERVAL_S
        connector._stop_event = MagicMock()
        connector._stop_event.is_set.side_effect = [False, True]
        with patch(
            "game_monitor.connectors.tracking_connector.time.perf_counter",
            side_effect=clock_readings,
        ):
            connector._run()
        return connector._stop_event

    def test_wait_is_the_interval_less_the_sub_millisecond_tick_cost(self):
        stop_event = self._run_one_tick([100.0, 100.0004])
        stop_event.wait.assert_called_once_with(pytest.approx(self.INTERVAL_S - 0.0004))

    def test_an_overrun_warns_with_the_measured_overshoot_and_missed_frames(self):
        with self.assertLogs("game_monitor.connectors.tracking_connector", "WARNING") as logged:
            stop_event = self._run_one_tick([100.0, 100.0405])
        stop_event.wait.assert_not_called()
        self.assertIn("RUNNING SLOW (+24.5ms, missed 1 frames)", logged.output[0])


if __name__ == "__main__":
    unittest.main()
