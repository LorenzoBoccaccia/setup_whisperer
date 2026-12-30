# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

import threading
import unittest
from unittest.mock import MagicMock, patch
from game_monitor.race_engineer import RaceEngineer
from models.tracking import LapBucketSnapshot
from models.core import GameState
from models.session import TelemetrySession, SessionType, SessionFlag, SessionStatus, RaceType
from models.track import SegmentedTrack, SegmentedLap
from models.events import SessionStateChange, PlayerCarInfo
from models.core.game_quirks import GameContext
from models.telemetry import PlayerTelemetryLap, PlayerTelemetry, TelemetryLap, WheelCompoundData
from player_laps import player_frame, player_lap
from storage.lap_recordings import LapRecordings
from game_monitor.tracking.lap_processing import LapForProcessing

# Define Mock classes inheriting from MagicMock to satisfy isinstance checks
# and ignore constructor arguments
class MockCoach(MagicMock):
    def __init__(self, *args, **kwargs):
        super().__init__()

class MockTrafficCoach(MockCoach): pass
class MockAwarenessCoach(MockCoach): pass
class MockTrackLimitCoach(MockCoach): pass
class MockPlayerStintLogger(MockCoach): pass
class MockGatekeeperCoach(MockCoach): pass
class MockSolidCarsGate(MockCoach):
    def __init__(self, members=None, *args, **kwargs):
        super().__init__()
        self.members = members
class MockTelemetryCoach(MockCoach): pass
class MockRejoinHelper(MockCoach): pass
class MockPitPlanner(MockCoach): pass

class TestRaceEngineer(unittest.TestCase):
    def setUp(self):
        self.mock_connector_manager = MagicMock()
        self.mock_voice_client = MagicMock()
        self.mock_registry = MagicMock()

        self.db_manager_patcher = patch('game_monitor.race_engineer.DatabaseManager')
        self.mock_db_manager_cls = self.db_manager_patcher.start()
        self.mock_db_manager = self.mock_db_manager_cls.get_instance.return_value

        self.voice_manager_patcher = patch('game_monitor.race_engineer.VoiceManager')
        self.mock_voice_manager_cls = self.voice_manager_patcher.start()
        self.mock_voice_manager = self.mock_voice_manager_cls.return_value

        self.support_mode_patcher = patch('game_monitor.race_engineer.SupportModeManager')
        self.mock_support_mode_cls = self.support_mode_patcher.start()
        self.mock_support_mode = self.mock_support_mode_cls.return_value
        # Ensure is_mode_set_by_player is False by default for tick logic
        self.mock_support_mode.is_mode_set_by_player = False

        self.pit_coordinator_patcher = patch('game_monitor.race_engineer.PitStrategyCoordinator')
        self.mock_pit_coordinator_cls = self.pit_coordinator_patcher.start()
        self.mock_pit_coordinator = self.mock_pit_coordinator_cls.return_value

        self.pit_planner_patcher = patch('game_monitor.race_engineer.PitPlanner', new=MockPitPlanner)
        self.pit_planner_patcher.start()

        self.traffic_coach_patcher = patch('game_monitor.race_engineer.TrafficCoach', new=MockTrafficCoach)
        self.traffic_coach_patcher.start()

        self.awareness_coach_patcher = patch('game_monitor.race_engineer.AwarenessCoach', new=MockAwarenessCoach)
        self.awareness_coach_patcher.start()

        self.track_limit_coach_patcher = patch('game_monitor.race_engineer.TrackLimitCoach', new=MockTrackLimitCoach)
        self.track_limit_coach_patcher.start()

        self.player_stint_logger_patcher = patch('game_monitor.race_engineer.PlayerStintLogger', new=MockPlayerStintLogger)
        self.player_stint_logger_patcher.start()

        self.solid_cars_gate_patcher = patch('game_monitor.race_engineer.SolidCarsGate', new=MockSolidCarsGate)
        self.solid_cars_gate_patcher.start()

        self.gatekeeper_coach_patcher = patch('game_monitor.race_engineer.GatekeeperCoach', new=MockGatekeeperCoach)
        self.gatekeeper_coach_patcher.start()

        self.telemetry_coach_patcher = patch('game_monitor.race_engineer.TelemetryCoach', new=MockTelemetryCoach)
        self.telemetry_coach_patcher.start()

        self.rejoin_helper_patcher = patch('game_monitor.race_engineer.RejoinHelper', new=MockRejoinHelper)
        self.rejoin_helper_patcher.start()

        self.engineer = RaceEngineer(
            connector_manager=self.mock_connector_manager,
            voice_client=self.mock_voice_client,
            data_access=self.mock_registry
        )

    def tearDown(self):
        patch.stopall()

    def test_init(self):
        self.assertIsNotNone(self.engineer)
        self.assertEqual(self.engineer._data_access, self.mock_registry)
        self.mock_voice_manager_cls.assert_called_once()
        self.assertIsInstance(self.engineer._track_limit_coach, MockTrackLimitCoach)

    def test_everything_said_about_the_other_cars_sits_behind_one_gate(self):
        gate = next(c for c in self.engineer._coaches if isinstance(c, MockSolidCarsGate))

        self.assertEqual(len(gate.members), 3)
        for member, expected in zip(gate.members, (MockTrafficCoach, MockAwarenessCoach, MockRejoinHelper)):
            self.assertIsInstance(member, expected)
        outside = [c for c in self.engineer._coaches if c is not gate]
        self.assertFalse(any(isinstance(c, (MockTrafficCoach, MockAwarenessCoach, MockRejoinHelper)) for c in outside))

    def test_on_session_change_setup(self):
        session = TelemetrySession(
            session_id="test_session",
            simulator_name="AC",
            track_name="Monza",
            track_length_meters=5793.0,
            status=SessionStatus.RACE,
            race_type=RaceType.TIME,
            session_total=20.0,
            flag=SessionFlag.GREEN,
            session_time_seconds=100.0,
            track_wetness_bucket=0,
            track_temp_bucket=0,
            player_car_name="Ferrari 488 GT3",
            player_car_class="GT3",
            player_name="Player",
            player_compound="Soft"
        )

        self.mock_registry.get_session_status.return_value = SessionStatus.RACE
        self.mock_registry.get_game_state.return_value = GameState.ACTIVE

        self.engineer.on_session_change(session, "New Session")

        self.assertIsNotNone(self.engineer.trackInfo)
        self.assertEqual(self.engineer.trackInfo.trackName, "Monza")
        self.mock_voice_manager.speak.assert_called()
        self.mock_registry.set_track_info.assert_called_with(self.engineer.trackInfo)
        self.engineer._track_limit_coach.on_session_change.assert_called()

    def test_on_session_change_no_update_if_not_ready(self):
        session = MagicMock() # No spec to avoid attribute errors if accessed
        session.session_id = "test_session"
        session.track_name = "Monza"
        session.session_type.value = "Race"
        self.mock_registry.get_session_status.return_value = SessionStatus.NO_SESSION
        self.mock_registry.get_game_state.return_value = GameState.IDLE

        self.engineer.on_session_change(session, "New Session")

        self.assertIsNone(self.engineer.trackInfo)

    def test_on_session_end(self):
        session = MagicMock()
        self.engineer._track_info = MagicMock(spec=SegmentedTrack)

        self.engineer.on_session_end(session)

        self.engineer._track_limit_coach.on_session_end.assert_called()

    def test_on_weather_changed(self):
        self.mock_registry.get_session_status.return_value = SessionStatus.RACE
        self.mock_registry.get_game_state.return_value = GameState.ACTIVE
        self.engineer._track_info = MagicMock(spec=SegmentedTrack)

        current_session = MagicMock()
        current_session.track_temp_bucket = 1
        current_session.track_wetness_bucket = 1
        current_session.player_car_name = "Car"
        current_session.simulator_name = "AC"
        current_session.track_name = "Track"
        current_session.track_length_meters = 1000
        current_session.player_compound = "Soft"

        previous_session = MagicMock()
        previous_session.track_temp_bucket = 0
        previous_session.track_wetness_bucket = 0

        change = SessionStateChange(current_session, previous_session)

        self.engineer.on_weather_changed(change)

        self.mock_voice_manager.speak.assert_any_call("Getting warmer.")
        self.mock_voice_manager.speak.assert_any_call("Rain increasing.")
        self.engineer._track_limit_coach.on_weather_change.assert_called()

    def test_on_tyre_changed(self):
        self.mock_registry.get_session_status.return_value = SessionStatus.RACE
        self.mock_registry.get_game_state.return_value = GameState.ACTIVE
        self.engineer._track_info = MagicMock(spec=SegmentedTrack)

        current_session = MagicMock()
        current_session.player_compound = "Hard"
        current_session.player_car_name = "Car"
        current_session.track_wetness_bucket = 0
        current_session.track_temp_bucket = 0
        current_session.simulator_name = "AC"
        current_session.track_name = "Track"
        current_session.track_length_meters = 1000

        previous_session = MagicMock()
        previous_session.player_compound = "Medium"

        change = SessionStateChange(current_session, previous_session)

        self.engineer.on_tyre_changed(change)

        self.assertEqual(self.engineer._current_compound, "Hard")
        self.engineer._track_limit_coach.on_tyre_changed.assert_called()

    def test_on_player_car_changed(self):
        self.mock_registry.get_session_status.return_value = SessionStatus.RACE
        self.mock_registry.get_game_state.return_value = GameState.ACTIVE
        self.engineer._track_info = MagicMock(spec=SegmentedTrack)
        session = MagicMock()
        session.player_compound = "Soft"
        session.track_wetness_bucket = 0
        session.track_temp_bucket = 0
        session.simulator_name = "AC"
        session.track_name = "Track"
        session.track_length_meters = 1000

        car_info = PlayerCarInfo(car_name="New Car")

        self.engineer.on_player_car_changed(car_info, session)

        self.assertEqual(self.engineer._current_player_car, "New Car")

    def _bucket_session(self, temp_bucket=0):
        session = MagicMock()
        session.player_compound = "Soft"
        session.track_wetness_bucket = 0
        session.track_temp_bucket = temp_bucket
        session.simulator_name = "AC"
        session.track_name = "Track"
        session.track_length_meters = 1000
        return session

    def _stub_bucket_reads(self):
        """Each bucket read records its thread; the reference built is the bucket's stored lap."""
        reads = []

        def read(key):
            reads.append((key, threading.get_ident()))
            return LapBucketSnapshot(key=key, tyre_compound=key.tyre_compound, top_laps=[MagicMock(spec=SegmentedLap)])

        self.engineer.lap_store = MagicMock()
        self.engineer.lap_store.get_snapshot.side_effect = read
        self.engineer._build_segmented_from_laps = MagicMock(side_effect=lambda laps, *_: laps[0])
        self.engineer._track_info = SegmentedTrack("AC", "Track", 1000)
        self.engineer._current_compound = "Soft"
        return reads

    def test_the_reference_lap_is_read_off_the_calling_thread(self):
        # A synchronous read stalls every connector; keep it off the event loop.
        reads = self._stub_bucket_reads()
        self.engineer._load_bucket_context(car_name="Car", tyre_compound="Soft", session=self._bucket_session())
        self.assertIsNone(self.engineer._track_info.reference_lap)

        self.engineer.flush_pending_laps(timeout=5.0)

        self.assertNotEqual(reads[0][1], threading.get_ident())
        self.assertIsNotNone(self.engineer._track_info.reference_lap)

    def test_one_bucket_asked_twice_is_read_once(self):
        # A frame carrying both the player car and the tyre compound asks twice.
        reads = self._stub_bucket_reads()
        self.engineer._load_bucket_context(car_name="Car", tyre_compound="Soft", session=self._bucket_session())
        self.engineer._load_bucket_context(car_name="Car", tyre_compound="Soft", session=self._bucket_session())
        self.engineer.flush_pending_laps(timeout=5.0)
        self.assertEqual(len(reads), 1)

    def test_a_new_bucket_clears_the_old_reference_until_its_own_lands(self):
        self._stub_bucket_reads()
        self.engineer._load_bucket_context(car_name="Car", tyre_compound="Soft", session=self._bucket_session(0))
        self.engineer.flush_pending_laps(timeout=5.0)
        cold_reference = self.engineer._track_info.reference_lap

        self.engineer._load_bucket_context(car_name="Car", tyre_compound="Soft", session=self._bucket_session(1))
        self.assertIsNone(self.engineer._track_info.reference_lap)
        self.engineer.flush_pending_laps(timeout=5.0)

        self.assertIsNotNone(self.engineer._track_info.reference_lap)
        self.assertIsNot(self.engineer._track_info.reference_lap, cold_reference)

    def test_a_reference_landing_after_its_bucket_was_dropped_is_not_shown(self):
        self._stub_bucket_reads()
        self.engineer._load_bucket_context(car_name="Car", tyre_compound="Soft", session=self._bucket_session())
        self.engineer._load_bucket_context(car_name=None, tyre_compound="Soft", session=self._bucket_session())
        self.engineer.flush_pending_laps(timeout=5.0)
        self.assertIsNone(self.engineer._track_info.reference_lap)

    def test_close_releases_the_engineers_threads(self):
        lap_thread = self.engineer._lap_worker._thread
        self.engineer._pit_planner.close = MagicMock()
        self.engineer.close()
        lap_thread.join(timeout=5.0)
        self.assertFalse(lap_thread.is_alive())
        self.engineer._pit_planner.close.assert_called_once_with()
        self.engineer._player_stint_logger.close.assert_called_once_with()

    def test_tick_with_drivers(self):
        self.mock_registry.get_session_status.return_value = SessionStatus.RACE
        self.mock_registry.get_game_state.return_value = GameState.ACTIVE

        track_info = MagicMock(spec=SegmentedTrack)
        track_info.last_player_lap = MagicMock()
        track_info.last_player_lap.session_best_time = 90.0
        track_info.reference_lap = MagicMock()
        track_info.reference_lap.session_best_time = 89.0

        self.engineer._track_info = track_info

        player_driver = MagicMock(spec=PlayerTelemetry)
        player_driver.is_player = True
        drivers = {"d1": player_driver}

        session = MagicMock()
        session.session_type = MagicMock()
        session.session_type.value = "Race"

        lap_snapshot = MagicMock()
        lap_snapshot.player_current_lap = MagicMock(spec=PlayerTelemetryLap)
        lap_snapshot.player_previous_lap = MagicMock(spec=PlayerTelemetryLap)
        self.mock_registry.get_last_lap_data.return_value = lap_snapshot

        self.engineer.tick(drivers, session)

        ux_snapshot = self.engineer.get_latest_ux_snapshot()
        self.assertIsNotNone(ux_snapshot)
        self.assertEqual(ux_snapshot.drivers, drivers)
        self.assertEqual(ux_snapshot.track_info, track_info)

    def test_shutdown(self):
        self.engineer.shutdown()
        self.mock_connector_manager.stop.assert_called()
        self.mock_voice_manager.shutdown.assert_called()

    def test_on_lap_recorded_player_valid(self):
        self.mock_registry.get_session_status.return_value = SessionStatus.RACE
        self.mock_registry.get_game_state.return_value = GameState.ACTIVE
        self.engineer._track_info = MagicMock(spec=SegmentedTrack)
        self.engineer._track_info.layoutLength = 1000.0

        session = MagicMock(spec=TelemetrySession)
        session.session_id = "s1"
        session.player_compound = "Soft"
        session.track_wetness_bucket = 0
        session.track_temp_bucket = 0
        session.simulator_name = "AC"
        session.track_name = "Track"
        session.track_length_meters = 1000.0

        driver = MagicMock(spec=PlayerTelemetry)
        driver.driver_id = "p1"
        driver.car_name = "Car"

        lap = MagicMock(spec=PlayerTelemetryLap)
        lap.is_player = True
        lap.driver_id = "p1"
        lap.session_id = "s1"
        lap.car_name = "Car"
        lap.lap_number = 1
        lap.lap_time_seconds = 90.0
        lap.is_valid = True

        frame = MagicMock()
        frame.time_from_lap_start_ms = 0.0
        frame.lap_distance_meters = 0.0
        frame.position_x = 0.0
        frame.speed_kph = 100.0
        frame.lap_number = 1

        wheel_compound = MagicMock()
        wheel_compound.tyre_compound = "Soft"
        frame.wheel_compounds = [wheel_compound] * 4

        lap.frames = [frame]
        lap.covered_segments = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9}

        drivers_idx = {"p1": driver}

        self.engineer.lap_store = MagicMock()

        # Lap finalization runs on a background worker that reads the current
        # session via data_access; surface the active session there.
        self.mock_registry.get_session_info.return_value = session

        # Mock _extract_compound_from_lap to avoid iterating mocks that might fail validation logic
        # And mock SegmentedLap to avoid complex frame validation logic
        with patch.object(self.engineer, '_extract_compound_from_lap', return_value="Soft"), \
             patch('game_monitor.race_engineer.SegmentedLap') as MockSegmentedLap:

            mock_seg_lap = MockSegmentedLap.return_value
            mock_seg_lap.put_data.return_value = None

            self.engineer.on_lap_recorded(driver, drivers_idx, lap, session)
            # Block for the worker to finish and install results, while the
            # SegmentedLap patch is still active.
            self.engineer.flush_pending_laps(timeout=10.0)

        self.engineer.lap_store.store_completed_lap.assert_called()

        for coach in self.engineer._coaches:
             coach.on_player_lap_completed.assert_called()

    def test_fatal_error(self):
        self.assertFalse(self.engineer.has_fatal_error())

        self.engineer.on_fatal_error(ValueError("Test Error"))

        self.assertTrue(self.engineer.has_fatal_error())
        self.assertEqual(self.engineer.fatal_error_message(), "Test Error")
        self.mock_connector_manager.stop.assert_called()

    def test_maybe_inject_strategy_compound(self):
        session = MagicMock(spec=TelemetrySession)
        session.player_compound = None
        session.simulator_name = "AC"
        session.track_name = "Track"
        session.track_length_meters = 1000
        session.track_wetness_bucket = 0
        session.track_temp_bucket = 0

        strategy = MagicMock()
        stint = MagicMock()
        stint.compound = "Soft"
        strategy.stints = [stint]
        self.mock_pit_coordinator.request_initial_strategy.return_value = strategy
        self.mock_pit_coordinator.current_strategy = strategy

        self.engineer._track_info = MagicMock(spec=SegmentedTrack)
        self.engineer._current_player_car = "Car"

        self.engineer._maybe_inject_strategy_compound(session)

        self.assertIsNotNone(session.player_compound)
        self.assertIn("Soft", session.player_compound)

if __name__ == '__main__':
    unittest.main()


def _stand_in_for_the_engineers_collaborators(test: unittest.TestCase) -> None:
    """Replace everything a RaceEngineer builds for itself, threads included, for the length of a test."""
    patchers = [
        patch('game_monitor.race_engineer.DatabaseManager'),
        patch('game_monitor.race_engineer.VoiceManager'),
        patch('game_monitor.race_engineer.SupportModeManager'),
        patch('game_monitor.race_engineer.PitStrategyCoordinator'),
        patch('game_monitor.race_engineer.PitPlanner', new=MockPitPlanner),
        patch('game_monitor.race_engineer.SolidCarsGate', new=MockSolidCarsGate),
        patch('game_monitor.race_engineer.GatekeeperCoach', new=MockGatekeeperCoach),
        patch('game_monitor.race_engineer.TrafficCoach', new=MockTrafficCoach),
        patch('game_monitor.race_engineer.AwarenessCoach', new=MockAwarenessCoach),
        patch('game_monitor.race_engineer.TrackLimitCoach', new=MockTrackLimitCoach),
        patch('game_monitor.race_engineer.TelemetryCoach', new=MockTelemetryCoach),
        patch('game_monitor.race_engineer.PlayerStintLogger', new=MockPlayerStintLogger),
        patch('game_monitor.race_engineer.RejoinHelper', new=MockRejoinHelper),
        patch('game_monitor.race_engineer.LapBucketStore'),
        patch('game_monitor.race_engineer.BackgroundWorker'),
    ]
    for patcher in patchers:
        patcher.start()
        test.addCleanup(patcher.stop)


def _le_mans_session(status, session_id="s1", session_progress=0.0) -> TelemetrySession:
    return TelemetrySession(
        session_id=session_id,
        simulator_name="Le Mans Ultimate",
        track_name="Le Mans",
        track_length_meters=13626.0,
        status=status,
        flag=SessionFlag.NONE,
        session_time_seconds=0.0,
        track_wetness_bucket=0,
        track_temp_bucket=0,
        player_car_name="Porsche 963",
        player_car_class="HY",
        player_name="Player",
        player_compound="Soft",
        race_type=RaceType.TIME,
        session_total=1800.0,
        session_progress=session_progress,
    )


class TestLapRecording(unittest.TestCase):
    """With a recorder, every lap the player completes is handed to it, whether or not the lap counts."""

    GAME = GameContext(game_name="Le Mans Ultimate", connector="LMUConnector")

    def setUp(self):
        _stand_in_for_the_engineers_collaborators(self)
        self.registry = MagicMock()
        self.registry.get_game_state.return_value = GameState.ACTIVE
        self.recorder = MagicMock(spec=LapRecordings)
        self.engineer = RaceEngineer(
            MagicMock(),
            MagicMock(),
            data_access=self.registry,
            game_context_provider=lambda: self.GAME,
            lap_recordings=self.recorder,
        )
        self.engineer._track_info = MagicMock(spec=SegmentedTrack)
        self.session = _le_mans_session(SessionStatus.PRACTICE)

    def _complete_lap(self, *, is_player=True, is_valid=True, session_id="s1"):
        frame = player_frame(
            driver_id="p1",
            is_player=is_player,
            wheel_compounds=[WheelCompoundData(index=slot, tyre_compound="Soft") for slot in range(4)],
        )
        lap = player_lap([frame], session_id=session_id, is_player=is_player, is_valid=is_valid)
        with patch.object(self.engineer, "_load_bucket_context"):
            self.engineer.on_lap_recorded(frame, {"p1": frame}, lap, self.session)
        return lap

    def test_a_player_lap_is_recorded_with_its_session_and_game(self):
        lap = self._complete_lap()
        self.recorder.record.assert_called_once_with(lap, self.session, self.GAME)

    def test_a_player_lap_that_does_not_count_is_recorded_too(self):
        lap = self._complete_lap(is_valid=False)
        self.recorder.record.assert_called_once_with(lap, self.session, self.GAME)

    def test_another_drivers_lap_is_not_recorded(self):
        self._complete_lap(is_player=False)
        self.recorder.record.assert_not_called()

    def test_a_lap_left_over_from_another_session_is_not_recorded(self):
        self._complete_lap(session_id="s0")
        self.recorder.record.assert_not_called()

    def test_recording_needs_the_game_the_laps_come_from(self):
        with self.assertRaises(ValueError):
            RaceEngineer(MagicMock(), MagicMock(), data_access=self.registry, lap_recordings=self.recorder)


class TestPlayerLapSegmentation(unittest.TestCase):
    """Only a player lap recorded from the line to the line is segmented."""

    def setUp(self):
        _stand_in_for_the_engineers_collaborators(self)
        self.engineer = RaceEngineer(MagicMock(), MagicMock(), data_access=MagicMock())
        self.engineer._track_info = MagicMock(spec=SegmentedTrack)
        self.engineer._track_info.layoutLength = 3590.0

    def _processed(self, **lap_fields):
        # The lap LMU handed over after its player feed stalled: the first frame
        # at the line 18 s into the lap, the rest two thirds of the way round.
        frames = [
            player_frame(
                lap_distance_meters=0.0 if index == 0 else 2000.0 + 20.0 * index,
                time_from_lap_start_ms=18_000.0 + 1_000.0 * index,
                wheel_compounds=[WheelCompoundData(index=slot, tyre_compound="Soft") for slot in range(4)],
            )
            for index in range(40)
        ]
        lap = player_lap(frames, lap_time_seconds=85.2, **lap_fields)
        return self.engineer.process_lap(
            LapForProcessing(lap=lap, session=_le_mans_session(SessionStatus.PRACTICE), driver=frames[-1], player_car="Car")
        )

    def test_a_lap_recorded_from_mid_lap_is_not_segmented(self):
        processed = self._processed(is_valid=False, is_full_coverage=False, covered_segments=set(range(40)))
        self.assertFalse(processed.last_lap_ready)


class TestSessionChangeVsUpdate(unittest.TestCase):
    """Green flag, checkered flag and a late race length are same-session edges: they reach the coaches without re-running the new-session path."""

    def setUp(self):
        _stand_in_for_the_engineers_collaborators(self)
        self.registry = MagicMock()
        self.registry.get_session_status.return_value = SessionStatus.PRE_RACE
        self.registry.get_game_state.return_value = GameState.LOADED
        self.engineer = RaceEngineer(MagicMock(), MagicMock(), data_access=self.registry)

    def _session(self, status, session_id="s1", session_progress=0.0):
        return _le_mans_session(status, session_id=session_id, session_progress=session_progress)

    def test_new_session_runs_the_full_path_once(self):
        self.engineer.on_session_change(self._session(SessionStatus.PRE_RACE), "new")
        for coach in self.engineer._coaches:
            coach.on_session_change.assert_called_once()
        self.assertIsNotNone(self.engineer.trackInfo)

    def test_status_change_dispatches_the_update_hook_not_the_full_path(self):
        """A PRE_RACE -> RACE status change reaches the update hook, not the full new-session path."""
        self.engineer.on_session_change(self._session(SessionStatus.PRE_RACE), "new")
        for coach in self.engineer._coaches:
            coach.on_session_change.reset_mock()
            coach.on_session_update.reset_mock()
        track_before = self.engineer.trackInfo

        self.engineer.on_session_change(self._session(SessionStatus.RACE), "status")

        for coach in self.engineer._coaches:
            coach.on_session_update.assert_called_once()
            coach.on_session_change.assert_not_called()
        # No rebuild: the reference lap and track survive the green flag.
        self.assertIs(self.engineer.trackInfo, track_before)

    def test_benign_clock_rebase_is_not_a_restart(self):
        """A benign clock rebase keeps the session: stints, track and reference laps survive."""
        self.engineer.on_session_change(
            self._session(SessionStatus.RACE, session_progress=900.0), "new"
        )
        for coach in self.engineer._coaches:
            coach.on_session_change.reset_mock()
            coach.on_session_end.reset_mock()
            coach.on_session_update.reset_mock()
        track_before = self.engineer.trackInfo

        self.engineer.on_session_change(
            self._session(SessionStatus.RACE, session_progress=12.0), "clock rebase"
        )

        for coach in self.engineer._coaches:
            coach.on_session_update.assert_called_once()
            coach.on_session_change.assert_not_called()
            coach.on_session_end.assert_not_called()
        self.assertIs(self.engineer.trackInfo, track_before)

    def test_checkered_also_reaches_the_coaches(self):
        self.engineer.on_session_change(self._session(SessionStatus.RACE), "new")
        for coach in self.engineer._coaches:
            coach.on_session_update.reset_mock()

        self.engineer.on_session_change(self._session(SessionStatus.RACE_CHECKERED), "status")

        for coach in self.engineer._coaches:
            coach.on_session_update.assert_called_once()
