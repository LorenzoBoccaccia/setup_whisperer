# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

import json
import unittest
from unittest.mock import MagicMock, patch, ANY
from coaching.traffic_manager import TrafficCoach
from coaching.pit_planner import PitPlanner, StrategyForecast
from coaching.telemetry_coach import TelemetryCoach
from models.core.game_quirks import GameContext, GameQuirk
from models.session import TelemetrySession, SessionStage, SessionStatus, RaceType, SessionType
from models.telemetry import PlayerTelemetry, DriverTelemetry, PlayerTelemetryLap
from models.track import SegmentedTrack, SegmentedLap, SectorBenchmark
from game_monitor.tracking.driver_registry import DriverRegistry
from game_monitor.connectors.tracking_connector import TrackingConnector
from coaching.coach_base import CoachLapSnapshot

class TestTrafficCoach(unittest.TestCase):
    def setUp(self):
        self.mock_voice = MagicMock()
        self.coach = TrafficCoach(voice=self.mock_voice)
        self.coach.crashed_cars = []
        self.coach._announced_state = {}
        self.coach.alert_history = {}
        self.coach.last_alert = ""
        self.coach.last_alert_time = 0

    def test_analyze_traffic_blue_flag(self):
        track = MagicMock()  # no spec: property mocking gets in the way
        track.layoutLength = 5000.0
        track.populated = True
        reference_lap = MagicMock(spec=SegmentedLap)
        reference_lap.populated = True

        # Player at 1000m
        player = MagicMock(spec=DriverTelemetry)
        player.driver_id = "player"
        player.lap_distance_meters = 1000.0
        player.speed_kph = 200.0
        player.is_in_pit = False

        # Driver behind within blue flag range
        driver_behind = MagicMock(spec=DriverTelemetry)
        driver_behind.driver_id = "ai_1"
        driver_behind.lap_distance_meters = 950.0 # 50m behind
        driver_behind.speed_kph = 210.0 # Faster
        driver_behind.is_in_pit = False
        driver_behind.is_player = False

        drivers = MagicMock(spec=DriverRegistry)
        drivers.__len__.return_value = 2 # Ensure drivers is treated as populated
        drivers.values.return_value = [player, driver_behind]
        drivers.get_driver_segment.return_value = 10
        drivers.get_between_segments.return_value = [driver_behind]
        drivers.player_has_reached_timed_track.return_value = True

        self.coach.crash_warning = MagicMock() # Focus on main analyze logic if any

        # Pre-set pdlt to avoid immediate return in analyze_traffic
        self.coach.pdlt = player

        # TrafficCoach.analyze_traffic mainly calls crash_warning
        self.coach.analyze_traffic(track, reference_lap, drivers, player, None)
        self.coach.crash_warning.assert_called()

    def test_prune_drops_disconnected_announced_driver(self):
        """An announced crash hazard that disconnects mid-callout (leaves the
        registry) is forgotten, not raised on."""
        from coaching.traffic_manager_helpers import _prune_announced_behind_player

        self.coach._announced_state = {"ghost": TrafficCoach.TRAFFIC_CRASHED}

        drivers = MagicMock(spec=DriverRegistry)
        drivers.get.return_value = None  # driver gone from the index

        _prune_announced_behind_player(
            self.coach._announced_state, drivers, 5000.0, 1000.0
        )

        self.assertEqual(self.coach._announced_state, {})

    def test_prune_retains_announced_driver_ahead(self):
        """A still-connected hazard ahead of the player stays in the debounce
        state; only cleared (behind) or vanished hazards are dropped."""
        from coaching.traffic_manager_helpers import _prune_announced_behind_player

        self.coach._announced_state = {"ahead": TrafficCoach.TRAFFIC_CRASHED}

        ahead = MagicMock(spec=DriverTelemetry)
        ahead.lap_distance_meters = 1100.0  # 100 m ahead of the player at 1000 m
        drivers = MagicMock(spec=DriverRegistry)
        drivers.get.return_value = ahead

        _prune_announced_behind_player(
            self.coach._announced_state, drivers, 5000.0, 1000.0
        )

        self.assertEqual(
            self.coach._announced_state, {"ahead": TrafficCoach.TRAFFIC_CRASHED}
        )


class TestTrafficIncidentGuidance(unittest.TestCase):
    """The spoken plan: one phrase per incident, and a correction when it moves."""

    def setUp(self):
        self.mock_voice = MagicMock()
        self.coach = TrafficCoach(voice=self.mock_voice)
        self.reference_lap = MagicMock(spec=SegmentedLap)
        self.reference_lap.get_sector_benchmark_at_distance.return_value = None

    @staticmethod
    def _coach_clock(*readings):
        """Fake the coach's clock alone: time.time itself is also read by every log record."""
        return patch("coaching.traffic_manager.time", **{"time.side_effect": readings})

    def _hazard(self, driver_id, lane, intercept_time):
        segment = MagicMock()
        segment.index = 10
        return {
            "driver_id": driver_id,
            "lane": lane,
            "intercept_time": intercept_time,
            "intercept_segment": segment,
            "classification": TrafficCoach.TRAFFIC_CRASHED,
        }

    def _announce(self, hazards):
        """Run one frame of announcement, with the cooldown clock wound back so
        the test measures the plan logic and not the debounce."""
        from coaching.traffic_manager_helpers import _announce_incidents

        self.coach.last_alert = ""
        self.coach.last_alert_time = 0
        self.coach.alert_history.clear()
        self.mock_voice.reset_mock()
        _announce_incidents(
            hazards,
            self.reference_lap,
            self.coach._turn_direction_from_benchmark,
            self.coach._side_label,
            self.coach.debounced_alert,
            self.coach._announced_state,
            self.coach._announced_incidents,
            TrafficCoach.TRAFFIC_CRASHED,
            5.0,
            TrafficCoach.INCIDENT_SEPARATION_SECONDS,
        )
        if not self.mock_voice.alert.called:
            return None
        return self.mock_voice.alert.call_args[0][0]

    def test_hazard_changing_lane_earns_a_correction(self):
        """A called hazard that crosses the track updates the driver's committed
        side."""
        hazard = "car_a"
        self.assertEqual(self._announce([self._hazard(hazard, "right", 2.0)]), "Go left!")
        self.assertEqual(
            self._announce([self._hazard(hazard, "left", 2.0)]), "No right!"
        )

    def test_unchanged_plan_stays_quiet(self):
        self.assertEqual(self._announce([self._hazard("car_a", "right", 2.0)]), "Go left!")
        self.assertIsNone(self._announce([self._hazard("car_a", "right", 1.8)]))

    def test_separate_incidents_are_chained(self):
        """Two seconds apart is two incidents, so each keeps its own side and
        the driver can tell which call belongs to which car."""
        message = self._announce(
            [
                self._hazard("car_a", "right", 1.0),
                self._hazard("car_b", "left", 3.0),
            ]
        )
        self.assertEqual(message, "Go left then right!")

    def test_incidents_needing_the_same_side_say_stay(self):
        message = self._announce(
            [
                self._hazard("car_a", "right", 1.0),
                self._hazard("car_b", "right", 3.0),
            ]
        )
        self.assertEqual(message, "Go left then stay left!")

    def test_cars_within_a_second_stay_one_incident(self):
        """Under a second apart the blocked rule applies across the whole group
        rather than producing three chained instructions."""
        message = self._announce(
            [
                self._hazard("car_a", "right", 1.0),
                self._hazard("car_b", "left", 1.4),
                self._hazard("car_c", "center", 1.8),
            ]
        )
        self.assertEqual(message, "Brake!")

    def test_correction_marks_the_unchanged_incident_as_continuation(self):
        """The near car moves, the far one has not, and the far phrase says the
        driver is already on the side it needs."""
        first = self._announce(
            [
                self._hazard("car_a", "left", 1.0),
                self._hazard("car_b", "right", 3.0),
            ]
        )
        self.assertEqual(first, "Go right then left!")
        correction = self._announce(
            [
                self._hazard("car_a", "right", 1.0),
                self._hazard("car_b", "right", 3.0),
            ]
        )
        self.assertEqual(correction, "No left then stay left!")

    def test_a_road_that_becomes_blocked_is_never_announced_as_no_brake(self):
        """"No brake!" is one dropped comma from meaning its opposite."""
        self.assertEqual(self._announce([self._hazard("car_a", "right", 2.0)]), "Go left!")
        message = self._announce(
            [
                self._hazard("car_a", "right", 2.0),
                self._hazard("car_b", "left", 2.2),
                self._hazard("car_c", "center", 2.4),
            ]
        )
        self.assertEqual(message, "Brake!")

    def test_new_incident_ahead_is_announced_not_corrected(self):
        """Nothing already called has changed, so the driver gets the extended
        plan rather than a 'No' that would read as 'you are on the wrong side'."""
        self.assertEqual(self._announce([self._hazard("car_a", "right", 1.0)]), "Go left!")
        message = self._announce(
            [
                self._hazard("car_a", "right", 1.0),
                self._hazard("car_b", "left", 3.0),
            ]
        )
        self.assertEqual(message, "Go left then right!")

    def test_cleared_hazards_reset_the_plan(self):
        self.assertEqual(self._announce([self._hazard("car_a", "right", 2.0)]), "Go left!")
        self.assertIsNone(self._announce([]))
        self.assertEqual(self.coach._announced_incidents, [])

    def test_suppressed_message_is_retried_rather_than_recorded(self):
        """A callout the debounce swallowed must not count as announced, or the
        hazard goes unmentioned for as long as it stays on track."""
        from coaching.traffic_manager_helpers import _announce_incidents

        hazards = [self._hazard("car_a", "right", 2.0)]
        self.coach.debounced_alert = MagicMock(return_value=False)
        _announce_incidents(
            hazards,
            self.reference_lap,
            self.coach._turn_direction_from_benchmark,
            self.coach._side_label,
            self.coach.debounced_alert,
            self.coach._announced_state,
            self.coach._announced_incidents,
            TrafficCoach.TRAFFIC_CRASHED,
            5.0,
            TrafficCoach.INCIDENT_SEPARATION_SECONDS,
        )
        self.assertEqual(self.coach._announced_incidents, [])
        self.assertEqual(self.coach._announced_state, {})

    def test_prune_drops_incidents_whose_cars_are_gone(self):
        from coaching.traffic_manager_helpers import _prune_announced_incidents

        self.coach._announced_incidents = [
            {"driver_ids": frozenset({"car_a"}), "recommendation": "right"},
            {"driver_ids": frozenset({"car_b", "car_c"}), "recommendation": "left"},
        ]
        announced_state = {"car_b": TrafficCoach.TRAFFIC_CRASHED}

        _prune_announced_incidents(self.coach._announced_incidents, announced_state)

        self.assertEqual(
            self.coach._announced_incidents,
            [{"driver_ids": frozenset({"car_b"}), "recommendation": "left"}],
        )

    def test_urgent_correction_survives_the_repeat_cooldown(self):
        """A hazard that swings back across the track inside the cooldown is
        when the correction matters most; only the spacing guard applies."""
        with self._coach_clock(100.0, 103.0):
            self.assertTrue(self.coach.debounced_alert("No right!", urgent=True))
            self.assertTrue(self.coach.debounced_alert("No right!", urgent=True))

        self.coach.clear_caches()
        with self._coach_clock(100.0, 103.0):
            self.assertTrue(self.coach.debounced_alert("Go left!"))
            self.assertFalse(self.coach.debounced_alert("Go left!"))

    def test_urgent_correction_still_respects_spacing(self):
        with self._coach_clock(100.0, 100.5):
            self.assertTrue(self.coach.debounced_alert("No right!", urgent=True))
            self.assertFalse(self.coach.debounced_alert("No right!", urgent=True))


class TestTrafficThreatWiring(unittest.TestCase):
    """Drives the real _update_traffic_threats, which nothing else covers: the
    plan logic is unit-tested above, but a mistake in how the coach feeds it
    would only ever surface mid-race."""

    SEGMENT_COUNT = 60

    def setUp(self):
        self.mock_voice = MagicMock()
        self.coach = TrafficCoach(voice=self.mock_voice)

    def _reference_lap(self):
        segments = []
        for index in range(self.SEGMENT_COUNT):
            segment = MagicMock()
            segment.index = index
            # 10 m segments at 36 kph: a tenth of a second each, so segment
            # count doubles as a time window in tenths.
            segment.elapsed_time = index * 100.0
            segment.speed = 36.0
            segment.d_v = 0.0
            segment.position = MagicMock(x=float(index * 10), z=0.0)
            # Heading +x, the driver's left is -z (see SegmentSample._calculate_angle).
            segment.normal_dx = 0.0
            segment.normal_dz = -1.0
            segments.append(segment)
        for index, segment in enumerate(segments):
            segment.next_segment = segments[(index + 1) % self.SEGMENT_COUNT]
        lap = MagicMock(spec=SegmentedLap)
        lap.segments = segments
        lap.populated = True
        lap.lap_time = self.SEGMENT_COUNT * 0.1
        lap.get_sector_benchmark_at_distance.return_value = None
        return lap

    def _stopped_car(self, driver_id, lateral_offset_m, segment_index):
        car = MagicMock(spec=DriverTelemetry)
        car.driver_id = driver_id
        car.is_player = False
        car.is_in_pit = False
        car.speed_kph = 0.0
        car.velocity_x = 0.0
        car.velocity_z = 0.0
        car.lap_distance_meters = float(segment_index * 10)
        car.position_x = float(segment_index * 10)
        car.position_z = lateral_offset_m
        return car

    def _run_frame(self, cars, segment_of):
        track = MagicMock()
        track.layoutLength = float(self.SEGMENT_COUNT * 10)
        track.populated = True

        player = MagicMock(spec=DriverTelemetry)
        player.driver_id = "player"
        player.is_player = True
        player.is_in_pit = False
        player.speed_kph = 36.0
        player.lap_distance_meters = 0.0

        segment_of = dict(segment_of, player=0)
        drivers = MagicMock(spec=DriverRegistry)
        drivers.__len__.return_value = len(cars) + 1
        drivers.get_driver_segment.side_effect = lambda driver_id: segment_of[driver_id]
        drivers.get_between_segments.return_value = list(cars)
        drivers.get.side_effect = lambda driver_id: {c.driver_id: c for c in cars}.get(
            driver_id
        )
        drivers.player_has_reached_timed_track.return_value = True

        self.mock_voice.reset_mock()
        self.coach.last_alert = ""
        self.coach.last_alert_time = 0
        self.coach.alert_history.clear()
        reference_lap = self._reference_lap()
        self.coach._update_traffic_threats(track, reference_lap, drivers, player)
        if not self.mock_voice.alert.called:
            return None
        return self.mock_voice.alert.call_args[0][0]

    def test_a_stopped_car_that_slides_across_the_track_is_corrected(self):
        """End to end: same car, same place, other side of the road."""
        first = self._run_frame(
            [self._stopped_car("car_a", 4.0, 20)], {"car_a": 20}
        )
        self.assertEqual(first, "Go left!")

        correction = self._run_frame(
            [self._stopped_car("car_a", -4.0, 20)], {"car_a": 20}
        )
        self.assertEqual(correction, "No right!")

    def test_two_accidents_a_second_apart_are_chained(self):
        """Segment 15 is 1.5 s ahead and segment 30 is 3.0 s ahead: far enough
        apart to be two incidents the driver takes one after the other."""
        message = self._run_frame(
            [
                self._stopped_car("car_a", 4.0, 15),
                self._stopped_car("car_b", -4.0, 30),
            ],
            {"car_a": 15, "car_b": 30},
        )
        self.assertEqual(message, "Go left then right!")

    def test_two_cars_in_one_accident_keep_the_single_incident_rules(self):
        message = self._run_frame(
            [
                self._stopped_car("car_a", 4.0, 20),
                self._stopped_car("car_b", -4.0, 22),
                self._stopped_car("car_c", 0.0, 24),
            ],
            {"car_a": 20, "car_b": 22, "car_c": 24},
        )
        self.assertEqual(message, "Brake!")


class TestTrafficLaneHysteresis(unittest.TestCase):
    def test_side_lane_is_held_until_the_car_clears_the_threshold(self):
        """Jitter on the 3 m line would otherwise flip the recommended lane and
        talk over the driver every couple of seconds."""
        from coaching.traffic_manager_helpers import _lane_from_offset

        self.assertEqual(_lane_from_offset(2.9, 3.0, "left", 1.0), "left")
        self.assertEqual(_lane_from_offset(1.9, 3.0, "left", 1.0), "center")
        self.assertEqual(_lane_from_offset(2.9, 3.0, None, 1.0), "center")
        self.assertEqual(_lane_from_offset(-2.9, 3.0, "right", 1.0), "right")

    def test_classification_without_memory_is_unchanged(self):
        from coaching.traffic_manager_helpers import _lane_from_offset

        self.assertEqual(_lane_from_offset(3.0, 3.0), "left")
        self.assertEqual(_lane_from_offset(-3.0, 3.0), "right")
        self.assertEqual(_lane_from_offset(0.0, 3.0), "center")


class TestPitPlanner(unittest.TestCase):
    def setUp(self):
        self.mock_voice = MagicMock()
        # Mock DatabaseManager used in __init__
        with patch('storage.database.DatabaseManager.get_instance') as mock_db_instance:
             self.mock_db = MagicMock()
             self.mock_db.load_best_player_lap.return_value = None
             mock_db_instance.return_value = self.mock_db
             self.coach = PitPlanner(voice=self.mock_voice)

    def test_initial_strategy_calculation(self):
        session_info = MagicMock(spec=TelemetrySession)
        session_info.status = SessionStatus.RACE
        session_info.race_type = RaceType.LAP
        session_info.session_total = 50
        session_info.overloaded_session_total = None
        session_info.player_car_name = "Ferrari"
        session_info.simulator_name = "AC"
        session_info.track_name = "Monza"
        session_info.track_wetness_bucket = 0
        session_info.track_temp_bucket = 0
        # A real value, not the MagicMock a spec'd mock hands out: the weather
        # gate range-checks the raw percent, and None is the honest reading for
        # a producer that has no raw wetness signal.
        session_info.track_wetness_percent = None
        session_info.session_progress = 0.0
        session_info.player_compound = json.dumps(
            {wheel: "Soft" for wheel in ("fl", "fr", "rl", "rr")}, sort_keys=True
        )

        track_info = MagicMock(spec=SegmentedTrack)

        # Mock connector using a subclass to satisfy isinstance check
        class MockConnector(TrackingConnector):
            def __init__(self):
                pass
            def update_state(self):
                pass
            def get_session_status(self):
                pass

        # Set session info
        self.coach.on_session_change(session_info, track_info, "start")

        # Mock DB response for lap boundaries
        self.mock_db.get_lap_boundaries.return_value = [
            {"fuel_capacity_liters": 100.0, "start_in_pit": False, "end_in_pit": False,
             "start_frame": {"fuel_capacity_liters": 100.0}, "end_frame": {"fuel_capacity_liters": 100.0},
             "tyre_compound": "Soft", "tyre_age_laps": 1.0, "lap_time_seconds": 90.0, "fuel_used_liters": 2.0}
        ]

        # Mock find_optimal_pit_strategy (since it's complex)
        with patch('coaching.pit_planner.find_optimal_pit_strategy') as mock_find_opt:
            mock_strategy = MagicMock()
            mock_strategy.stints = [MagicMock(start_fuel_liters=50, compound="Soft", tyre_change_mode=1, is_tyre_change_stop=True)]
            # A stop is still required, so a mid-race calc has something actionable
            # to announce (a no-stop plan stays silent by design).
            mock_strategy.pit_stops = 1
            mock_find_opt.return_value = StrategyForecast(strategy=mock_strategy, envelopes={})

            # Trigger strategy calculation
            self.coach.request_initial_strategy(None)

            # The PLAN is built without telemetry but NOT announced yet: with
            # no player frame there is no way to tell a grid from lap thirty.
            self.assertIsNotNone(self.coach.current_strategy)
            self.mock_voice.speak.assert_not_called()
            self.assertFalse(self.coach.strategy_alerted)

            # The first frame that can answer delivers the grid instruction
            # rather than the mid-race recap.
            player = MagicMock(spec=PlayerTelemetry)
            player.lap_number = 1
            player.fuel_liters = 40.0
            self.coach.request_initial_strategy(player)
            self.mock_voice.speak.assert_called()
            self.assertIn(
                "LOAD",
                " ".join(str(c.args[0]) for c in self.mock_voice.speak.call_args_list),
            )

    def test_in_progress_strategy_check(self):
        strategy = MagicMock()
        stint = MagicMock()
        stint.fuel_per_lap = 2.0
        stint.start_fuel_liters = 50.0
        stint.laps = 20
        strategy.stints = [stint]
        # Real int, per the RaceStrategy contract: _has_immediate_stop
        # compares pit_stops against the stint count.
        strategy.pit_stops = 0
        self.coach.current_strategy = strategy
        self.coach._current_stint_start_lap = 0
        self.coach.session_info = MagicMock(spec=TelemetrySession)
        self.coach.session_info.status = SessionStatus.RACE

        self.coach.session_info.overloaded_session_total = 20
        self.coach.session_info.race_type = RaceType.LAP
        self.coach.session_info.player_car_name = "Car"
        self.coach.session_info.simulator_name = "Sim"
        self.coach.session_info.track_name = "Track"
        self.coach.session_info.track_wetness_bucket = 0
        self.coach.session_info.track_temp_bucket = 0

        # Player telemetry
        player = MagicMock(spec=PlayerTelemetry)
        player.fuel_liters = 3.0 # Low fuel!
        player.lap_number = 18

        # Mock DB response
        self.mock_db.get_lap_boundaries.return_value = [
             {"fuel_capacity_liters": 100.0, "start_in_pit": False, "end_in_pit": False,
             "start_frame": {"fuel_capacity_liters": 100.0}, "end_frame": {"fuel_capacity_liters": 100.0},
             "tyre_compound": "Soft", "tyre_age_laps": 1.0, "lap_time_seconds": 90.0, "fuel_used_liters": 2.0}
        ]

        with patch('coaching.pit_planner.find_optimal_pit_strategy') as mock_find:
             mock_find.return_value = StrategyForecast(strategy=MagicMock(), envelopes={})

             # Trigger check via lap completion
             track_info = MagicMock()
             drivers = MagicMock()
             self.coach.on_player_lap_completed(track_info, None, player, drivers, None, self.coach.session_info)

             # It should try to recalculate strategy
             mock_find.assert_called()

class TestTelemetryCoach(unittest.TestCase):
    def setUp(self):
        self.coach = TelemetryCoach()

    def test_fastest_lap_capture(self):
        track_info = MagicMock(spec=SegmentedTrack)
        last_lap = MagicMock(spec=SegmentedLap)
        player = MagicMock(spec=PlayerTelemetry)
        drivers = MagicMock(spec=DriverRegistry)
        session = MagicMock(spec=TelemetrySession)
        session.track_name = "Spa"
        session.track_wetness_bucket = 0
        session.track_temp_bucket = 0

        self.coach.on_session_change(session, track_info, "init")

        # Valid lap
        lap_telemetry = MagicMock(spec=PlayerTelemetryLap)
        lap_telemetry.is_complete = True
        lap_telemetry.is_valid = True
        lap_telemetry.lap_time_seconds = 100.0
        lap_telemetry.is_full_coverage = True

        self.coach.on_player_lap_completed(track_info, last_lap, player, drivers, lap_telemetry, session)

        self.assertEqual(self.coach._fastest_lap_time, 100.0)
        self.assertTrue(self.coach.has_fastest_lap_recommendation)

        # Faster lap
        lap_telemetry_2 = MagicMock(spec=PlayerTelemetryLap)
        lap_telemetry_2.is_complete = True
        lap_telemetry_2.is_valid = True
        lap_telemetry_2.lap_time_seconds = 99.0
        lap_telemetry_2.is_full_coverage = True

        self.coach.on_player_lap_completed(track_info, last_lap, player, drivers, lap_telemetry_2, session)

        self.assertEqual(self.coach._fastest_lap_time, 99.0)

    def _make_session(self, track_name="Spa", session_type=SessionType.PRACTICE):
        session = MagicMock(spec=TelemetrySession)
        session.track_name = track_name
        session.status = SessionStatus.of(session_type, SessionStage.RUNNING)
        session.session_type = session_type
        session.track_wetness_bucket = 0
        session.track_temp_bucket = 0
        return session

    def _complete_lap(self, session, lap_time, track_info=None, coach=None):
        coach = coach or self.coach
        track_info = track_info or MagicMock(spec=SegmentedTrack)
        lap_telemetry = MagicMock(spec=PlayerTelemetryLap)
        lap_telemetry.is_complete = True
        lap_telemetry.is_valid = True
        lap_telemetry.is_full_coverage = True
        lap_telemetry.lap_time_seconds = lap_time
        coach.on_player_lap_completed(
            track_info,
            MagicMock(spec=SegmentedLap),
            MagicMock(spec=PlayerTelemetry),
            MagicMock(spec=DriverRegistry),
            lap_telemetry,
            session,
        )
        return lap_telemetry

    def test_laps_survive_session_change_until_replaced(self):
        """The race you just finished stays copyable in the next session."""
        race = self._make_session(session_type=SessionType.RACE)
        self.coach.on_session_change(race, MagicMock(spec=SegmentedTrack), "init")
        race_lap = self._complete_lap(race, 100.0)

        # Race ends, practice loads on the same track.
        practice = self._make_session(session_type=SessionType.PRACTICE)
        self.coach.on_session_change(practice, MagicMock(spec=SegmentedTrack), "session_change", race)

        self.assertTrue(self.coach.has_last_lap_recommendation)
        self.assertTrue(self.coach.has_fastest_lap_recommendation)
        self.assertIs(self.coach._last_lap.telemetry, race_lap)
        self.assertIs(self.coach._fastest_lap.telemetry, race_lap)
        # The retained lap kept the context it was set in, not the new session's.
        self.assertIs(self.coach._fastest_lap.session_info, race)

        # A slower lap in the new session still takes over as its fastest.
        practice_lap = self._complete_lap(practice, 120.0)
        self.assertIs(self.coach._fastest_lap.telemetry, practice_lap)
        self.assertIs(self.coach._fastest_lap.session_info, practice)

    def test_laps_survive_weather_change(self):
        session = self._make_session()
        self.coach.on_session_change(session, MagicMock(spec=SegmentedTrack), "init")
        lap = self._complete_lap(session, 100.0)

        self.coach.on_weather_change(temperature_bucket=2, wetness_bucket=1, current_session=session)

        self.assertTrue(self.coach.has_last_lap_recommendation)
        self.assertIs(self.coach._fastest_lap.telemetry, lap)
        # The dry lap keeps its own buckets so the copied report stays truthful.
        self.assertEqual(self.coach._fastest_lap.wetness_bucket, 0)
        self.assertEqual(self.coach._fastest_lap.temp_bucket, 0)

        slower_wet_lap = self._complete_lap(session, 130.0)
        self.assertIs(self.coach._fastest_lap.telemetry, slower_wet_lap)
        self.assertEqual(self.coach._fastest_lap.wetness_bucket, 1)

    def test_lap_without_reference_is_not_copyable(self):
        """has_* must not promise a report the coach cannot build."""
        session = self._make_session()
        self.coach.on_session_change(session, MagicMock(spec=SegmentedTrack), "init")

        track_info = MagicMock(spec=SegmentedTrack)
        track_info.reference_lap = None
        self._complete_lap(session, 100.0, track_info=track_info)

        self.assertFalse(self.coach.has_last_lap_recommendation)
        self.assertFalse(self.coach.has_fastest_lap_recommendation)
        self.assertEqual(self.coach.last_lap_recommendation, [])

    def test_the_game_context_is_frozen_with_the_lap(self):
        """Quirks describe the moment a lap was set, not the moment it is copied.

        A connector that had not yet seen a tyre-thermals packet when this lap
        ran produced placeholder temperatures *for this lap*; re-asking at copy
        time - after a reload, or against a different game entirely - would
        attach somebody else's caveats to these numbers.
        """
        early = GameContext(game_name="BeamNG.drive", connector="BeamNGConnector")
        later = GameContext(
            game_name="Le Mans Ultimate", connector="LMUConnector", quirks=(GameQuirk("q", "d"),)
        )
        live = [early]
        coach = TelemetryCoach(game_context_provider=lambda: live[0])

        session = self._make_session()
        coach.on_session_change(session, MagicMock(spec=SegmentedTrack), "init")
        self._complete_lap(session, 100.0, coach=coach)

        live[0] = later
        self.assertIs(coach._fastest_lap.game_context, early)

    def test_a_failing_provider_is_loud(self):
        def explode():
            raise RuntimeError("connector went away mid-lap")

        coach = TelemetryCoach(game_context_provider=explode)
        session = self._make_session()
        coach.on_session_change(session, MagicMock(spec=SegmentedTrack), "init")
        with self.assertRaises(RuntimeError):
            self._complete_lap(session, 100.0, coach=coach)
