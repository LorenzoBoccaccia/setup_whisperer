# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for the pre-race strategy grid call, its retries and mid-race weather box calls."""

import json
import unittest
from unittest.mock import MagicMock, patch

from coaching.planner_phase import PlannerPhaseEvent
from coaching.setup_instruction import SetupInstructionEvent
from coaching.pit_planner import (
    PitPlanner,
    StrategyForecast,
    UnestimableDegradation,
)
from models.session import (
    RaceType,
    SessionFlag,
    SessionStage,
    SessionStatus,
    SessionType,
    TelemetrySession,
)
from models.telemetry import PlayerTelemetry
from models.track import SegmentedTrack


def _session(status=SessionStatus.PRE_RACE, session_total=1800.0, **overrides):
    session = MagicMock(spec=TelemetrySession)
    session.status = status
    session.session_id = overrides.pop("session_id", "session-1")
    session.race_type = RaceType.TIME
    session.session_total = session_total
    session.overloaded_session_total = None
    session.session_progress = 0.0
    session.player_car_name = "Porsche 963"
    session.simulator_name = "Le Mans Ultimate"
    session.track_name = "Le Mans"
    session.track_wetness_bucket = 0
    session.track_temp_bucket = 0
    # None is the honest value for a producer with no raw wetness reading, and
    # a real value is required rather than a bare MagicMock because the weather
    # gate range-checks it.
    session.track_wetness_percent = None
    # The tyre physically on the car, absent until the driver takes control.
    # None rather than the spec mock's auto-attribute because a bare MagicMock
    # here reads as "some compound is fitted" and would let a test pass on a
    # value no connector could ever produce.
    session.player_compound = None
    session.flag = SessionFlag.NONE
    for key, value in overrides.items():
        setattr(session, key, value)
    return session


def _fitted(compound):
    """player_compound as the connectors write it: one JSON map of four wheels; the tyre physically on the car."""
    return json.dumps({wheel: compound for wheel in ("fl", "fr", "rl", "rr")},
                      sort_keys=True)


def _lap_record(compound="Soft"):
    return {
        "fuel_capacity_liters": 100.0,
        "start_in_pit": False,
        "end_in_pit": False,
        "start_frame": {"fuel_capacity_liters": 100.0},
        "end_frame": {"fuel_capacity_liters": 100.0},
        "tyre_compound": compound,
        "tyre_age_laps": 1.0,
        "lap_time_seconds": 90.0,
        "fuel_used_liters": 2.0,
    }


_LAP_RECORDS = [_lap_record()]

# The exact line the grid hears when nothing in the history survives the
# weather filter. Pinned as a literal so a reworded briefing is a visible diff
# rather than a silent change to what a driver is told on the grid.
_NO_RACE_DATA_LINE = (
    "No race data for these conditions. Start on wets, minimum fuel for "
    "a short first stint, and I will build the plan from live laps."
)


def _db():
    """A DB double with no stored best lap, so the fuel curve has nothing to fit."""
    db = MagicMock()
    db.load_best_player_lap.return_value = None
    return db


class PreRaceStrategyTests(unittest.TestCase):
    def setUp(self):
        self.voice = MagicMock()
        self.db = _db()
        self.db.get_lap_boundaries.return_value = _LAP_RECORDS
        with patch("storage.database.DatabaseManager.get_instance", return_value=self.db):
            self.planner = PitPlanner(voice=self.voice)
        self.planner.db = self.db
        self.track = MagicMock(spec=SegmentedTrack)

    def _settle_pooled(self):
        """Let the off-thread pooled fit land, as the connector does by driving on."""
        source = self.planner._degradation_source_cache
        if source is None:
            return
        for thread in list(source._refresh_threads.values()):
            thread.join(timeout=10.0)

    def _patched_strategy(self):
        strategy = MagicMock()
        stint = MagicMock(start_fuel_liters=62.0, compound="Soft", tyre_change_mode=1)
        stint.laps = 20
        strategy.stints = [stint]
        strategy.pit_stops = 1
        return strategy

    def test_late_race_length_still_produces_the_grid_call(self):
        """A race length that lands late still produces the grid call."""
        no_length = _session(session_total=None)
        self.planner.on_session_change(no_length, self.track, "new session")
        with patch("coaching.pit_planner.find_optimal_pit_strategy") as find:
            find.return_value = StrategyForecast(strategy=self._patched_strategy(), envelopes={})
            self.assertIsNone(self.planner.request_initial_strategy(None))
        self.voice.speak.assert_not_called()

        # The REST probe answers; the session is re-emitted as an update. The
        # first update spends itself on the cold-model gate - the pooled fit for
        # the compounds in the history is only kicked off here - so the retry
        # this test exists to pin has to survive that deferral too.
        with_length = _session(session_total=1800.0)
        with patch("coaching.pit_planner.find_optimal_pit_strategy") as find:
            find.return_value = StrategyForecast(strategy=self._patched_strategy(), envelopes={})
            self.planner.on_session_update(with_length, self.track, "session_total")
            self._settle_pooled()
            self.planner.on_session_update(with_length, self.track, "session_total")

        self.assertIsNotNone(self.planner.current_strategy)
        spoken = " ".join(str(c.args[0]) for c in self.voice.speak.call_args_list)
        self.assertIn("LOAD", spoken)
        self.assertIn("62", spoken)
        self.assertIn("Soft", spoken)

    def test_a_single_pre_green_length_update_still_produces_the_grid_call(self):
        """A single pre-green length update still produces the grid call."""
        # A source that answers the way the real one does: the first ask for a
        # compound starts the off-thread fit and reports NOT warm, and every ask
        # after that fit has landed reports warm. Asserted against this rather
        # than against a live thread because a real fit over the DB double
        # finishes in microseconds, so whether the gate defers would come down
        # to the test machine's scheduling rather than to the code.
        source = MagicMock()
        asked = set()

        def prewarm(compound):
            already_asked = compound in asked
            asked.add(compound)
            return already_asked

        source.prewarm.side_effect = prewarm

        with patch.object(self.planner, "_pooled_degradation_source", return_value=source), \
                patch("coaching.pit_planner.find_optimal_pit_strategy") as find:
            find.return_value = StrategyForecast(strategy=self._patched_strategy(), envelopes={})
            self.planner.on_session_change(
                _session(session_total=None), self.track, "new session"
            )
            self.planner.on_session_update(
                _session(session_total=1800.0), self.track, "session_total"
            )

        spoken = " ".join(str(c.args[0]) for c in self.voice.speak.call_args_list)
        self.assertIn("LOAD", spoken)
        self.assertIn("62", spoken)
        self.assertIn("Soft", spoken)
        # Spoken while the driver can still act on it, i.e. before green.
        self.assertTrue(self.planner._is_pre_session())

    def test_grid_strategy_needs_no_player_telemetry(self):
        """The grid plan is built from stored lap history and the race length, with no player telemetry."""
        session = _session()
        self.planner.on_session_change(session, self.track, "new session")
        with patch("coaching.pit_planner.find_optimal_pit_strategy") as find:
            find.return_value = StrategyForecast(strategy=self._patched_strategy(), envelopes={})
            strategy = self.planner.request_initial_strategy(None)

        self.assertIsNotNone(strategy)
        # strategy_start_lap must be 0: this is a plan for the grid, not a replan.
        self.assertEqual(self.planner._strategy_base_lap, 0)
        self.voice.speak.assert_called()

    def test_a_race_with_no_pre_stage_still_gets_its_grid_instruction(self):
        """A race with no pre stage still gets its grid instruction at the start of the phase."""
        session = _session(status=SessionStatus.RACE)
        self.planner.on_session_change(session, self.track, "new session")
        player = MagicMock(spec=PlayerTelemetry)
        player.lap_number = 1
        with patch("coaching.pit_planner.find_optimal_pit_strategy") as find:
            find.return_value = StrategyForecast(strategy=self._patched_strategy(), envelopes={})
            self.planner.request_initial_strategy(player)
        spoken = " ".join(str(c.args[0]) for c in self.voice.speak.call_args_list)
        self.assertIn("LOAD", spoken)

    def test_joining_a_race_in_progress_is_still_not_read_the_grid_load(self):
        """Joining a race in progress is not read the grid load."""
        session = _session(status=SessionStatus.RACE, session_progress=1500.0)
        # The replan is built from the rubber actually on the car, so a join
        # legitimately needs to know what is fitted.
        session.player_compound = _fitted("Soft")
        self.planner.on_session_change(session, self.track, "new session")
        player = MagicMock(spec=PlayerTelemetry)
        player.lap_number = 30
        player.fuel_liters = 40.0
        # The replan is patched to return a real plan so the join detection is exercised.
        # Without it the lap-30 path returns None before anything is spoken.
        with patch.object(
            self.planner, "_build_strategy_with_current_fuel"
        ) as replan:
            replan.return_value = self._patched_strategy()
            self.planner.request_initial_strategy(player)
            self.assertTrue(replan.called, "a lap-30 join must take the replan branch")
        spoken = " ".join(str(c.args[0]) for c in self.voice.speak.call_args_list)
        self.assertNotIn("LOAD", spoken)
        self.assertEqual(self.planner._strategy_base_lap, 30)
        self.assertEqual(self.planner._current_stint_start_lap, 30)

    def test_a_session_update_with_no_player_does_not_speak_the_grid_load(self):
        """A session update with no player does not speak the grid load."""
        session = _session(status=SessionStatus.RACE, session_progress=1500.0)
        self.planner.on_session_change(session, self.track, "new session")
        with patch("coaching.pit_planner.find_optimal_pit_strategy") as find:
            find.return_value = StrategyForecast(strategy=self._patched_strategy(), envelopes={})
            self.planner.request_initial_strategy(None)
        spoken = " ".join(str(c.args[0]) for c in self.voice.speak.call_args_list)
        self.assertNotIn("LOAD", spoken)

    def test_an_ac_style_lap_one_join_is_not_mistaken_for_the_grid(self):
        """An AC-style lap-one join is not mistaken for the grid."""
        session = _session(status=SessionStatus.RACE, session_progress=1500.0)
        session.player_compound = _fitted("Soft")
        self.planner.on_session_change(session, self.track, "new session")
        player = MagicMock(spec=PlayerTelemetry)
        player.lap_number = 1
        player.fuel_liters = 38.0
        self.assertFalse(self.planner._at_session_start(player))

    def test_a_true_grid_inside_the_start_grace_keeps_its_instruction(self):
        """A true grid inside the start grace keeps its instruction."""
        session = _session(status=SessionStatus.RACE, session_progress=30.0)
        self.planner.on_session_change(session, self.track, "new session")
        player = MagicMock(spec=PlayerTelemetry)
        player.lap_number = 1
        self.assertTrue(self.planner._at_session_start(player))

    def test_a_multiplier_change_never_crashes_on_an_unset_race_type(self):
        """A multiplier change with an unset race type does not crash."""
        session = _session(status=SessionStatus.PRACTICE)
        session.race_type = None
        session.session_total = None
        self.planner.on_session_change(session, self.track, "new session")
        self.planner.set_multipliers(1.1, 1.0)

    def test_a_lap_race_resolves_the_grid_join_tie_toward_the_grid(self):
        """A lap race resolves the grid/join tie toward the grid."""
        session = _session(status=SessionStatus.RACE, session_progress=1.0)
        session.race_type = RaceType.LAP
        session.session_total = 40.0
        self.planner.on_session_change(session, self.track, "new session")
        player = MagicMock(spec=PlayerTelemetry)
        player.lap_number = 1
        self.assertTrue(self.planner._at_session_start(player))

        # ...and the moment a lap is behind them it is no longer the start.
        # The driver completes a lap, so the planner leaves the garage.
        self.planner._planner_phase.apply(PlannerPhaseEvent.DRIVER_STARTED)
        self.assertFalse(self.planner._at_session_start(player))

    def test_a_lap_race_past_lap_one_is_never_the_start(self):
        session = _session(status=SessionStatus.RACE, session_progress=12.0)
        session.race_type = RaceType.LAP
        session.session_total = 40.0
        self.planner.on_session_change(session, self.track, "new session")
        player = MagicMock(spec=PlayerTelemetry)
        player.lap_number = 12
        self.assertFalse(self.planner._at_session_start(player))

    def test_a_no_pre_stage_start_keeps_its_grid_call_when_the_session_poll_wins(self):
        """A no-pre-stage start keeps its grid call when the session poll arrives first."""
        session = _session(status=SessionStatus.RACE, session_progress=5.0)
        self.planner.on_session_change(session, self.track, "new session")
        with patch("coaching.pit_planner.find_optimal_pit_strategy") as find:
            find.return_value = StrategyForecast(strategy=self._patched_strategy(), envelopes={})
            # The session poll wins the race, with no telemetry to judge from.
            self.planner.on_session_update(session, self.track, "session_total")
            spoken_before = " ".join(
                str(c.args[0]) for c in self.voice.speak.call_args_list
            )
            self.assertEqual(spoken_before, "", "nothing may be said before a frame can judge")
            self.assertFalse(self.planner.strategy_alerted, "the single shot must not be spent")

            # The first frame that can judge speaks, and speaks the right words.
            player = MagicMock(spec=PlayerTelemetry)
            player.lap_number = 1
            self.planner.request_initial_strategy(player)
        spoken = " ".join(str(c.args[0]) for c in self.voice.speak.call_args_list)
        self.assertIn("LOAD", spoken)
        self.assertNotIn("more stop", spoken)

    def test_a_silent_pass_never_retires_the_retry_that_owes_the_grid_call(self):
        """A silent pass never retires the retry that owes the grid call."""
        session = _session(status=SessionStatus.RACE, session_progress=5.0)
        self.planner.on_session_change(session, self.track, "new session")
        with patch("coaching.pit_planner.find_optimal_pit_strategy") as find:
            find.return_value = StrategyForecast(strategy=self._patched_strategy(), envelopes={})
            # The first update spends itself on the cold-model gate, so the plan
            # this test needs published only lands on the pass after the fit.
            self.planner.on_session_update(session, self.track, "session_total")
            self._settle_pooled()
            self.planner.on_session_update(session, self.track, "session_total")
        self.assertIsNotNone(self.planner.current_strategy)
        self.assertFalse(self.planner.strategy_alerted)
        self.assertTrue(self.planner._pending_initial_strategy)

        # The weather turns before the first frame, emptying the history.
        self.db.get_lap_boundaries.return_value = []
        player = MagicMock(spec=PlayerTelemetry)
        player.lap_number = 1
        self.planner.on_player_telemetry_update(
            self.track, player, None, self.planner.session_info
        )

        self.assertFalse(
            self.planner.strategy_alerted, "nothing was said, so nothing may be latched"
        )
        self.assertTrue(
            self.planner._pending_initial_strategy,
            "the retry still owes the driver their grid instruction",
        )

    def test_strategy_is_never_armed_in_practice_or_qualifying(self):
        """No strategy is armed in practice or qualifying."""
        for status in (SessionStatus.PRE_PRACTICE, SessionStatus.PRACTICE,
                       SessionStatus.PRE_QUALIFYING, SessionStatus.QUALIFYING):
            planner_session = _session(status=status)
            self.planner.on_session_change(planner_session, self.track, "new session")
            self.assertFalse(
                self.planner._pending_initial_strategy,
                f"{status.value} must not arm the race-strategy retry",
            )

    def test_strategy_alert_rearms_on_re_entering_a_pre_stage(self):
        """Strategy alert re-arms on re-entering a pre stage."""
        self.planner._setup_instruction.apply(SetupInstructionEvent.ARM)
        self.planner._setup_instruction.apply(SetupInstructionEvent.SPOKEN)
        self.planner.on_session_change(_session(status=SessionStatus.PRE_RACE), self.track, "restart")
        self.assertFalse(self.planner.strategy_alerted)

    def test_checkered_suppresses_forward_looking_guidance(self):
        """The checkered flag suppresses forward-looking guidance."""
        self.planner.on_session_change(_session(status=SessionStatus.RACE_CHECKERED), self.track, "flag")
        self.assertFalse(self.planner._pending_initial_strategy)

    def test_session_end_clears_state_that_would_bleed_into_the_next_session(self):
        """Session end clears state that would bleed into the next session."""
        self.planner.on_session_change(_session(), self.track, "new session")
        with patch("coaching.pit_planner.find_optimal_pit_strategy") as find:
            find.return_value = StrategyForecast(strategy=self._patched_strategy(), envelopes={})
            self.planner.request_initial_strategy(None)
        self.assertIsNotNone(self.planner.current_strategy)
        self.assertTrue(self.planner.strategy_alerted)

        self.planner.on_session_end(_session(), self.track, None)

        self.assertIsNone(self.planner.current_strategy)
        self.assertFalse(self.planner.strategy_alerted)
        self.assertFalse(self.planner._pending_initial_strategy)

    def test_pre_session_gate_reads_the_stage_not_a_per_sim_boolean(self):
        """The pre-session gate reads the stage, not a per-sim boolean."""
        for session_type in SessionType:
            self.planner.session_info = _session(
                status=SessionStatus.of(session_type, SessionStage.PRE)
            )
            self.assertTrue(self.planner._is_pre_session())
            for stage in (SessionStage.RUNNING, SessionStage.CHECKERED):
                self.planner.session_info = _session(
                    status=SessionStatus.of(session_type, stage)
                )
                self.assertFalse(self.planner._is_pre_session())


class RaceWeatherGateTests(unittest.TestCase):
    """The race path's half of the weather gate: compound recommendations respect conditions."""

    def setUp(self):
        self.voice = MagicMock()
        self.db = _db()
        with patch("storage.database.DatabaseManager.get_instance", return_value=self.db):
            self.planner = PitPlanner(voice=self.voice)
        self.planner.db = self.db
        self.track = MagicMock(spec=SegmentedTrack)

    def _strategy(self):
        strategy = MagicMock()
        stint = MagicMock(start_fuel_liters=62.0, compound="Soft", tyre_change_mode=1)
        stint.laps = 20
        strategy.stints = [stint]
        strategy.pit_stops = 1
        return strategy

    def _spoken(self):
        return " ".join(str(c.args[0]) for c in self.voice.speak.call_args_list)

    def test_wet_compound_history_is_not_offered_for_a_dry_race(self):
        """Wet compound history is not offered for a dry race."""
        self.db.get_lap_boundaries.return_value = [
            _lap_record("Soft"),
            _lap_record("Rain (WET)"),
        ]
        self.planner.on_session_change(_session(), self.track, "new session")
        with patch("coaching.pit_planner.find_optimal_pit_strategy") as find:
            find.return_value = StrategyForecast(strategy=self._strategy(), envelopes={})
            self.planner.request_initial_strategy(None)

        searched = find.call_args.args[0]
        self.assertEqual(
            {record["tyre_compound"] for record in searched},
            {"Soft"},
            "the wet-weather laps must never reach the dry-race optimiser",
        )

    def test_all_dry_history_on_a_wet_grid_does_not_crash(self):
        """All-dry history on a wet grid does not crash."""
        self.db.get_lap_boundaries.return_value = [_lap_record("Soft")]
        wet_grid = _session(track_wetness_bucket=2)
        self.planner.on_session_change(wet_grid, self.track, "new session")

        self.assertIsNone(self.planner.request_initial_strategy(None))
        self.assertEqual(self._spoken(), _NO_RACE_DATA_LINE)

    def test_unknown_race_length_stays_silent_rather_than_blaming_the_data(self):
        """An unknown race length stays silent rather than reporting a data gap."""
        self.db.get_lap_boundaries.return_value = [_lap_record("Soft")]
        no_length = _session(session_total=None, track_wetness_bucket=2)
        self.planner.on_session_change(no_length, self.track, "new session")

        self.assertIsNone(self.planner.request_initial_strategy(None))
        self.voice.speak.assert_not_called()

    def test_grid_call_stays_armed_after_the_nodata_line(self):
        """The grid call stays armed after the no-data line."""
        self.db.get_lap_boundaries.return_value = [_lap_record("Soft")]
        self.planner.on_session_change(_session(track_wetness_bucket=2), self.track, "new")
        self.planner.request_initial_strategy(None)
        self.assertFalse(self.planner.strategy_alerted)

        # Wet laps are now on the board: the same session must still get its load.
        self.db.get_lap_boundaries.return_value = [_lap_record("Rain (WET)")]
        with patch("coaching.pit_planner.find_optimal_pit_strategy") as find:
            find.return_value = StrategyForecast(strategy=self._strategy(), envelopes={})
            self.planner.request_initial_strategy(None)

        self.assertTrue(self.planner.strategy_alerted)
        self.assertIn("LOAD", self._spoken())

    def test_the_nodata_line_is_not_repeated_while_the_conditions_hold(self):
        """The no-data line is not repeated while conditions hold."""
        self.db.get_lap_boundaries.return_value = [_lap_record("Soft")]
        self.planner.on_session_change(_session(track_wetness_bucket=2), self.track, "new")
        self.planner.request_initial_strategy(None)
        self.planner.request_initial_strategy(None)
        self.assertEqual(self.voice.speak.call_count, 1)

    def test_a_grid_that_dries_inside_bucket_zero_corrects_the_starting_tyre(self):
        """A grid drying inside bucket zero corrects the starting tyre."""
        self.db.get_lap_boundaries.return_value = []
        damp = _session(track_wetness_percent=22.0)
        self.planner.on_session_change(damp, self.track, "new session")
        self.planner.request_initial_strategy(None)
        self.assertIn("Start on wets", self._spoken())

        # The controller re-runs the strategy on a normal grid action; the
        # session object it hands over carries the drier reading.
        self.planner.session_info = _session(track_wetness_percent=8.0)
        self.planner.request_initial_strategy(None)

        self.assertIn("Start on slicks", self._spoken())


class RaceFitGateTests(unittest.TestCase):
    def setUp(self):
        self.voice = MagicMock()
        self.db = _db()
        self.db.get_lap_boundaries.return_value = _LAP_RECORDS
        with patch("storage.database.DatabaseManager.get_instance", return_value=self.db):
            self.planner = PitPlanner(voice=self.voice)
        self.planner.db = self.db
        self.track = MagicMock(spec=SegmentedTrack)

    def test_race_fit_gate_reads_the_history_not_player_compound(self):
        """The race fit gate reads the history compounds, not player_compound."""
        source = MagicMock()
        source.prewarm.side_effect = lambda compound: compound != "Soft"
        session = _session(player_compound=None)
        self.planner.on_session_change(session, self.track, "new session")

        with patch.object(self.planner, "_pooled_degradation_source", return_value=source), \
                patch.object(self.planner, "_calculate_initial_strategy") as calc:
            self.planner.on_session_update(session, self.track, "session_total")
            calc.assert_not_called()

            # The off-thread fit lands; the next session update goes ahead.
            source.prewarm.side_effect = None
            source.prewarm.return_value = True
            self.planner.on_session_update(session, self.track, "session_total")
            calc.assert_called_once()


class MidRaceConditionsChangeTests(unittest.TestCase):
    """A tyre that has become the wrong tyre is the one mid-race signal a weather change owns."""

    def setUp(self):
        self.voice = MagicMock()
        self.db = _db()
        self.db.get_lap_boundaries.return_value = _LAP_RECORDS
        with patch("storage.database.DatabaseManager.get_instance", return_value=self.db):
            self.planner = PitPlanner(voice=self.voice)
        self.planner.db = self.db
        self.track = MagicMock(spec=SegmentedTrack)
        self.session = _session(status=SessionStatus.RACE)
        self.planner.on_session_change(self.session, self.track, "new session")
        self.voice.reset_mock()

    def _running_on(self, compound, planned=None):
        """Put `compound` on the car, with the plan naming `planned`; planned defaults to the fitted compound."""
        strategy = MagicMock()
        stint = MagicMock(compound=compound if planned is None else planned)
        stint.laps = 30
        strategy.stints = [stint]
        strategy.pit_stops = 0
        self.planner.current_strategy = strategy
        # The planner reads the fitted tyre off the session it is holding -
        # on_weather_change copies the weather ONTO that object rather than
        # replacing it - so the car's rubber belongs there and not on the
        # session the event carries.
        self.planner.session_info.player_compound = (
            _fitted(compound) if compound is not None else None
        )

    def _weather(self, wetness_bucket, temp_bucket=0, percent=None):
        self.planner.on_weather_change(
            temp_bucket,
            wetness_bucket,
            _session(
                status=SessionStatus.RACE,
                track_wetness_bucket=wetness_bucket,
                track_wetness_percent=percent,
            ),
        )

    def _spoken(self):
        return [str(c.args[0]) for c in self.voice.speak.call_args_list]

    def test_rain_on_slicks_calls_the_box(self):
        """Rain on slicks calls the box."""
        self._running_on("Soft")
        self._weather(2)
        self.assertEqual(self._spoken(), ["Conditions changed. Box for wet tyres."])

    def test_a_drying_track_on_wets_calls_the_box(self):
        self._running_on("Rain (WET)")
        self._weather(0)
        self.assertEqual(self._spoken(), ["Conditions changed. Box for dry tyres."])

    def test_a_tyre_that_is_still_right_says_nothing(self):
        """A weather tick leaving the fitted tyre admissible is silent."""
        self._running_on("Soft")
        self._weather(0, temp_bucket=1)
        self.voice.speak.assert_not_called()

    def test_the_driver_who_already_boxed_for_wets_is_not_told_to_box(self):
        """The tyre judged is the one on the car, not the one named in the plan."""
        self._running_on("Rain (WET)", planned="Soft")
        self._weather(2, percent=80.0)
        self.voice.speak.assert_not_called()

    def test_the_box_call_is_not_repeated_on_a_temperature_only_tick(self):
        """A temperature-only tick does not repeat the box call."""
        self._running_on("Soft")
        self._weather(2)
        self._weather(2, temp_bucket=1)
        self.assertEqual(self.voice.speak.call_count, 1)

    def test_a_track_that_dries_and_rains_again_calls_the_box_twice(self):
        """A track that dries and rains again calls the box twice."""
        self._running_on("Soft")
        self._weather(2)
        self._running_on("Rain (WET)")
        self._weather(0)
        self._running_on("Soft")
        self._weather(2)
        self.assertEqual(
            self._spoken(),
            [
                "Conditions changed. Box for wet tyres.",
                "Conditions changed. Box for dry tyres.",
                "Conditions changed. Box for wet tyres.",
            ],
        )

    def test_rain_that_only_intensifies_does_not_repeat_the_box_call(self):
        """Rain that only intensifies does not repeat the box call."""
        self._running_on("Soft")
        self._weather(2, percent=55.0)
        self._weather(3, percent=80.0)

        self.assertEqual(self._spoken(), ["Conditions changed. Box for wet tyres."])

    def test_a_percent_drifting_inside_one_bucket_does_not_re_arm_the_box_call(self):
        """A percent drifting inside one bucket does not re-arm the box call."""
        self._running_on("Rain (WET)")
        self._weather(0, temp_bucket=0, percent=10.0)   # dry: wets are wrong
        self._weather(0, temp_bucket=1, percent=20.0)   # damp: wets admissible
        self._weather(0, temp_bucket=2, percent=10.0)   # dry again, same tyre

        self.assertEqual(self._spoken(), ["Conditions changed. Box for dry tyres."])

    def test_the_third_call_survives_when_the_driver_actually_changed_tyres(self):
        """The third call survives when the driver changes tyres."""
        self._running_on("Soft")
        self._weather(2, percent=80.0)
        self._running_on("Rain (WET)")
        self._weather(2, percent=80.0)                  # complied: key dropped
        self._weather(0, percent=5.0)
        self._running_on("Soft")
        self._weather(0, percent=5.0)                   # complied again
        self._weather(2, percent=80.0)

        self.assertEqual(
            self._spoken(),
            [
                "Conditions changed. Box for wet tyres.",
                "Conditions changed. Box for dry tyres.",
                "Conditions changed. Box for wet tyres.",
            ],
        )

    def test_easing_rain_does_not_repeat_the_box_call_either(self):
        """Easing rain does not repeat the box call."""
        self._running_on("Soft")
        self._weather(3, percent=80.0)
        self._weather(2, percent=55.0)

        self.assertEqual(self._spoken(), ["Conditions changed. Box for wet tyres."])

    def test_nothing_is_said_while_no_tyre_has_been_reported(self):
        """Nothing is said while no tyre has been reported."""
        self._running_on(None)
        self._weather(2)
        self.voice.speak.assert_not_called()

    def test_no_strategy_means_no_box_call(self):
        """No strategy means no box call."""
        self.planner.current_strategy = None
        self.planner.on_weather_change(0, 2, _session(status=SessionStatus.RACE,
                                                      track_wetness_bucket=2))
        self.voice.speak.assert_not_called()

    def test_the_checkered_flag_silences_the_box_call(self):
        """The checkered flag silences the box call."""
        self._running_on("Soft")
        self.planner.session_info = _session(status=SessionStatus.RACE_CHECKERED)
        self.planner.on_weather_change(
            0, 2, _session(status=SessionStatus.RACE_CHECKERED, track_wetness_bucket=2)
        )
        self.voice.speak.assert_not_called()

    def test_the_driver_who_ignores_the_call_is_told_again_when_the_rain_returns(self):
        """A driver who ignores the call is told again when the rain returns."""
        self._running_on("Soft")
        self._weather(2, percent=80.0)   # rain: box for wets
        self._weather(0, percent=5.0)    # dries out, still on slicks: silent
        self._weather(2, percent=80.0)   # rains again, STILL on slicks
        self.assertEqual(
            self._spoken(),
            [
                "Conditions changed. Box for wet tyres.",
                "Conditions changed. Box for wet tyres.",
            ],
        )

    def test_complying_inside_the_damp_band_still_earns_a_call_when_rain_returns(self):
        """Complying inside the damp band still earns a call when rain returns."""
        self._running_on("Soft")
        self._weather(2, percent=80.0)          # rain: box for wets
        self._running_on("Rain (WET)")          # driver complies...
        self._weather(1, percent=30.0)          # ...but inside the ambiguous band
        self._running_on("Soft")                # and swaps back as it dries
        self._weather(1, percent=20.0)          # still ambiguous: silent
        self._weather(2, percent=80.0)          # decisive rain again, on slicks
        self.assertEqual(
            self._spoken(),
            [
                "Conditions changed. Box for wet tyres.",
                "Conditions changed. Box for wet tyres.",
            ],
        )


class UnestimableDegradationGridCallTests(unittest.TestCase):
    """When only the wear estimate fails, the driver still gets their fuel."""

    def setUp(self):
        self.voice = MagicMock()
        self.db = _db()
        self.db.get_lap_boundaries.return_value = _LAP_RECORDS
        with patch("storage.database.DatabaseManager.get_instance", return_value=self.db):
            self.planner = PitPlanner(voice=self.voice)
        self.planner.db = self.db
        self.track = MagicMock(spec=SegmentedTrack)

    def _doubt(self):
        return UnestimableDegradation(
            compound="Soft",
            fuel_per_lap_liters=2.5,
            race_laps=20,
            uncertainty_seconds=190.0,
            pit_stop_seconds=80.0,
        )

    def _drive_grid(self):
        with patch("coaching.pit_planner.find_optimal_pit_strategy") as find:
            find.return_value = StrategyForecast(
                strategy=None, envelopes={}, unestimable=self._doubt()
            )
            self.planner.on_session_change(
                _session(session_total=None), self.track, "new session"
            )
            self.planner.on_session_update(
                _session(session_total=1800.0), self.track, "session_total"
            )
            self._settle()
            self.planner.on_session_update(
                _session(session_total=1800.0), self.track, "session_total"
            )

    def _settle(self):
        source = self.planner._degradation_source_cache
        if source is None:
            return
        for thread in list(source._refresh_threads.values()):
            thread.join(timeout=10.0)

    def _spoken(self):
        return " ".join(str(c.args[0]) for c in self.voice.speak.call_args_list)

    def test_fuel_is_given_and_the_stop_count_is_refused(self):
        self._drive_grid()
        spoken = self._spoken()
        self.assertIn("LOAD", spoken)
        # 20 laps x 2.5 L/lap, plus the two grid contingency laps.
        self.assertIn("53 LITER", spoken)
        self.assertIn("Soft", spoken)
        self.assertIn("Unable to estimate stops", spoken)
        self.assertNotIn("STOPS TOTAL", spoken)

    def test_no_strategy_is_published(self):
        # A stop count nobody could estimate must not reach the overlay's "pit
        # in N laps" forecast or the box calls by the back door.
        self._drive_grid()
        self.assertIsNone(self.planner.current_strategy)

    def test_the_setup_instruction_is_discharged(self):
        # The load IS final - it is sized to the whole race - so a later plan
        # cannot improve on a tank the driver has already filled. Leaving the
        # obligation owed would talk over them next lap with the same number.
        self._drive_grid()
        self.assertFalse(self.planner._setup_instruction.is_owed)

    def test_it_is_said_once_per_session(self):
        # No strategy is ever published here, so the "plan exists" guard that
        # closes the retry loop for a normal grid call cannot close this one.
        # Only the discharged instruction stops it repeating every update.
        self._drive_grid()
        with patch("coaching.pit_planner.find_optimal_pit_strategy") as find:
            find.return_value = StrategyForecast(
                strategy=None, envelopes={}, unestimable=self._doubt()
            )
            for _ in range(3):
                self.planner.on_session_update(
                    _session(session_total=1800.0), self.track, "session_total"
                )
        said = [c for c in self.voice.speak.call_args_list if "LOAD" in str(c.args[0])]
        self.assertEqual(len(said), 1)


if __name__ == "__main__":
    unittest.main()
