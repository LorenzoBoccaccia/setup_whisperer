# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""The pre-session briefing seam: dispatcher, dedup channels and the fit gate.

Fixtures pass a MagicMock(spec=TelemetrySession) with real values into the hook; the session carries a real track length and the DB double answers the lap-sample readers."""

import math
import re
import threading
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from coaching import pit_planner
from coaching.pit_planner import (
    BRIEFING_CHANNEL_PRACTICE,
    BRIEFING_CHANNEL_QUALIFYING,
    PitPlanner,
)
from coaching.session_length import resolve_session_length
from coaching.strategy_config import DEFAULT_STRATEGY_PARAMETERS
from models.session import (
    RaceType,
    SessionFlag,
    SessionStatus,
    TelemetrySession,
)
from models.telemetry import PlayerTelemetry
from models.track import SegmentedTrack

W = DEFAULT_STRATEGY_PARAMETERS.FUEL_LAP_TIME_PENALTY_PER_LITER


def _session(status=SessionStatus.PRE_QUALIFYING, session_total=1800.0, **overrides):
    session = MagicMock(spec=TelemetrySession)
    session.status = status
    session.session_id = overrides.pop("session_id", "session-1")
    session.race_type = RaceType.TIME
    session.session_total = session_total
    session.overloaded_session_total = None
    session.session_progress = 0.0
    session.player_car_name = "Porsche 963"
    session.player_car_class = "Hypercar"
    session.player_compound = None
    session.simulator_name = "Le Mans Ultimate"
    session.track_name = "Le Mans"
    # A real number, not a MagicMock: without a usable track length the pooled
    # degradation source declines to pool at all, so every assertion about the
    # fit gate below would pass without the gate ever being reached.
    session.track_length_meters = 4500.0
    session.track_wetness_bucket = 0
    session.track_temp_bucket = 0
    session.track_wetness_percent = None
    session.flag = SessionFlag.NONE
    for key, value in overrides.items():
        setattr(session, key, value)
    return session


def _boundary_record(compound, tyre_age, lap_time, fuel_onboard, *, record_id):
    return {
        "id": record_id,
        "tyre_compound": compound,
        "tyre_age_laps": tyre_age,
        "lap_time_seconds": lap_time,
        "fuel_used_liters": 2.5,
        "is_valid": True,
        "start_in_pit": False,
        "end_in_pit": False,
        "fuel_capacity_liters": 100.0,
        "start_frame": {"fuel_liters": fuel_onboard, "fuel_capacity_liters": 100.0},
        "end_frame": {"fuel_liters": fuel_onboard, "fuel_capacity_liters": 100.0},
    }


def _rich_compound_records(compound, *, tau0, k, n_laps, seed, stint=12, start_id=0):
    """Enough clean laps for the local frontier fit to be satisfied.

    Lap times are stored raw (fuel-loaded), as build_frontier_curves un-corrects them by the mean fuel onboard."""
    rng = np.random.default_rng(seed)
    records = []
    for i in range(n_laps):
        age = float(i % stint)
        fuel = 80.0 - age * 2.0
        corrected = tau0 + k * age + abs(rng.normal(0, 0.18)) + rng.normal(0, 0.07)
        raw = corrected * (1.0 + W * fuel)
        records.append(_boundary_record(compound, age, raw, fuel, record_id=start_id + i))
    return records


def _briefing_db(fit_released, boundaries=()):
    """A DB double that answers both readers the briefing path touches.

    fit_released pins a background fit in flight so the deferral is observable."""
    db = MagicMock()
    db.get_lap_boundaries.return_value = list(boundaries)
    db.get_track_lap_samples.return_value = []
    db.get_global_lap_samples.side_effect = lambda *args, **kwargs: (
        fit_released.wait(timeout=10.0) and []
    ) or []
    db.get_lap_sample_track_summaries.return_value = []
    db.count_lap_samples.return_value = 0
    db.seed_lap_samples_from_race_stints.return_value = 0
    db.lap_sample_generation = 0
    db.load_best_player_lap.return_value = None
    return db


class _BriefingCase(unittest.TestCase):
    """Shared harness: a planner whose pooled fits can be waited out."""

    def setUp(self):
        # Released by default: only the two gate tests care about catching the
        # fit mid-flight, and every other test just wants the model in hand.
        self.fit_released = threading.Event()
        self.fit_released.set()
        self.db = _briefing_db(self.fit_released)
        self.planner, self.voice = self._new_planner()
        self.track = MagicMock(spec=SegmentedTrack)

    def _new_planner(self):
        """A planner and its own voice, over the shared DB double.

        A second planner exists so the in-session and pre-session qualifying entry points can be driven against each other; they share one dedup channel per planner."""
        voice = MagicMock()
        with patch("storage.database.DatabaseManager.get_instance", return_value=self.db):
            planner = PitPlanner(voice=voice)
        planner.db = self.db
        return planner, voice

    def _hold_fit(self):
        """Freeze every pooled fit mid-flight until _settle releases it."""
        self.fit_released.clear()

    def _settle(self, planner=None):
        """Release and wait out every background fit the briefing reads."""
        planner = planner or self.planner
        self.fit_released.set()
        self.assertTrue(planner._briefing_frontiers.wait_until_idle(timeout=10.0))
        self._settle_pooled(planner)

    def _settle_pooled(self, planner):
        source = planner._degradation_source_cache
        if source is None:
            return
        for thread in list(source._refresh_threads.values()):
            thread.join(timeout=10.0)

    def _spoken(self, voice=None):
        return " ".join(
            str(call.args[0]) for call in (voice or self.voice).speak.call_args_list
        )

    @staticmethod
    def _patched_fit_frontier(before_fit):
        """fit_frontier patched to call ``before_fit`` first, on whichever thread fits."""
        real_fit_frontier = pit_planner.fit_frontier

        def fit_frontier(*args, **kwargs):
            before_fit()
            return real_fit_frontier(*args, **kwargs)

        return patch("coaching.pit_planner.fit_frontier", side_effect=fit_frontier)

    def _lap_history(self):
        records = _rich_compound_records("Soft", tau0=90.0, k=0.10, n_laps=60, seed=1)
        records += _rich_compound_records(
            "Hard", tau0=92.0, k=0.05, n_laps=60, seed=2, start_id=100
        )
        self.db.get_lap_boundaries.return_value = records
        return records


class QualifyingBriefingTests(_BriefingCase):
    """What the driver is told in the qualifying garage."""

    def test_session_update_in_pre_qualifying_names_the_fastest_tyre_and_a_fuel_load(self):
        """The briefing names the fastest tyre and gives a fuel load sized to the recommended run."""
        self._lap_history()

        self.planner.on_session_update(_session(), self.track, "session_total")
        self._settle()
        self.planner.on_session_update(_session(), self.track, "session_total")

        self.assertEqual(self.voice.speak.call_count, 1)
        spoken = self._spoken()
        self.assertIn("Qualifying plan", spoken)
        self.assertIn("Soft", spoken)
        self.assertNotIn("Hard", spoken)
        self.assertIn("liters", spoken.lower())

    def test_session_update_in_pre_qualifying_with_no_laps_asks_for_a_run(self):
        """With no laps stored, the briefing asks for a run with the zero-data wording preserved."""
        self.db.get_lap_boundaries.return_value = []

        self.planner.on_session_update(_session(), self.track, "session_total")
        self._settle()
        self.planner.on_session_update(_session(), self.track, "session_total")

        self.assertEqual(self.voice.speak.call_count, 1)
        self.assertIn("Not enough data to choose a qualifying tyre yet.", self._spoken())

    def test_identical_update_does_not_respeak(self):
        """An identical update does not re-speak the briefing."""
        self._lap_history()

        self.planner.on_session_update(_session(), self.track, "session_total")
        self._settle()
        self.planner.on_session_update(_session(), self.track, "status")
        self.planner.on_session_update(_session(), self.track, "status")

        self.assertEqual(self.voice.speak.call_count, 1)

    def test_session_change_into_pre_qualifying_now_briefs(self):
        """Entering pre-qualifying via on_session_change briefs the driver."""
        self._lap_history()

        self.planner.on_session_change(_session(), self.track, "new session")
        self._settle()
        self.planner.on_session_update(_session(), self.track, "session_total")

        self.assertEqual(self.voice.speak.call_count, 1)
        self.assertIn("Qualifying plan", self._spoken())

    def test_unknown_length_is_silent_then_speaks_when_session_total_arrives(self):
        """An unknown length in the pre stage is silent until session_total arrives."""
        self._lap_history()

        self.planner.on_session_update(
            _session(session_total=None), self.track, "status"
        )
        self._settle()
        self.planner.on_session_update(
            _session(session_total=None), self.track, "status"
        )
        self.voice.speak.assert_not_called()

        self.planner.on_session_update(_session(session_total=1800.0), self.track, "session_total")

        self.assertEqual(self.voice.speak.call_count, 1)
        self.assertIn("Qualifying plan", self._spoken())

    def test_running_session_fallback_speaks_once_when_no_pre_stage_was_visited(self):
        """A running session with no pre stage gets one briefing via the fallback."""
        self._lap_history()
        running = _session(status=SessionStatus.QUALIFYING)

        self.planner.on_session_update(running, self.track, "status")
        self._settle()
        self.planner.on_session_update(running, self.track, "status")
        self.planner.on_session_update(running, self.track, "status")

        self.assertEqual(self.voice.speak.call_count, 1)
        self.assertIn("Qualifying plan", self._spoken())

    def test_quali_fuel_now_covers_the_in_lap(self):
        """The qualifying fuel load covers the out-lap and the in-lap."""
        self._lap_history()

        self.planner.on_session_update(_session(), self.track, "session_total")
        self._settle()
        self.planner.on_session_update(_session(), self.track, "session_total")

        spoken = self._spoken()
        flying_laps = int(re.search(r"Run (\d+) flying", spoken).group(1))
        liters = int(re.search(r"(\d+) liters", spoken).group(1))
        fuel_per_lap = 2.5  # every fixture record burns exactly this

        self.assertEqual(liters, math.ceil(fuel_per_lap * (flying_laps + 2)) + 1)
        self.assertGreater(liters, math.ceil(fuel_per_lap * (flying_laps + 1)) + 1)

    def test_permanently_unknown_length_still_names_a_tyre(self):
        """A permanently unknown length still names the fastest tyre and withholds clock-based numbers."""
        self._lap_history()
        running = _session(status=SessionStatus.QUALIFYING, session_total=None)

        self.planner.on_session_update(running, self.track, "status")
        self._settle()
        self.planner.on_session_update(running, self.track, "status")

        self.assertEqual(self.voice.speak.call_count, 1)
        spoken = self._spoken()
        self.assertIn("Quickest tyre is Soft", spoken)
        self.assertIn("Session length not known yet", spoken)
        # Nothing sized against a clock we do not have.
        self.assertNotIn("liters", spoken.lower())
        self.assertNotIn("flying", spoken.lower())

    def test_a_lap_limited_qualifying_session_is_sized_from_its_lap_count(self):
        """A lap-limited qualifying session is sized from its lap count."""
        self._lap_history()
        lap_limited = _session(race_type=RaceType.LAP, session_total=8.0)

        self.planner.on_session_change(lap_limited, self.track, "new session")
        self._settle()
        self.planner.on_session_update(lap_limited, self.track, "session_total")

        self.assertEqual(self.voice.speak.call_count, 1)
        spoken = self._spoken()
        self.assertIn("Quickest tyre is Soft", spoken)
        self.assertNotIn("Session length not known yet", spoken)
        self.assertIn("liters", spoken.lower())

    def test_a_lap_limited_session_is_sized_from_the_laps_that_are_LEFT(self):
        """A lap-limited session is sized from the laps that are left."""
        self._lap_history()
        fresh = _session(
            status=SessionStatus.QUALIFYING,
            race_type=RaceType.LAP,
            session_total=40.0,
            session_progress=0.0,
        )
        self.planner.on_session_update(fresh, self.track, "status")
        self._settle()
        self.planner.on_session_update(fresh, self.track, "status")
        self.assertIn("Qualifying plan", self._spoken())

        planner, voice = self._new_planner()
        nearly_over = _session(
            status=SessionStatus.QUALIFYING,
            race_type=RaceType.LAP,
            session_total=40.0,
            session_progress=38.0,
        )
        planner.on_session_update(nearly_over, self.track, "status")
        self._settle(planner)
        planner.on_session_update(nearly_over, self.track, "status")

        # Two laps left cannot pay for an out lap, a flying lap and an in lap,
        # so there is no plan to speak - the same answer the time branch gives
        # with two hundred seconds left.
        voice.speak.assert_not_called()

    def test_the_no_data_line_is_superseded_once_the_laps_arrive(self):
        """The no-data placeholder is superseded once laps arrive before the driver runs."""
        self.db.get_lap_boundaries.return_value = []
        running = _session(status=SessionStatus.QUALIFYING)

        self.planner.on_session_update(running, self.track, "status")
        self._settle()
        self.planner.on_session_update(running, self.track, "status")
        self.assertEqual(self.voice.speak.call_count, 1)
        self.assertIn("Not enough data to choose a qualifying tyre yet.", self._spoken())

        # Still nothing on the board: the placeholder must not repeat either.
        self.planner.on_session_update(running, self.track, "status")
        self.assertEqual(self.voice.speak.call_count, 1)

        self._lap_history()
        self.planner.on_session_update(running, self.track, "status")
        self._settle()
        self.planner.on_session_update(running, self.track, "status")

        self.assertEqual(self.voice.speak.call_count, 2)
        self.assertIn("Qualifying plan", self._spoken())

    def test_in_session_qualifying_and_pre_session_qualifying_agree(self):
        """The in-session and pre-session qualifying entry points render identically."""
        self._lap_history()

        self.planner.on_session_update(_session(), self.track, "session_total")
        self._settle()
        self.planner.on_session_update(_session(), self.track, "session_total")
        pre_session = self._spoken()

        in_session_planner, in_session_voice = self._new_planner()
        in_session_planner.session_info = _session(status=SessionStatus.QUALIFYING)
        # The player argument is never read on the qualifying branch - there is
        # nothing left to collect once a qualifying lap is in the bag.
        in_session_planner._update_collection_state(MagicMock())
        self._settle(in_session_planner)
        in_session_planner._update_collection_state(MagicMock())

        self.assertIn("Qualifying plan", pre_session)
        self.assertEqual(self._spoken(in_session_voice), pre_session)


class PracticeBriefingTests(_BriefingCase):
    """What the driver is told in the practice garage."""

    def test_pre_practice_now_reaches_the_planner(self):
        """PRE_PRACTICE reaches the briefing dispatcher."""
        self._lap_history()

        self.planner.on_session_update(
            _session(status=SessionStatus.PRE_PRACTICE), self.track, "status"
        )
        self._settle()
        self.planner.on_session_update(
            _session(status=SessionStatus.PRE_PRACTICE), self.track, "session_total"
        )

        self.assertEqual(self.voice.speak.call_count, 1)
        spoken = self._spoken()
        self.assertIn("Practice plan", spoken)
        self.assertIn("laps on", spoken)

    def test_practice_waits_for_the_session_length_instead_of_contradicting_itself(self):
        """Practice waits for the session length rather than speaking twice."""
        self._lap_history()
        no_length = _session(status=SessionStatus.PRE_PRACTICE, session_total=None)

        self.planner.on_session_change(no_length, self.track, "new session")
        self._settle()
        self.planner.on_session_update(no_length, self.track, "status")
        self.voice.speak.assert_not_called()

        self.planner.on_session_update(
            _session(status=SessionStatus.PRE_PRACTICE, session_total=1800.0),
            self.track,
            "session_total",
        )

        self.assertEqual(self.voice.speak.call_count, 1)
        self.assertIn("Practice plan", self._spoken())

    def test_a_practice_too_short_to_run_is_told_so_not_told_it_is_complete(self):
        """A practice too short for any run is told so, not told it is complete."""
        self._lap_history()
        short = _session(status=SessionStatus.PRE_PRACTICE, session_total=600.0)

        self.planner.on_session_change(short, self.track, "new session")
        self._settle()
        self.planner.on_session_update(short, self.track, "session_total")

        self.assertEqual(self.voice.speak.call_count, 1)
        spoken = self._spoken()
        self.assertNotIn("complete", spoken)
        self.assertIn("not enough session time", spoken)

    def test_a_compound_the_model_cannot_classify_is_never_asked_for_a_run(self):
        """A compound the model cannot classify is never asked for a run."""
        self.db.get_lap_boundaries.return_value = _rich_compound_records(
            "Street (ST)", tau0=95.0, k=0.08, n_laps=60, seed=3
        )

        self.planner.on_session_change(
            _session(status=SessionStatus.PRE_PRACTICE), self.track, "new session"
        )
        self._settle()
        self.planner.on_session_update(
            _session(status=SessionStatus.PRE_PRACTICE), self.track, "session_total"
        )

        self.assertNotIn("Street (ST)", self._spoken())

    def test_practice_and_qualifying_do_not_share_a_dedup_slot(self):
        """Practice and qualifying each own a dedup slot."""
        self._lap_history()

        self.planner.on_session_update(
            _session(status=SessionStatus.PRE_PRACTICE), self.track, "status"
        )
        self._settle()
        self.planner.on_session_update(
            _session(status=SessionStatus.PRE_PRACTICE), self.track, "session_total"
        )
        self.planner.on_session_update(
            _session(status=SessionStatus.PRE_QUALIFYING), self.track, "status"
        )
        self.planner.on_session_update(
            _session(status=SessionStatus.PRE_PRACTICE), self.track, "status"
        )

        self.assertEqual(self.voice.speak.call_count, 2)
        self.assertIn(BRIEFING_CHANNEL_PRACTICE, self.planner._briefing_last_spoken)
        self.assertIn(BRIEFING_CHANNEL_QUALIFYING, self.planner._briefing_last_spoken)


class BriefingGateTests(_BriefingCase):
    """The two gates the briefing shares with the rest of the planner."""

    def test_briefing_defers_until_the_pooled_fit_lands(self):
        """The briefing defers until the pooled fit lands."""
        self._lap_history()
        self._hold_fit()

        self.planner.on_session_change(_session(), self.track, "new session")

        self.voice.speak.assert_not_called()

        self._settle()
        self.planner.on_session_update(_session(), self.track, "session_total")

        self.assertEqual(self.voice.speak.call_count, 1)

    def test_fit_gate_reads_the_compounds_we_will_name_not_player_compound(self):
        """The fit gate reads the compounds the briefing will name, not player_compound."""
        self._lap_history()
        self._hold_fit()
        session = _session(player_compound=None)
        self.planner.session_info = session

        # Gate on player_compound is inert here.
        self.assertFalse(self.planner._pooled_fit_pending(session.player_compound))
        # Gate on the compounds the briefing would name.
        self.assertTrue(self.planner._briefing_fit_pending(["Soft", "Hard"]))
        self._settle()

    def test_weather_change_rearms_the_briefing(self):
        """A weather change re-arms the briefing."""
        self._lap_history()
        session = _session()
        self.planner.on_session_change(session, self.track, "new session")
        self._settle()
        self.planner.on_session_update(session, self.track, "session_total")
        self.assertEqual(self.voice.speak.call_count, 1)

        wet = _session(track_wetness_bucket=2)
        self.planner.on_weather_change(
            temperature_bucket=0, wetness_bucket=2, current_session=wet
        )
        self._settle()
        self.planner.on_session_update(
            _session(track_wetness_bucket=2), self.track, "status"
        )

        self.assertEqual(self.voice.speak.call_count, 2)

    def test_dry_history_is_not_offered_on_a_wet_track(self):
        """Dry history is not offered on a wet track."""
        self._lap_history()
        wet_session = _session(track_wetness_bucket=3)

        self.planner.on_session_update(wet_session, self.track, "status")
        self._settle()
        self.planner.on_session_update(wet_session, self.track, "session_total")

        spoken = self._spoken()
        self.assertNotIn("Soft", spoken)
        self.assertNotIn("Hard", spoken)
        self.assertIn("Not enough data to choose a qualifying tyre yet.", spoken)

    def test_strategy_is_still_never_armed_in_practice_or_qualifying(self):
        """A briefing never arms the race strategy in practice or qualifying."""
        self._lap_history()

        self.planner.on_session_change(
            _session(status=SessionStatus.PRE_PRACTICE), self.track, "new session"
        )
        self._settle()
        self.planner.on_session_update(
            _session(status=SessionStatus.PRE_PRACTICE), self.track, "session_total"
        )

        self.assertFalse(self.planner._pending_initial_strategy)
        self.assertIsNone(self.planner.current_strategy)

    def test_session_end_clears_the_briefing_dedup(self):
        """Session end clears the briefing dedup state."""
        self._lap_history()
        self.planner.on_session_change(_session(), self.track, "new session")
        self._settle()
        self.planner.on_session_update(_session(), self.track, "session_total")
        self.assertIn(BRIEFING_CHANNEL_QUALIFYING, self.planner._briefing_last_spoken)

        self.planner.on_session_end(_session(), self.track)

        self.assertEqual(self.planner._briefing_last_spoken, {})

    def test_checkered_session_is_never_briefed(self):
        """A checkered session is never briefed."""
        self._lap_history()

        self.planner.on_session_update(
            _session(status=SessionStatus.QUALIFYING_CHECKERED), self.track, "status"
        )
        self._settle()
        self.planner.on_session_update(
            _session(status=SessionStatus.QUALIFYING_CHECKERED), self.track, "status"
        )

        self.voice.speak.assert_not_called()


if __name__ == "__main__":
    unittest.main()


class SpentLapSessionTests(_BriefingCase):
    """A lap session that has reached its limit goes quiet, not crash."""

    def _drive(self, progress):
        self._lap_history()
        session = _session(
            status=SessionStatus.QUALIFYING,
            race_type=RaceType.LAP,
            session_total=40.0,
            session_progress=progress,
        )
        self.planner.on_session_change(session, self.track, "new session")
        self.planner.on_session_update(session, self.track, "update")
        self._settle()
        self.planner.on_session_update(session, self.track, "update")
        return self._spoken()

    def test_a_lap_session_past_its_limit_is_silent_rather_than_raising(self):
        """Progress past the total: nothing left to plan, so nothing is said."""
        self.assertEqual(self._drive(45.0), "")

    def test_the_final_lap_still_has_a_lap_to_spend(self):
        """On lap 40 of 40 a full lap is still to be spent."""
        length = resolve_session_length(
            race_type=RaceType.LAP,
            session_total=40.0,
            overloaded_total=None,
            session_progress=40.0,
        )
        self.assertEqual(length.remaining_laps, 1)

    def test_a_timed_session_inside_its_run_out_window_is_silent_not_fatal(self):
        """A timed session inside its run-out window is silent, not fatal."""
        for progress in (1800.0, 1900.0):
            with self.subTest(progress=progress):
                planner, voice = self._new_planner()
                self._lap_history()
                session = _session(
                    status=SessionStatus.QUALIFYING,
                    race_type=RaceType.TIME,
                    session_total=1800.0,
                    session_progress=progress,
                )
                planner.on_session_change(session, self.track, "new session")
                planner.on_session_update(session, self.track, "update")
                self._settle(planner)
                planner.on_session_update(session, self.track, "update")
                self.assertEqual(self._spoken(voice), "")

    def test_a_timed_session_with_time_left_still_speaks(self):
        """The guard must not silence a session that is merely near its end."""
        planner, voice = self._new_planner()
        self._lap_history()
        session = _session(
            status=SessionStatus.PRE_QUALIFYING,
            race_type=RaceType.TIME,
            session_total=1800.0,
            session_progress=0.0,
        )
        planner.on_session_change(session, self.track, "new session")
        planner.on_session_update(session, self.track, "update")
        self._settle(planner)
        planner.on_session_update(session, self.track, "update")
        self.assertIn("Qualifying plan", self._spoken(voice))


class StartupWindowTests(_BriefingCase):
    """A briefing is a startup message, so it belongs at the start of the phase."""

    def _lap(self, planner, lap_number):
        """One completed player lap, as the engineer delivers it."""
        player = MagicMock(spec=PlayerTelemetry)
        player.lap_number = lap_number
        player.tyre_compound = "Soft"
        planner.on_player_lap_completed(
            self.track, MagicMock(), player, [], MagicMock(), planner.session_info
        )

    def test_joining_a_session_already_under_way_still_gets_its_briefing(self):
        """Joining a session already under way still gets its briefing."""
        planner, voice = self._new_planner()
        self._lap_history()
        session = _session(status=SessionStatus.QUALIFYING, session_total=1800.0)
        planner.on_session_change(session, self.track, "new session")
        self._settle(planner)
        planner.on_session_update(session, self.track, "update")
        self.assertIn("Qualifying plan", self._spoken(voice))

    def test_the_placeholder_is_not_upgraded_once_the_driver_is_circulating(self):
        """The placeholder is not upgraded once the driver is circulating."""
        planner, voice = self._new_planner()
        self.db.get_lap_boundaries.return_value = []
        session = _session(status=SessionStatus.QUALIFYING, session_total=1800.0)
        planner.on_session_change(session, self.track, "new session")
        self._settle(planner)
        planner.on_session_update(session, self.track, "update")
        self.assertIn("Not enough data", self._spoken(voice))

        # The driver goes out and their laps fill the model.
        for lap in range(1, 7):
            self._lap(planner, lap)
        self._lap_history()
        self._settle(planner)
        voice.reset_mock()

        planner.on_session_update(session, self.track, "update")
        self._lap(planner, 7)
        self.assertEqual(self._spoken(voice), "")

    def test_the_placeholder_is_still_upgraded_before_the_driver_has_run(self):
        """The placeholder is still upgraded while the driver is in the garage."""
        planner, voice = self._new_planner()
        self.db.get_lap_boundaries.return_value = []
        session = _session(status=SessionStatus.QUALIFYING, session_total=1800.0)
        planner.on_session_change(session, self.track, "new session")
        self._settle(planner)
        planner.on_session_update(session, self.track, "update")
        self.assertIn("Not enough data", self._spoken(voice))

        self._lap_history()
        voice.reset_mock()
        planner.on_session_update(session, self.track, "update")
        self._settle(planner)
        planner.on_session_update(session, self.track, "update")
        self.assertIn("Qualifying plan", self._spoken(voice))

    def test_practice_goes_quiet_the_moment_the_driver_has_run_a_lap(self):
        """Practice goes quiet the moment the driver has run a lap."""
        planner, voice = self._new_planner()
        self.db.get_lap_boundaries.return_value = []
        session = _session(status=SessionStatus.PRACTICE, session_total=3600.0)
        planner.on_session_change(session, self.track, "new session")
        self._settle(planner)
        planner.on_session_update(session, self.track, "update")
        self.assertIn("No lap data", self._spoken(voice))

        # The out lap is completed and the driver's own laps fill the model.
        self._lap(planner, 1)
        self._lap_history()
        self._settle(planner)
        voice.reset_mock()

        planner.on_session_update(session, self.track, "update")
        self.assertEqual(self._spoken(voice), "")

    def test_qualifying_keeps_its_opening_lap_grace(self):
        """Qualifying keeps its opening-lap grace."""
        planner, voice = self._new_planner()
        self._lap_history()
        session = _session(status=SessionStatus.QUALIFYING, session_total=1800.0)
        # The fit is still in flight over the session events, so they deliver
        # nothing - which is the whole reason the per-lap backstop exists.
        self._hold_fit()
        planner.on_session_change(session, self.track, "new session")
        planner.on_session_update(session, self.track, "update")
        self.assertEqual(self._spoken(voice), "")
        self._settle(planner)

        self._lap(planner, 1)
        self.assertIn("Qualifying plan", self._spoken(voice))


class OffThreadFitTests(_BriefingCase):
    """A session change is fanned out on the connector thread, which must never stall on a curve fit."""

    def test_a_session_change_never_fits_a_frontier_on_the_calling_thread(self):
        self._lap_history()
        fitting_threads = []

        with self._patched_fit_frontier(lambda: fitting_threads.append(threading.get_ident())):
            for status in (
                SessionStatus.PRE_PRACTICE,
                SessionStatus.PRE_QUALIFYING,
                SessionStatus.PRE_RACE,
            ):
                planner, _ = self._new_planner()
                planner.on_session_change(_session(status=status), self.track, "new session")
                self._settle(planner)

        self.assertTrue(fitting_threads, "the briefing's frontier fits never ran at all")
        self.assertNotIn(threading.get_ident(), fitting_threads)


class NoPreStageGarageTests(_BriefingCase):
    """The sim reports no pre stage and the driver sits in the garage; player frames still arrive and pick up the deferred briefing."""

    def _ac_practice(self):
        return _session(status=SessionStatus.PRACTICE, session_total=3597.0)

    def _frame(self, planner, session, lap_number=1):
        player = MagicMock(spec=PlayerTelemetry)
        player.lap_number = lap_number
        player.tyre_compound = "Soft"
        planner.on_player_telemetry_update(self.track, player, None, session)

    def test_the_briefing_survives_a_fit_that_lands_after_the_only_session_event(self):
        """The briefing survives a pooled fit landing after the only session event."""
        planner, voice = self._new_planner()
        self._lap_history()
        session = self._ac_practice()

        self._hold_fit()
        planner.on_session_change(session, self.track, "new session")
        self.assertEqual(self._spoken(voice), "", "the fit is in flight, so nothing yet")

        # The fit lands. No session event accompanies it - a garage moves no
        # watched field - so the frames are the only thing left.
        self._settle(planner)
        for _ in range(3):
            self._frame(planner, session)

        self.assertIn("Practice plan", self._spoken(voice))

    def test_the_briefing_survives_a_local_fit_that_lands_after_the_only_session_event(self):
        """The briefing survives local fits landing after the only session event."""
        planner, voice = self._new_planner()
        self._lap_history()
        session = self._ac_practice()
        local_fit_released = threading.Event()

        with self._patched_fit_frontier(lambda: local_fit_released.wait(timeout=10.0)):
            planner.on_session_change(session, self.track, "new session")
            self._settle_pooled(planner)
            self._frame(planner, session)
            self.assertEqual(self._spoken(voice), "", "the local fit is in flight, so nothing yet")

            local_fit_released.set()
            self.assertTrue(planner._briefing_frontiers.wait_until_idle(timeout=10.0))
        for _ in range(3):
            self._frame(planner, session)

        self.assertIn("Practice plan", self._spoken(voice))

    def test_frames_do_not_narrate_once_the_driver_is_circulating(self):
        """Frames do not narrate once the driver is circulating."""
        planner, voice = self._new_planner()
        self._lap_history()
        session = self._ac_practice()

        self._hold_fit()
        planner.on_session_change(session, self.track, "new session")
        self._settle(planner)

        player = MagicMock(spec=PlayerTelemetry)
        player.lap_number = 1
        player.tyre_compound = "Soft"
        planner.on_player_lap_completed(
            self.track, MagicMock(), player, [], MagicMock(), session
        )
        voice.reset_mock()

        for _ in range(3):
            self._frame(planner, session, lap_number=2)
        self.assertEqual(self._spoken(voice), "")

class WeatherRearmTests(_BriefingCase):
    """A weather event that changes no decision does not re-speak the briefing."""

    def _weather(self, planner, session, wetness=0, temp=0):
        planner.on_weather_change(
            temp, wetness,
            _session(
                status=session.status,
                track_wetness_bucket=wetness,
                track_temp_bucket=temp,
            ),
        )

    def test_the_initial_weather_emission_does_not_repeat_the_briefing(self):
        """An initial weather emission with unchanged buckets does not repeat the briefing."""
        planner, voice = self._new_planner()
        self.db.get_lap_boundaries.return_value = []
        session = _session(status=SessionStatus.QUALIFYING, session_total=1800.0)

        planner.on_session_change(session, self.track, "new session")
        self._settle(planner)
        planner.on_session_update(session, self.track, "update")
        spoken_once = voice.speak.call_count
        self.assertEqual(spoken_once, 1, "the briefing lands on the session change")

        self._weather(planner, session, wetness=0, temp=0)
        planner.on_session_update(session, self.track, "update")
        self.assertEqual(voice.speak.call_count, 1, "same conditions, same message, no repeat")

    def test_a_real_conditions_change_still_re_arms_the_briefing(self):
        """A real conditions change re-arms the briefing."""
        planner, voice = self._new_planner()
        self.db.get_lap_boundaries.return_value = []
        session = _session(status=SessionStatus.QUALIFYING, session_total=1800.0)

        planner.on_session_change(session, self.track, "new session")
        self._settle(planner)
        planner.on_session_update(session, self.track, "update")
        voice.reset_mock()

        self._weather(planner, session, wetness=3, temp=0)
        planner.on_session_update(session, self.track, "update")
        self.assertEqual(voice.speak.call_count, 1, "wet track is a new question")
