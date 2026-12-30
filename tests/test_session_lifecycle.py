# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Sim-agnostic tests for the one owner of session lifecycle rules.

The checkered window belongs to the session and lasts as long as the sim reports it finished; the player's own progress never ends a session."""

import unittest

from game_monitor.tracking.session_lifecycle import SessionLifecycle
from models.session.session_models import SessionType
from models.session.session_observation import SessionObservation, SessionRunState
from models.session.session_status import SessionFlag, SessionStage, SessionStatus
from utils.update_rates import TRACKING_LOOP_HZ


def obs(
    key="track_1_local",
    host=None,
    session_type=SessionType.PRACTICE,
    run_state=SessionRunState.RUNNING,
    flag=SessionFlag.GREEN,
    clock=10.0,
    field_max_lap=0,
    player_present=True,
    player_lap_number=0,
    player_in_pit=False,
    player_is_leader=False,
    player_finished=None,
):
    return SessionObservation(
        session_key=key,
        host_key=host,
        session_type=session_type,
        run_state=run_state,
        flag=flag,
        session_clock_s=clock,
        field_max_lap=field_max_lap,
        player_present=player_present,
        player_lap_number=player_lap_number,
        player_in_pit=player_in_pit,
        player_is_leader=player_is_leader,
        player_finished=player_finished,
    )


class SessionStatusCompositionTests(unittest.TestCase):
    def test_every_live_status_round_trips_through_its_factors(self):
        """Every live status round-trips through its declared type and stage."""
        live = [s for s in SessionStatus if s.is_live]
        self.assertEqual(len(live), 9)
        for status in live:
            self.assertIs(SessionStatus.of(status.session_type, status.stage), status)

    def test_every_type_stage_pair_has_a_status(self):
        """Every type/stage pair maps to a status."""
        for session_type in SessionType:
            for stage in SessionStage:
                self.assertTrue(SessionStatus.of(session_type, stage).is_live)

    def test_no_session_refuses_to_name_a_discipline(self):
        """NO_SESSION has no discipline."""
        with self.assertRaises(ValueError):
            SessionStatus.NO_SESSION.session_type
        with self.assertRaises(ValueError):
            SessionStatus.NO_SESSION.stage
        self.assertFalse(SessionStatus.NO_SESSION.is_live)
        self.assertFalse(SessionStatus.NO_SESSION.is_pre)
        self.assertFalse(SessionStatus.NO_SESSION.is_running)
        self.assertFalse(SessionStatus.NO_SESSION.is_checkered)


class StaleFrameAfterHandoffTests(unittest.TestCase):
    """A frame from the handed-off session carries no news."""

    def setUp(self):
        self.lifecycle = SessionLifecycle()
        # Practice runs, then qualifying takes over: the handoff is what marks
        # the practice key completed.
        self.lifecycle.observe(obs(key="practice", session_type=SessionType.PRACTICE))
        self.live = self.lifecycle.observe(
            obs(key="qualifying", session_type=SessionType.QUALIFYING)
        )

    def _stale_practice_frame(self):
        return obs(
            key="practice",
            session_type=SessionType.PRACTICE,
            run_state=SessionRunState.FINISHED,
        )

    def test_a_stale_frame_does_not_disturb_the_live_session(self):
        """A stale frame leaves the live session unchanged."""
        snapshot = self.lifecycle.observe(self._stale_practice_frame())

        self.assertEqual(snapshot.status, SessionStatus.QUALIFYING)
        self.assertEqual(snapshot.session_id, self.live.session_id)
        self.assertFalse(snapshot.is_new_session)
        self.assertIsNone(snapshot.ended_session_id)

    def test_the_live_session_survives_a_pause_after_a_stale_frame(self):
        """A pause after a stale frame keeps the live session."""
        self.lifecycle.observe(self._stale_practice_frame())

        paused = self.lifecycle.observe(
            obs(key="qualifying", session_type=SessionType.QUALIFYING, run_state=None)
        )

        self.assertEqual(paused.status, SessionStatus.QUALIFYING)
        self.assertEqual(paused.session_id, self.live.session_id)

    def test_a_stale_frame_is_inert_however_often_it_repeats(self):
        for _ in range(50):
            snapshot = self.lifecycle.observe(self._stale_practice_frame())
            self.assertEqual(snapshot.status, SessionStatus.QUALIFYING)
        # And the live session still advances normally afterwards.
        resumed = self.lifecycle.observe(
            obs(key="qualifying", session_type=SessionType.QUALIFYING)
        )
        self.assertEqual(resumed.session_id, self.live.session_id)


class AbandonDuringRepublishTests(unittest.TestCase):
    """One race leaves one session record however the sim handles the scoring array after the flag."""

    def setUp(self):
        self.lifecycle = SessionLifecycle()
        self.race = self.lifecycle.observe(
            obs(key="lemans_10_local", session_type=SessionType.RACE, player_lap_number=12,
                field_max_lap=13, clock=3600.0)
        )
        flagged = self.lifecycle.observe(self._republished())
        self.assertEqual(flagged.status, SessionStatus.RACE_CHECKERED)
        self.assertEqual(flagged.session_id, self.race.session_id)

    def _republished(self, player_present=True):
        return obs(
            key="lemans_10_local",
            session_type=SessionType.RACE,
            run_state=SessionRunState.FINISHED,
            player_lap_number=13,
            field_max_lap=13,
            player_finished=True,
            player_present=player_present,
            clock=3610.0,
        )

    def test_a_dropout_during_the_republish_does_not_mint_a_second_session(self):
        """A single-frame drop during the republish does not mint a second session."""
        dropped = self.lifecycle.observe(self._republished(player_present=False))
        self.assertEqual(dropped.status, SessionStatus.NO_SESSION)
        self.assertEqual(dropped.ended_session_id, self.race.session_id)

        for _ in range(20):
            republished = self.lifecycle.observe(self._republished())
            self.assertEqual(republished.status, SessionStatus.NO_SESSION)
            self.assertFalse(republished.is_new_session)
            self.assertIsNone(republished.session_id)
            self.assertIsNone(republished.ended_session_id)

    def test_menu_frames_do_not_wipe_the_suppression(self):
        """Menu frames do not clear the suppression."""
        self.lifecycle.observe(self._republished(player_present=False))
        for _ in range(5):
            self.lifecycle.observe(
                SessionObservation(
                    session_key=None, session_type=None, run_state=None,
                    flag=SessionFlag.NONE, session_clock_s=0.0, field_max_lap=0,
                    player_present=False, player_lap_number=None,
                    player_in_pit=False, player_is_leader=False,
                )
            )
        republished = self.lifecycle.observe(self._republished())
        self.assertEqual(republished.status, SessionStatus.NO_SESSION)
        self.assertFalse(republished.is_new_session)

    def test_the_suppression_does_not_strand_the_next_session(self):
        """Suppressing a republished session does not suppress the next one."""
        self.lifecycle.observe(self._republished(player_present=False))
        self.lifecycle.observe(self._republished())

        practice = self.lifecycle.observe(
            obs(key="lemans_1_local", session_type=SessionType.PRACTICE, clock=0.0)
        )
        self.assertEqual(practice.status, SessionStatus.PRACTICE)
        self.assertTrue(practice.is_new_session)
        self.assertIsNone(practice.ended_session_id)

    def test_the_same_key_coming_back_under_way_resumes_as_a_fresh_session(self):
        """A completed key returning under way resumes as a fresh session."""
        self.lifecycle.observe(self._republished(player_present=False))
        restarted = self.lifecycle.observe(
            obs(key="lemans_10_local", session_type=SessionType.RACE,
                run_state=SessionRunState.NOT_STARTED, clock=0.0, player_lap_number=0)
        )
        self.assertEqual(restarted.status, SessionStatus.PRE_RACE)
        self.assertTrue(restarted.is_new_session)
        self.assertNotEqual(restarted.session_id, self.race.session_id)


class HostRelabelTests(unittest.TestCase):
    """A session is its key on its host; a blanked host alone does not mint a new session."""

    ONLINE = "|-1138190036:30100"
    BLANKED = "-none-|0:0"

    def setUp(self):
        self.lifecycle = SessionLifecycle()
        self.live = self.lifecycle.observe(obs(key="atlanta_1", host=self.ONLINE, clock=7095.6))

    def test_a_host_relabelled_under_a_continuing_clock_is_the_same_session(self):
        relabelled = self.lifecycle.observe(obs(key="atlanta_1", host=self.BLANKED, clock=7095.8))
        self.assertFalse(relabelled.is_new_session)
        self.assertEqual(relabelled.session_id, self.live.session_id)
        self.assertIsNone(relabelled.ended_session_id)

    def test_another_host_brings_its_own_clock_and_a_new_session(self):
        joined = self.lifecycle.observe(obs(key="atlanta_1", host="|-1138190036:32732", clock=311.6))
        self.assertTrue(joined.is_new_session)
        self.assertEqual(joined.ended_session_id, self.live.session_id)

    def test_a_session_finished_on_one_host_does_not_silence_the_same_key_on_another(self):
        self.lifecycle.observe(obs(key="atlanta_1", host=self.ONLINE, clock=7100.0,
                                   run_state=SessionRunState.FINISHED))
        self.lifecycle.observe(obs(key=None, session_type=None, player_present=False))
        elsewhere = self.lifecycle.observe(obs(key="atlanta_1", host="|-1138190036:32732", clock=900.0,
                                               run_state=SessionRunState.FINISHED))
        self.assertTrue(elsewhere.is_new_session)
        self.assertEqual(elsewhere.status, SessionStatus.PRACTICE_CHECKERED)


class SessionLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.lifecycle = SessionLifecycle()

    def test_all_nine_states_are_reachable(self):
        """Every one of the nine states is reachable from realistic readings."""
        expected = {
            SessionType.PRACTICE: (
                SessionStatus.PRE_PRACTICE,
                SessionStatus.PRACTICE,
                SessionStatus.PRACTICE_CHECKERED,
            ),
            SessionType.QUALIFYING: (
                SessionStatus.PRE_QUALIFYING,
                SessionStatus.QUALIFYING,
                SessionStatus.QUALIFYING_CHECKERED,
            ),
            SessionType.RACE: (
                SessionStatus.PRE_RACE,
                SessionStatus.RACE,
                SessionStatus.RACE_CHECKERED,
            ),
        }
        for index, (session_type, (pre, running, checkered)) in enumerate(expected.items()):
            lifecycle = SessionLifecycle()
            key = f"track_{index}_local"
            self.assertEqual(
                lifecycle.observe(
                    obs(key=key, session_type=session_type, run_state=SessionRunState.NOT_STARTED)
                ).status,
                pre,
            )
            self.assertEqual(
                lifecycle.observe(
                    obs(key=key, session_type=session_type, run_state=SessionRunState.RUNNING)
                ).status,
                running,
            )
            self.assertEqual(
                lifecycle.observe(
                    obs(key=key, session_type=session_type, run_state=SessionRunState.FINISHED)
                ).status,
                checkered,
            )

    def test_pre_to_running_keeps_the_same_session_id(self):
        """PRE -> running keeps one session id."""
        first = self.lifecycle.observe(obs(run_state=SessionRunState.NOT_STARTED))
        second = self.lifecycle.observe(obs(run_state=SessionRunState.RUNNING))
        self.assertTrue(first.is_new_session)
        self.assertFalse(second.is_new_session)
        self.assertEqual(first.session_id, second.session_id)
        self.assertEqual(second.status, SessionStatus.PRACTICE)

    def test_player_in_the_pit_box_when_the_flag_falls_keeps_the_session_checkered(self):
        """The player being in the pit box when the flag falls does not end the session."""
        running = self.lifecycle.observe(
            obs(session_type=SessionType.RACE, player_lap_number=0, player_in_pit=True)
        )
        flagged = self.lifecycle.observe(
            obs(
                session_type=SessionType.RACE,
                run_state=SessionRunState.FINISHED,
                player_lap_number=0,
                player_in_pit=True,
                player_finished=False,
            )
        )
        self.assertEqual(flagged.status, SessionStatus.RACE_CHECKERED)
        self.assertIsNone(flagged.ended_session_id)
        self.assertEqual(flagged.session_id, running.session_id)

        # Still parked in the box many frames later: the field is lapping back
        # to the pit lane and the session is theirs, not the player's.
        for _ in range(10):
            parked = self.lifecycle.observe(
                obs(
                    session_type=SessionType.RACE,
                    run_state=SessionRunState.FINISHED,
                    player_lap_number=0,
                    player_in_pit=True,
                    player_finished=False,
                )
            )
            self.assertEqual(parked.status, SessionStatus.RACE_CHECKERED)
            self.assertIsNone(parked.ended_session_id)
            self.assertEqual(parked.session_id, running.session_id)

    def test_the_player_crossing_the_line_does_not_end_the_session(self):
        """The player crossing the line does not end the session."""
        started = self.lifecycle.observe(
            obs(run_state=SessionRunState.RUNNING, player_lap_number=5)
        )
        flagged = self.lifecycle.observe(
            obs(run_state=SessionRunState.FINISHED, player_lap_number=5)
        )
        self.assertEqual(flagged.status, SessionStatus.PRACTICE_CHECKERED)
        self.assertTrue(flagged.status.is_checkered)
        self.assertIsNone(flagged.ended_session_id)

        # The player crosses the line, then keeps rolling down the cooldown lap.
        for lap in (6, 6, 7):
            crossed = self.lifecycle.observe(
                obs(
                    run_state=SessionRunState.FINISHED,
                    player_lap_number=lap,
                    player_finished=True,
                )
            )
            self.assertEqual(crossed.status, SessionStatus.PRACTICE_CHECKERED)
            self.assertIsNone(crossed.ended_session_id)
            self.assertEqual(crossed.session_id, started.session_id)

    def test_the_leader_taking_the_flag_does_not_end_their_own_session(self):
        """The leader taking the flag does not end their own session."""
        self.lifecycle.observe(obs(player_lap_number=9, player_is_leader=True))
        flagged = self.lifecycle.observe(
            obs(run_state=SessionRunState.FINISHED, player_lap_number=10, player_is_leader=True)
        )
        self.assertEqual(flagged.status, SessionStatus.PRACTICE_CHECKERED)
        for lap in (10, 11):
            still = self.lifecycle.observe(
                obs(
                    run_state=SessionRunState.FINISHED,
                    player_lap_number=lap,
                    player_is_leader=True,
                    player_finished=True,
                )
            )
            self.assertEqual(still.status, SessionStatus.PRACTICE_CHECKERED)
            self.assertEqual(still.session_id, flagged.session_id)

    def test_an_unresolvable_player_lap_number_does_not_disturb_the_checkered_stage(self):
        """An unresolvable player lap number does not disturb the checkered stage."""
        self.lifecycle.observe(obs(player_lap_number=2))
        for lap in (None, 4, 5, None, 6):
            snapshot = self.lifecycle.observe(
                obs(run_state=SessionRunState.FINISHED, player_lap_number=lap)
            )
            self.assertEqual(snapshot.status, SessionStatus.PRACTICE_CHECKERED)
            self.assertIsNone(snapshot.ended_session_id)

    def test_a_long_checkered_window_never_expires_on_its_own(self):
        """A long checkered window never expires on its own."""
        started = self.lifecycle.observe(
            obs(session_type=SessionType.QUALIFYING, player_lap_number=3, clock=100.0)
        )
        window_s = 162.0
        frames = int(window_s * TRACKING_LOOP_HZ)
        for frame in range(frames):
            snapshot = self.lifecycle.observe(
                obs(
                    session_type=SessionType.QUALIFYING,
                    run_state=SessionRunState.FINISHED,
                    player_lap_number=4,
                    player_in_pit=frame > frames // 2,  # rolls into the box halfway through
                    player_finished=True,
                    clock=100.0 + frame / TRACKING_LOOP_HZ,
                )
            )
            self.assertEqual(snapshot.status, SessionStatus.QUALIFYING_CHECKERED)
            self.assertIsNone(snapshot.ended_session_id)
            self.assertEqual(snapshot.session_id, started.session_id)

    def test_flag_can_fly_straight_from_pre(self):
        """The flag can fly straight from PRE."""
        pre = self.lifecycle.observe(obs(run_state=SessionRunState.NOT_STARTED))
        self.assertEqual(pre.status, SessionStatus.PRE_PRACTICE)
        flagged = self.lifecycle.observe(
            obs(run_state=SessionRunState.FINISHED, player_lap_number=0)
        )
        self.assertEqual(flagged.status, SessionStatus.PRACTICE_CHECKERED)

    def test_a_republished_finished_session_is_carried_until_the_sim_moves_on(self):
        """A republished finished session stays checkered until the sim moves on."""
        started = self.lifecycle.observe(obs(player_lap_number=1))
        # The player keeps circulating and then boxes DURING the republish
        # window: their own progress must not cut it short.
        for lap in range(2, 22):
            republished = self.lifecycle.observe(
                obs(
                    run_state=SessionRunState.FINISHED,
                    player_lap_number=lap,
                    player_in_pit=lap > 12,
                    player_finished=lap > 2,
                )
            )
            self.assertEqual(republished.status, SessionStatus.PRACTICE_CHECKERED)
            self.assertEqual(republished.session_id, started.session_id)
            self.assertFalse(republished.is_new_session)
            self.assertIsNone(republished.ended_session_id)

    def test_a_handoff_ends_the_outgoing_checkered_session_exactly_once(self):
        """A handoff ends the outgoing checkered session exactly once."""
        practice = self.lifecycle.observe(obs(key="spa_1_local", player_lap_number=4))
        # A full checkered window first — the player crosses the line and boxes.
        # If any of that had ended the session, the handoff below would have
        # nothing left to end and the outgoing stints would never be flushed.
        for lap, in_pit in ((5, False), (6, False), (6, True)):
            self.lifecycle.observe(
                obs(key="spa_1_local", run_state=SessionRunState.FINISHED,
                    player_lap_number=lap, player_in_pit=in_pit, player_finished=lap > 5)
            )

        quali = self.lifecycle.observe(
            obs(key="spa_5_local", session_type=SessionType.QUALIFYING, clock=0.0)
        )
        self.assertEqual(quali.status, SessionStatus.QUALIFYING)
        self.assertTrue(quali.is_new_session)
        self.assertEqual(quali.ended_session_id, practice.session_id)
        self.assertNotEqual(quali.session_id, practice.session_id)

        # Every later qualifying frame reports the SAME session and no further
        # end: ended_session_id is a one-tick event, not a sticky field.
        for _ in range(3):
            ongoing = self.lifecycle.observe(
                obs(key="spa_5_local", session_type=SessionType.QUALIFYING, clock=10.0)
            )
            self.assertIsNone(ongoing.ended_session_id)
            self.assertEqual(ongoing.session_id, quali.session_id)

    def test_a_late_frame_carrying_the_old_key_does_not_reopen_the_handed_off_session(self):
        """A late frame with the old key does not reopen the handed-off session."""
        self.lifecycle.observe(obs(key="spa_1_local", player_lap_number=4))
        for lap, in_pit in ((5, False), (6, False), (6, True)):
            self.lifecycle.observe(
                obs(key="spa_1_local", run_state=SessionRunState.FINISHED,
                    player_lap_number=lap, player_in_pit=in_pit, player_finished=lap > 5)
            )
        handoff = self.lifecycle.observe(
            obs(key="spa_5_local", session_type=SessionType.QUALIFYING, clock=0.0)
        )
        # The handoff may have completed the practice
        # session; the suppression below depends on it.
        self.assertIsNotNone(handoff.ended_session_id)

        for _ in range(5):
            stale = self.lifecycle.observe(
                obs(key="spa_1_local", run_state=SessionRunState.FINISHED, player_lap_number=5)
            )
            # Not reopened - and equally, not allowed to disturb the qualifying
            # session that the handoff just started. NO_SESSION here reads
            # downstream as "session no longer live" and tears the live
            # successor to IDLE.
            self.assertEqual(stale.status, SessionStatus.QUALIFYING)
            self.assertEqual(stale.session_id, handoff.session_id)
            self.assertFalse(stale.is_new_session)
            self.assertIsNone(stale.ended_session_id)

    def test_restart_from_the_grid_clears_the_completed_key(self):
        """Restarting from the grid clears the completed key."""
        self.lifecycle.observe(obs(key="spa_1_local", player_lap_number=1))
        handoff = self.lifecycle.observe(
            obs(key="spa_5_local", session_type=SessionType.QUALIFYING, clock=0.0)
        )
        self.assertIsNotNone(handoff.ended_session_id)

        restarted = self.lifecycle.observe(
            obs(key="spa_1_local", run_state=SessionRunState.NOT_STARTED,
                clock=0.0, player_lap_number=0)
        )
        self.assertEqual(restarted.status, SessionStatus.PRE_PRACTICE)
        self.assertTrue(restarted.is_new_session)
        self.assertIsNotNone(restarted.session_id)
        self.assertEqual(restarted.ended_session_id, handoff.session_id)

    def test_leaving_to_the_menus_ends_the_session(self):
        """Leaving to the menus ends the session."""
        started = self.lifecycle.observe(obs())
        left = self.lifecycle.observe(obs(player_present=False))
        self.assertEqual(left.status, SessionStatus.NO_SESSION)
        self.assertEqual(left.ended_session_id, started.session_id)

    def test_the_player_leaving_during_checkered_still_ends_the_session(self):
        """The player leaving during checkered still ends the session."""
        started = self.lifecycle.observe(obs(player_lap_number=4))
        flagged = self.lifecycle.observe(
            obs(run_state=SessionRunState.FINISHED, player_lap_number=5)
        )
        self.assertEqual(flagged.status, SessionStatus.PRACTICE_CHECKERED)

        left = self.lifecycle.observe(
            obs(run_state=SessionRunState.FINISHED, player_present=False)
        )
        self.assertEqual(left.status, SessionStatus.NO_SESSION)
        self.assertEqual(left.ended_session_id, started.session_id)

    def test_returning_after_leaving_starts_a_new_session_rather_than_being_suppressed(self):
        """Returning after leaving starts a new session rather than being suppressed."""
        self.lifecycle.observe(obs())
        self.lifecycle.observe(obs(player_present=False))
        back = self.lifecycle.observe(obs())
        self.assertEqual(back.status, SessionStatus.PRACTICE)
        self.assertTrue(back.is_new_session)

    def test_sim_with_no_session_loaded_reports_no_session(self):
        """Menus, loading and replay are the absence of a session, not an error."""
        snapshot = self.lifecycle.observe(
            SessionObservation(
                session_key=None,
                session_type=None,
                run_state=None,
                flag=SessionFlag.NONE,
                session_clock_s=0.0,
                field_max_lap=0,
                player_present=False,
                player_lap_number=None,
                player_in_pit=False,
                player_is_leader=False,
            )
        )
        self.assertEqual(snapshot.status, SessionStatus.NO_SESSION)

    def test_handoff_between_sessions_ends_the_outgoing_one(self):
        """practice -> qualifying with no intervening completion must still
        flush the practice session's stints."""
        practice = self.lifecycle.observe(obs(key="track_1_local"))
        quali = self.lifecycle.observe(
            obs(key="track_5_local", session_type=SessionType.QUALIFYING, clock=0.0)
        )
        self.assertEqual(quali.status, SessionStatus.QUALIFYING)
        self.assertTrue(quali.is_new_session)
        self.assertEqual(quali.ended_session_id, practice.session_id)
        self.assertNotEqual(quali.session_id, practice.session_id)

    def test_pause_holds_the_stage(self):
        """A paused race is still a race; the stage is held through a pause."""
        self.lifecycle.observe(
            obs(session_type=SessionType.RACE, run_state=SessionRunState.RUNNING)
        )
        paused = self.lifecycle.observe(
            obs(session_type=SessionType.RACE, run_state=None, flag=SessionFlag.PAUSED)
        )
        self.assertEqual(paused.status, SessionStatus.RACE)

    def test_starting_the_app_on_a_paused_sim_opens_the_session_in_pre(self):
        """A paused first frame opens the session in PRE."""
        paused = self.lifecycle.observe(
            obs(session_type=SessionType.RACE, run_state=None, flag=SessionFlag.PAUSED)
        )
        self.assertEqual(paused.status, SessionStatus.PRE_RACE)
        self.assertTrue(paused.is_new_session)
        self.assertIsNotNone(paused.session_id)

        # The first informative frame corrects the stage, on the same session.
        resumed = self.lifecycle.observe(
            obs(session_type=SessionType.RACE, run_state=SessionRunState.RUNNING)
        )
        self.assertEqual(resumed.status, SessionStatus.RACE)
        self.assertEqual(resumed.session_id, paused.session_id)
        self.assertFalse(resumed.is_new_session)

    def test_a_paused_first_frame_of_a_new_session_does_not_inherit_the_old_stage(self):
        """A paused first frame of a new session does not inherit the old stage."""
        self.lifecycle.observe(
            obs(key="spa_1_local", run_state=SessionRunState.FINISHED, player_lap_number=6)
        )
        handoff = self.lifecycle.observe(
            obs(key="spa_5_local", session_type=SessionType.QUALIFYING,
                run_state=None, flag=SessionFlag.PAUSED, clock=0.0)
        )
        self.assertEqual(handoff.status, SessionStatus.PRE_QUALIFYING)
        self.assertTrue(handoff.is_new_session)

    def test_a_pause_immediately_after_a_restart_does_not_inherit_the_binned_race(self):
        """A pause after a restart does not inherit the binned race's stage."""
        self.lifecycle.observe(
            obs(session_type=SessionType.RACE, run_state=SessionRunState.RUNNING,
                clock=900.0, field_max_lap=8)
        )
        self.lifecycle.observe(
            obs(session_type=SessionType.RACE, run_state=SessionRunState.FINISHED,
                clock=1200.0, field_max_lap=12)
        )
        restarted = self.lifecycle.observe(
            obs(session_type=SessionType.RACE, run_state=None,
                flag=SessionFlag.PAUSED, clock=0.0, field_max_lap=0)
        )
        self.assertEqual(restarted.status, SessionStatus.PRE_RACE)
        self.assertTrue(restarted.is_new_session)

    def test_not_started_after_running_does_not_walk_the_session_back(self):
        """A pre-start ordinal after running does not walk the session back."""
        self.lifecycle.observe(
            obs(session_type=SessionType.RACE, run_state=SessionRunState.NOT_STARTED)
        )
        self.lifecycle.observe(
            obs(session_type=SessionType.RACE, run_state=SessionRunState.RUNNING)
        )
        back = self.lifecycle.observe(
            obs(session_type=SessionType.RACE, run_state=SessionRunState.NOT_STARTED)
        )
        self.assertEqual(back.status, SessionStatus.RACE)

    def test_benign_clock_rebase_keeps_the_session(self):
        """A benign clock rebase keeps the session."""
        started = self.lifecycle.observe(obs(clock=900.0, field_max_lap=8))
        rebased = self.lifecycle.observe(obs(clock=0.0, field_max_lap=8))
        self.assertFalse(rebased.is_new_session)
        self.assertEqual(rebased.session_id, started.session_id)
        self.assertAlmostEqual(rebased.clock_rebase_s, 900.0)

    def test_corroborated_rewind_is_a_restart(self):
        """A clock and field-lap rewind together is a restart."""
        started = self.lifecycle.observe(obs(clock=900.0, field_max_lap=8))
        restarted = self.lifecycle.observe(obs(clock=0.0, field_max_lap=0))
        self.assertTrue(restarted.is_new_session)
        self.assertNotEqual(restarted.session_id, started.session_id)

    def test_a_restart_on_lap_one_is_a_restart_and_not_a_clock_rebase(self):
        """A restart on lap one is a restart, not a clock rebase."""
        started = self.lifecycle.observe(
            obs(session_type=SessionType.RACE, run_state=SessionRunState.RUNNING,
                clock=45.0, field_max_lap=0, player_lap_number=0)
        )
        restarted = self.lifecycle.observe(
            obs(session_type=SessionType.RACE, run_state=SessionRunState.NOT_STARTED,
                clock=0.0, field_max_lap=0, player_lap_number=0)
        )
        self.assertTrue(restarted.is_new_session)
        self.assertNotEqual(restarted.session_id, started.session_id)
        self.assertEqual(restarted.ended_session_id, started.session_id)
        self.assertEqual(restarted.status, SessionStatus.PRE_RACE)

    def test_a_clock_rewind_before_the_green_flag_is_never_a_restart(self):
        """A clock rewind before the green flag is never a restart."""
        started = self.lifecycle.observe(
            obs(session_type=SessionType.RACE, run_state=SessionRunState.NOT_STARTED,
                clock=300.0, field_max_lap=0)
        )
        for clock in (0.0, 120.0, 5.0):
            rebased = self.lifecycle.observe(
                obs(session_type=SessionType.RACE, run_state=SessionRunState.NOT_STARTED,
                    clock=clock, field_max_lap=0)
            )
            self.assertFalse(rebased.is_new_session)
            self.assertEqual(rebased.session_id, started.session_id)
            self.assertEqual(rebased.status, SessionStatus.PRE_RACE)

    def test_a_regressing_player_lap_number_is_not_fatal(self):
        """A regressing player lap number is not fatal."""
        started = self.lifecycle.observe(obs(player_lap_number=7))
        for lap in (7, 3, None, 1, 0, 4):
            snapshot = self.lifecycle.observe(obs(player_lap_number=lap))
            self.assertEqual(snapshot.status, SessionStatus.PRACTICE)
            self.assertEqual(snapshot.session_id, started.session_id)
            self.assertFalse(snapshot.is_new_session)

    def test_session_type_changing_under_one_key_is_contradictory(self):
        """Two disciplines under one identity is impossible data; crash rather
        than silently coach the wrong session."""
        self.lifecycle.observe(obs(session_type=SessionType.PRACTICE))
        with self.assertRaises(ValueError):
            self.lifecycle.observe(obs(session_type=SessionType.RACE))

    def test_session_type_without_session_key_is_contradictory(self):
        """A session that does not exist cannot have a discipline."""
        with self.assertRaises(ValueError):
            self.lifecycle.observe(obs(key=None, session_type=SessionType.RACE))

    def test_session_key_without_session_type_is_contradictory(self):
        """A connector that reports a session must say which discipline it is."""
        with self.assertRaises(ValueError):
            self.lifecycle.observe(obs(session_type=None))

    def test_joining_mid_checkered_is_legal(self):
        """The app can be started during a cooldown lap; no consumer may assume
        a stage was visited."""
        joined = self.lifecycle.observe(
            obs(run_state=SessionRunState.FINISHED, player_lap_number=4)
        )
        self.assertEqual(joined.status, SessionStatus.PRACTICE_CHECKERED)
        self.assertTrue(joined.is_new_session)

    def test_full_practice_qualifying_race_cycle(self):
        """Every handoff produces a distinct session with an end event for the outgoing one."""
        seen = []
        ended = []

        def step(**kwargs):
            snapshot = self.lifecycle.observe(obs(**kwargs))
            seen.append(snapshot.status)
            if snapshot.ended_session_id is not None:
                ended.append(snapshot.ended_session_id)
            return snapshot

        step(key="spa_1_local", session_type=SessionType.PRACTICE,
             run_state=SessionRunState.NOT_STARTED, clock=0.0)
        step(key="spa_1_local", session_type=SessionType.PRACTICE,
             run_state=SessionRunState.RUNNING, clock=30.0)
        step(key="spa_5_local", session_type=SessionType.QUALIFYING,
             run_state=SessionRunState.NOT_STARTED, clock=0.0)
        step(key="spa_5_local", session_type=SessionType.QUALIFYING,
             run_state=SessionRunState.RUNNING, clock=30.0)
        step(key="spa_10_local", session_type=SessionType.RACE,
             run_state=SessionRunState.NOT_STARTED, clock=0.0)
        step(key="spa_10_local", session_type=SessionType.RACE,
             run_state=SessionRunState.RUNNING, clock=30.0)

        self.assertEqual(
            seen,
            [
                SessionStatus.PRE_PRACTICE,
                SessionStatus.PRACTICE,
                SessionStatus.PRE_QUALIFYING,
                SessionStatus.QUALIFYING,
                SessionStatus.PRE_RACE,
                SessionStatus.RACE,
            ],
        )
        self.assertEqual(len(ended), 2)


if __name__ == "__main__":
    unittest.main()
