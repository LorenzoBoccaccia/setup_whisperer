# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""End-to-end LMU lifecycle over a realistic practice -> qualifying -> race cycle.

This drives the real connector with synthetic scoring frames and asserts each
of the nine states is produced.
"""

import ctypes
import unittest
from unittest.mock import MagicMock, patch

from game_monitor.connectors.lmu.car_mapping import CarCatalog
from game_monitor.connectors.lmu.lmu_connector import LMUConnector
from game_monitor.connectors.lmu.rfactor2_shared_memory import (
    rF2Control,
    rF2GamePhase,
    rF2Scoring,
)
from models.core import GameState
from models.session import SessionStatus
from voice.voice_client import VoiceClient


def _connector() -> LMUConnector:
    """The connector under test, holding the catalogue start() would fetch.

    Every frame below paints the one car these tests name, so the catalogue is
    that single entry rather than a copy of the sim's content list.
    """
    return LMUConnector(
        MagicMock(spec=VoiceClient),
        car_catalog=CarCatalog({"Ford Mustang LMGT3": "Ford_Mustang_GT3_2024"}),
    )


ONLINE_SERVER = (b"", -1138190036, 30100, 2)
# What LMU's last scoring frames publish as the player leaves an online server.
SERVER_BLANKED_ON_EXIT = (b"-none-", 0, 0, 0)


def _scoring(session_idx, game_phase, *, version, clock=10.0, laps=0, in_realtime=1,
             in_pit=0, place=1, player_in_field=True, server=None):
    """One raw scoring frame.

    ``player_in_field=False`` removes the player's car from the scoring array,
    which is what a genuine departure looks like. mControl is set explicitly on
    every slot because a zeroed rF2VehicleScoring has mControl == 0 ==
    rF2Control.Player, so an unset slot would read as the player's own car.
    ``server`` is (mServerName, mServerPublicIP, mServerPort, mGameMode); None
    leaves them zeroed, as an offline session reads.
    """
    scoring = rF2Scoring()
    scoring.mVersionUpdateEnd = version
    info = scoring.mScoringInfo
    if server is not None:
        name, public_ip, port, game_mode = server
        ctypes.memmove(info.mServerName, name + b"\0", len(name) + 1)
        info.mServerPublicIP = public_ip
        info.mServerPort = port
        info.mGameMode = game_mode
    info.mSession = session_idx
    info.mGamePhase = game_phase
    info.mInRealtime = in_realtime
    info.mLapDist = 5160.0
    info.mNumVehicles = 2
    info.mMaxLaps = 2147483647
    info.mEndET = 1800.0
    info.mCurrentET = clock
    ctypes.memmove(info.mTrackName, b"Bahrain\0", 8)
    for idx in range(2):
        veh = scoring.mVehicles[idx]
        veh.mID = idx
        veh.mPlace = place if idx == 0 else 2
        veh.mTotalLaps = laps
        veh.mInPits = in_pit if idx == 0 else 0
        is_player = idx == 0 and player_in_field
        veh.mIsPlayer = 1 if is_player else 0
        veh.mControl = rF2Control.Player if is_player else rF2Control.AI
        ctypes.memmove(veh.mDriverName, b"Lorenzo\0" if idx == 0 else b"Rival\0", 8)
        ctypes.memmove(veh.mVehicleClass, b"GT3\0", 4)
        ctypes.memmove(veh.mVehicleName, b"Ford Mustang LMGT3\0", 19)
    ctypes.memmove(info.mPlayerName, b"Lorenzo\0", 8)
    return scoring


class LMUSessionCycleTests(unittest.TestCase):
    def setUp(self):
        self.connector = _connector()
        self.connector._game_state = GameState.LOADED
        self.emitted = []
        receiver = MagicMock()
        self.connector._telemetry_receiver = receiver
        self.connector._maybe_create_telemetry_receiver = MagicMock(
            side_effect=lambda _len: setattr(self.connector, "_telemetry_receiver", receiver)
        )
        self.connector.emit_session = MagicMock(side_effect=lambda s, p=None: self.emitted.append(s))
        self.connector.emit_weather = MagicMock()
        self.connector._session_manager = MagicMock()
        self.version = 0

    def _tick(self, session_idx, game_phase, **kwargs):
        self.version += 1
        kwargs.setdefault("version", self.version)
        self.connector._process_session(_scoring(session_idx, game_phase, **kwargs))
        return self.emitted[-1] if self.emitted else None

    def test_every_stage_of_a_full_cycle_is_emitted(self):
        """All nine states must be reachable from realistic raw sim frames,
        including pre-practice and pre-qualifying."""
        seen = []

        def observe(session_idx, phase, **kwargs):
            session = self._tick(session_idx, phase, **kwargs)
            if session is not None:
                seen.append(session.status)

        # Practice: garage -> green -> flag -> player still circulating
        observe(1, rF2GamePhase.Garage, in_realtime=0)
        observe(1, rF2GamePhase.GreenFlag, clock=60.0, laps=1)
        observe(1, rF2GamePhase.SessionOver, clock=120.0, laps=3)
        # Qualifying
        observe(5, rF2GamePhase.Garage, clock=0.0, in_realtime=0)
        observe(5, rF2GamePhase.GreenFlag, clock=60.0, laps=1)
        observe(5, rF2GamePhase.SessionOver, clock=120.0, laps=2)
        # Race
        observe(10, rF2GamePhase.Garage, clock=0.0, in_realtime=0)
        observe(10, rF2GamePhase.GreenFlag, clock=60.0, laps=1)
        observe(10, rF2GamePhase.SessionOver, clock=600.0, laps=8)

        self.assertEqual(
            seen,
            [
                SessionStatus.PRE_PRACTICE,
                SessionStatus.PRACTICE,
                SessionStatus.PRACTICE_CHECKERED,
                SessionStatus.PRE_QUALIFYING,
                SessionStatus.QUALIFYING,
                SessionStatus.QUALIFYING_CHECKERED,
                SessionStatus.PRE_RACE,
                SessionStatus.RACE,
                SessionStatus.RACE_CHECKERED,
            ],
        )

    def test_checkered_keeps_telemetry_and_coaching_alive(self):
        """The player must keep being tracked while running to the flag; LMU
        raises SessionOver the MOMENT THE LEADER FINISHES."""
        self._tick(10, rF2GamePhase.GreenFlag, clock=60.0, laps=5)
        flagged = self._tick(10, rF2GamePhase.SessionOver, clock=600.0, laps=8, place=2)

        self.assertEqual(flagged.status, SessionStatus.RACE_CHECKERED)
        self.assertTrue(flagged.status.is_live)
        # The connector has not parked itself: frames keep flowing.
        self.assertIn(self.connector.get_game_state(), (GameState.LOADED, GameState.ACTIVE))

    def test_the_republished_finished_race_stays_live_until_the_next_session(self):
        """SessionOver republished frame after frame is not a reason to go idle.

        LMU raises SessionOver the moment the leader finishes and keeps
        republishing that session while the field circulates back to the box;
        there is still a track and a duration, so the connector must stay live
        in RACE_CHECKERED until the sim moves to a new session.
        """
        self._tick(10, rF2GamePhase.GreenFlag, clock=60.0, laps=5)
        flagged = self._tick(10, rF2GamePhase.SessionOver, clock=600.0, laps=8, place=2)
        self.assertEqual(flagged.status, SessionStatus.RACE_CHECKERED)
        self.connector._session_manager.emit_session_end.reset_mock()

        # The player crosses the line and parks in the box; the field keeps
        # circulating. None of that is the connector's business.
        for tick in range(20):
            republished = self._tick(
                10, rF2GamePhase.SessionOver,
                clock=610.0 + tick, laps=9, place=2, in_pit=1, in_realtime=0,
            )
            self.assertEqual(republished.status, SessionStatus.RACE_CHECKERED)
            self.assertEqual(republished.session_id, flagged.session_id)

        self.connector._session_manager.emit_session_end.assert_not_called()
        self.assertIn(self.connector.get_game_state(), (GameState.LOADED, GameState.ACTIVE))

    def test_a_stale_old_session_frame_does_not_reopen_the_handed_off_session(self):
        """The sim moving to a new session index is what ends the old one, and
        a straggler frame carrying the OLD index must not resurrect it: the
        completed key is minted solely by the handoff."""
        self._tick(10, rF2GamePhase.GreenFlag, clock=60.0, laps=5)
        race = self._tick(10, rF2GamePhase.SessionOver, clock=600.0, laps=8, place=2)
        self.connector._session_manager.emit_session_end.reset_mock()

        # Handoff: the sim loads the next session (a new mSession index).
        handed_off = self._tick(1, rF2GamePhase.Garage, clock=0.0, in_realtime=0)
        self.assertEqual(handed_off.status, SessionStatus.PRE_PRACTICE)
        self.assertNotEqual(handed_off.session_id, race.session_id)
        self.connector._session_manager.emit_session_end.assert_called_once_with(
            race.session_id, self.connector
        )
        self.connector._session_manager.emit_session_end.reset_mock()

        for _ in range(5):
            stale = self._tick(10, rF2GamePhase.SessionOver, clock=620.0, laps=9, place=2)
            # The straggler neither resurrects the race nor disturbs the
            # practice session the handoff just started: it keeps publishing
            # the live one, exactly as an ordinary frame would.
            self.assertEqual(stale.status, SessionStatus.PRE_PRACTICE)
            self.assertEqual(stale.session_id, handed_off.session_id)

        self.connector._session_manager.emit_session_end.assert_not_called()
        # And crucially NOT idle: a stale frame reporting "no session" tears
        # the live successor down.
        self.assertNotEqual(self.connector.get_game_state(), GameState.IDLE)

    def test_leaving_a_server_is_not_a_new_session(self):
        """The last frames before the feed freezes keep the session index and
        running clock but blank the server; that must not mint a new practice
        session before the detach."""
        live = self._tick(1, rF2GamePhase.GreenFlag, clock=7095.6, laps=11, server=ONLINE_SERVER)
        leaving = self._tick(1, rF2GamePhase.GreenFlag, clock=7095.8, laps=11, in_realtime=0,
                             server=SERVER_BLANKED_ON_EXIT)
        self.assertEqual(leaving.session_id, live.session_id)
        self.connector._session_manager.emit_session_end.assert_not_called()

    def test_joining_another_server_is_a_new_session(self):
        live = self._tick(1, rF2GamePhase.GreenFlag, clock=7095.6, laps=11, server=ONLINE_SERVER)
        joined = self._tick(1, rF2GamePhase.GreenFlag, clock=311.6, laps=2,
                            server=(b"", -1138190036, 32732, 2))
        self.assertNotEqual(joined.session_id, live.session_id)

    def test_watching_from_the_box_does_not_end_the_session(self):
        """mInRealtime=0 must keep a running session live.

        It is the cockpit flag: it reads 0 while the player watches from the
        monitor or sits in the box, and drives only the overlay.
        """
        self._tick(1, rF2GamePhase.GreenFlag, clock=60.0, laps=2)
        self.connector._session_manager.emit_session_end.reset_mock()
        emitted_before = len(self.emitted)

        # Twenty seconds spent watching from the box, mid-session.
        for tick in range(20):
            self._tick(1, rF2GamePhase.GreenFlag, clock=70.0 + tick, laps=2, in_realtime=0)

        self.connector._session_manager.emit_session_end.assert_not_called()
        self.assertEqual(self.emitted[-1].status, SessionStatus.PRACTICE)
        self.assertGreater(
            len(self.emitted), emitted_before,
            "the session must keep being published while watched from the box",
        )
        self.assertIn(self.connector.get_game_state(), (GameState.LOADED, GameState.ACTIVE))

    def test_the_player_leaving_the_scoring_array_ends_the_session(self):
        """What a real departure looks like: the cockpit flag plays no part.

        Quitting to the menus removes the player's car from the scoring array,
        which ends the session with an end event rather than silently
        abandoning it.
        """
        self._tick(1, rF2GamePhase.GreenFlag, clock=60.0, laps=2)
        self.connector._session_manager.emit_session_end.reset_mock()

        self._tick(1, rF2GamePhase.GreenFlag, clock=70.0, laps=2, player_in_field=False)

        self.connector._session_manager.emit_session_end.assert_called_once()
        self.assertEqual(self.connector.get_game_state(), GameState.IDLE)

    def test_pre_race_needs_no_player_telemetry(self):
        """The grid strategy is built from stored history and the race length,
        so the pre-race session must be emitted with no player frames at all."""
        session = self._tick(10, rF2GamePhase.Garage, in_realtime=0)
        self.assertEqual(session.status, SessionStatus.PRE_RACE)
        self.assertIsNone(self.connector._last_player_telemetry)
        self.assertIsNone(self.connector.emit_session.call_args[0][1])


if __name__ == "__main__":
    unittest.main()


class HandoffFromActiveTests(unittest.TestCase):
    """A handoff must not leave the connector ACTIVE with no player telemetry.

    GameState.ACTIVE asserts player telemetry for this session has been
    validated; a handoff clears the player state, so the incoming session must
    not be emitted in ACTIVE with player_compound unset, which RaceEngineer
    rejects as contradictory data.
    """

    def setUp(self):
        self.connector = _connector()
        self.connector._game_state = GameState.LOADED
        receiver = MagicMock()
        self.connector._telemetry_receiver = receiver
        self.connector._maybe_create_telemetry_receiver = MagicMock(
            side_effect=lambda _len: setattr(self.connector, "_telemetry_receiver", receiver)
        )
        self.emits = []
        self.connector.emit_session = MagicMock(
            side_effect=lambda s, p=None: self.emits.append((s, p, self.connector.get_game_state()))
        )
        self.connector.emit_weather = MagicMock()
        self.connector._session_manager = MagicMock()
        self.version = 0

    def _tick(self, session_idx, game_phase, **kwargs):
        self.version += 1
        kwargs.setdefault("version", self.version)
        self.connector._process_session(_scoring(session_idx, game_phase, **kwargs))

    def test_a_handoff_drops_active_so_no_session_is_published_without_compounds(self):
        self._tick(10, rF2GamePhase.GreenFlag, clock=60.0, laps=5)
        # Racing, with validated player telemetry: this is what ACTIVE means.
        # The promotion itself lives in _process_drivers, which this harness
        # does not drive, so its outcome is set here.
        self.connector._last_player_telemetry = MagicMock(
            driver_name="Lorenzo", car_name="Ford Mustang LMGT3",
            class_label="GT3", lap_number=6, wheel_compounds=[MagicMock()] * 4,
        )
        self.connector._game_state = GameState.ACTIVE
        self._tick(10, rF2GamePhase.GreenFlag, clock=70.0, laps=6)
        self.assertEqual(self.connector.get_game_state(), GameState.ACTIVE)

        # The sim loads the next session; the player's telemetry is now stale.
        self._tick(1, rF2GamePhase.Garage, clock=0.0, in_realtime=0)

        self.assertIsNone(self.connector._last_player_telemetry)
        self.assertEqual(self.connector.get_game_state(), GameState.LOADED)
        published_active_without_player = [
            session for session, player, state in self.emits
            if player is None and state == GameState.ACTIVE
        ]
        self.assertEqual(published_active_without_player, [])


class CheckeredIngestionTests(unittest.TestCase):
    """During the run to the flag the connector must keep ingesting telemetry
    until the sim moves to a new session."""

    def test_process_session_keeps_returning_true_through_checkered(self):
        connector = _connector()
        connector._game_state = GameState.ACTIVE
        receiver = MagicMock()
        connector._telemetry_receiver = receiver
        connector._maybe_create_telemetry_receiver = MagicMock(
            side_effect=lambda _len: setattr(connector, "_telemetry_receiver", receiver)
        )
        connector.emit_session = MagicMock()
        connector.emit_weather = MagicMock()
        connector._session_manager = MagicMock()

        # Running, then the leader takes the flag while the player is on track.
        self.assertTrue(
            connector._process_session(
                _scoring(10, rF2GamePhase.GreenFlag, version=1, clock=60.0, laps=5, place=2)
            )
        )
        for version, clock in ((2, 600.0), (3, 610.0), (4, 620.0)):
            self.assertTrue(
                connector._process_session(
                    _scoring(10, rF2GamePhase.SessionOver, version=version,
                             clock=clock, laps=8, place=2)
                ),
                f"frame {version} must keep flowing so the final lap is recorded",
            )
        # Still ACTIVE: telemetry ingestion and the overlay stay alive.
        self.assertEqual(connector.get_game_state(), GameState.ACTIVE)
