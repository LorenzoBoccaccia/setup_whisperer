# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later


import dataclasses
import sqlite3
import pickle
import shutil
import tempfile
import os
import sys
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

# Namespaced so a test run cannot touch the app's messages.log.
TEST_LOG_FILE = str(REPO_ROOT / "tests.log")

from game_monitor.events.telemetry_receiver import TelemetryReceiver
from models.core import ControllerDataAccess, GameState
from models.core import GameState
from models.session import SessionStatus
from game_monitor.tracking.session_state_manager import SessionStateManager
from models.session import RaceType, SessionFlag, SessionStatus, SessionType, TelemetrySession
from models.telemetry import DriverTelemetry, PlayerTelemetry, TelemetryLap, WheelCompoundData, WheelData
from voice.voice_client import PrintVoiceClient
from utils.logging_config import setup_logging
from storage.database import DatabaseManager
from storage.lap_recordings import LapRecordings, LapRecording
from models.core.game_quirks import GameContext
from coaching.traffic_manager import TrafficCoach
from coaching.awareness_manager import AwarenessCoach
from models.events import (
    SessionChangeEvent,
    SessionEndEvent,
    WeatherChangedEvent,
    TyreChangedEvent,
    PlayerCarChangedEvent,
    PlayerFrameUpdateEvent,
    PitEntryEvent,
    PitExitEvent,
)

class _StubTrackingConnector:
    def __init__(self) -> None:
        self._telemetry_receiver: Optional[TelemetryReceiver] = None
        self._game_state = GameState.ACTIVE

    def set_receiver(self, receiver: TelemetryReceiver):
        self._telemetry_receiver = receiver
        
    def get_game_state(self) -> GameState:
        return self._game_state

    def _append_session_change(self, event: SessionChangeEvent) -> None:
        if self._telemetry_receiver: self._telemetry_receiver.on_session_change(event)

    def _append_session_end(self, event: SessionEndEvent) -> None:
        if self._telemetry_receiver: self._telemetry_receiver.on_session_end(event)

    def _append_weather_changed(self, event: WeatherChangedEvent) -> None:
        if self._telemetry_receiver: self._telemetry_receiver.on_weather_changed(event)

    def _append_tyre_changed(self, event: TyreChangedEvent) -> None:
        if self._telemetry_receiver: self._telemetry_receiver.on_tyre_changed(event)

    def _append_player_car_changed(self, event: PlayerCarChangedEvent) -> None:
        if self._telemetry_receiver: self._telemetry_receiver.on_player_car_changed(event)

    def _append_player_frame_update(self, event: PlayerFrameUpdateEvent) -> None:
        if self._telemetry_receiver: self._telemetry_receiver.on_player_frame_update(event)

    def _append_pit_entry(self, event: PitEntryEvent) -> None:
        if self._telemetry_receiver: self._telemetry_receiver.on_pit_entry(event)

    def _append_pit_exit(self, event: PitExitEvent) -> None:
        if self._telemetry_receiver: self._telemetry_receiver.on_pit_exit(event)


class _ConnectorManagerStub:
    def __init__(self, connector) -> None:
        self._connector = connector

    def active_connectors(self):
        return [self._connector]

    def set_connector(self, connector) -> None:
        pass

    def stop(self) -> None:
        return None


def _load_laps_from_db(db_path: str):
    with sqlite3.connect(db_path) as conn:
        c = conn.cursor()

        c.execute("SELECT payload FROM lap_buckets WHERE is_player_lap = 1")
        player_row = c.fetchone()
        if not player_row:
            raise ValueError("No player lap found in database")
        player_snapshot = pickle.loads(player_row[0])
        if not player_snapshot.top_laps:
            raise ValueError("Player bucket has no laps")
        player_lap = player_snapshot.top_laps[0]

        c.execute("SELECT payload FROM lap_buckets WHERE is_player_lap IS NULL OR is_player_lap = 0")
        opponent_row = c.fetchone()
        if not opponent_row:
             raise ValueError("No opponent lap found in database")
        
        opponent_snapshot = pickle.loads(opponent_row[0])
        if not opponent_snapshot.top_laps:
            raise ValueError("Opponent bucket has no laps")
        opponent_lap = opponent_snapshot.top_laps[0]
        
    return player_lap, opponent_lap


def _bump_lap_frame(frame: DriverTelemetry) -> DriverTelemetry | PlayerTelemetry:
    return dataclasses.replace(
        frame,
        lap_number=frame.lap_number + 1,
        lap_progress=0.0,
        lap_distance_meters=0.0,
        time_from_lap_start_ms=0.0,
        session_time_s=frame.session_time_s + 0.1,
    )


def test_smoke_replay_real_lap():
    setup_logging(TEST_LOG_FILE)

    original_db_path = REPO_ROOT / "test_records.database"
    if not original_db_path.exists():
         raise FileNotFoundError(f"Database not found at {original_db_path}")

    with tempfile.NamedTemporaryFile(suffix=".database", delete=False) as tmp_db:
        tmp_db_path = tmp_db.name
    recordings_path = Path(tempfile.mkdtemp())

    try:
        shutil.copy2(original_db_path, tmp_db_path)

        DatabaseManager._instance = None
        DatabaseManager._initialized = False
        _ = DatabaseManager.get_instance(tmp_db_path)

        voice_client = PrintVoiceClient()
        
        player_lap, other_lap = _load_laps_from_db(tmp_db_path)

        with sqlite3.connect(tmp_db_path) as conn:
            c = conn.cursor()
            c.execute("SELECT layout_length, wetness, temperature, tyre_compound, simulator, track FROM lap_buckets WHERE is_player_lap = 1 LIMIT 1")
            row = c.fetchone()

        if row:
            layout_length_m, wetness_bucket, temperature_bucket, compound, simulator, track = row
        else:
             raise ValueError("Could not fetch metadata from DB")

        wetness_map = {0: 0, 1: 40, 2: 60, 3: 90}
        temp_map = {0: 10.0, 1: 20.0, 2: 35.0}

        wetness = wetness_map.get(wetness_bucket, 0)
        track_temp = temp_map.get(temperature_bucket, 20.0)
        air_temp = track_temp

        with (
            patch.object(DatabaseManager, "load_setting", autospec=True, return_value=None),
            patch.object(DatabaseManager, "save_setting", autospec=True, return_value=None),
            patch.object(TrafficCoach, "analyze_traffic", return_value=None),
            patch.object(AwarenessCoach, "on_player_telemetry_update", return_value=None),
        ):
            connector_stub = _StubTrackingConnector()
            session_manager = SessionStateManager(tracking_connector=connector_stub)
            
            lap_recordings = LapRecordings(recordings_path, keep_every_lap=True)
            receiver = TelemetryReceiver(
                track_length_m=layout_length_m,
                voice_client=voice_client,
                session_manager=session_manager,
                game_context=lambda: GameContext(game_name=simulator, connector="replay"),
                lap_recordings=lap_recordings,
            )
            connector_stub.set_receiver(receiver)
            
            engineer = receiver.race_engineer
            
            session_id = uuid4()
            start_time = player_lap.frames[0].session_time_s
            player_name = player_lap.driver_id
            if not player_name:
                raise ValueError("player_lap.driver_id is required for TelemetrySession")
            
            session = TelemetrySession(
                session_id=session_id,
                simulator_name=simulator,
                track_name=track,
                track_length_meters=layout_length_m,
                status=SessionStatus.PRACTICE,
                race_type=RaceType.LAP,
                session_total=20.0,
                flag=SessionFlag.GREEN,
                session_time_seconds=start_time,
                track_wetness_bucket=wetness_bucket,
                track_temp_bucket=temperature_bucket,
                player_car_name=player_lap.car_name,
                player_car_class=player_lap.frames[0].class_label,
                player_name=player_name,
                player_compound=compound
            )
            
            # RaceEngineer reads two independent axes off the registry: the
            # lifecycle status (where the session is) and the game state (what
            # data the connector has validated).
            receiver.registry.set_session_status(SessionStatus.RACE)
            receiver.registry.set_game_state(GameState.ACTIVE)
            
            session_manager.emit_session(session, None, connector_stub)
            session_manager.emit_weather(wetness, air_temp, track_temp, connector_stub)
            
            player_frame_0 = dataclasses.replace(player_lap.frames[0], driver_name=player_name)
            
            player_frames = sorted(player_lap.frames, key=lambda f: f.session_time_s)
            other_frames = sorted(other_lap.frames, key=lambda f: f.session_time_s)

            p_start = player_frames[0].session_time_s
            o_start = other_frames[0].session_time_s
            time_offset = p_start - o_start

            adjusted_frames = []
            for f in player_frames:
                adjusted_frames.append(f)

            for f in other_frames:
                new_frame = dataclasses.replace(f, session_time_s=f.session_time_s + time_offset)
                adjusted_frames.append(new_frame)

            frames = sorted(adjusted_frames, key=lambda f: f.session_time_s)

            max_p_frame = max((f for f in frames if f.driver_id == player_lap.driver_id), key=lambda x: x.session_time_s)
            max_o_frame = max((f for f in frames if f.driver_id == other_lap.driver_id), key=lambda x: x.session_time_s)
            
            last_frames = {
                player_lap.driver_id: max_p_frame,
                other_lap.driver_id: max_o_frame,
            }
            lap_times = {
                player_lap.driver_id: player_lap.lap_time_seconds,
                other_lap.driver_id: other_lap.lap_time_seconds,
            }


            drivers_snapshot = dict(receiver.registry)
            
            engineer.tick_with_driver_info(
                drivers_snapshot, 
                receiver.get_session_info() or session
            )

            for idx, frame in enumerate(frames, start=1):
                current_weather = session_manager.get_current_weather()
                
                if frame.is_player:
                    # Player frames must already be PlayerTelemetry; upgrade from
                    # DriverTelemetry is impossible without the player-only fields.
                    if not isinstance(frame, PlayerTelemetry):
                        raise TypeError(
                            f"is_player frame must be PlayerTelemetry, got {type(frame).__name__}"
                        )
                    pt = frame
                        
                    receiver.ingest_player_frame(
                        telemetry=pt,
                        flag_yellow=False,
                        flag_other=False,
                        lap_time_seconds=None,
                        session=session,
                        session_state_manager=session_manager,
                        game_state=GameState.ACTIVE,
                        tracking_connector=connector_stub,
                    )
                else:
                    receiver.ingest_driver_frame(
                        telemetry=frame,
                        flag_yellow=False,
                        flag_other=False,
                        lap_time_seconds=None,
                        session=session,
                        weather=current_weather,
                        session_info=session,
                        game_state=GameState.ACTIVE,
                        tracking_connector=connector_stub,
                    )

                if frame.driver_id in last_frames and frame == last_frames[frame.driver_id]:
                     next_frame = _bump_lap_frame(frame)
                     if next_frame.is_player:
                         receiver.ingest_player_frame(
                            telemetry=next_frame,
                            flag_yellow=False,
                            flag_other=False,
                            lap_time_seconds=lap_times[frame.driver_id],
                            session=session,
                            session_state_manager=session_manager,
                            game_state=GameState.ACTIVE,
                            tracking_connector=connector_stub,
                         )
                     else:
                         receiver.ingest_driver_frame(
                            telemetry=next_frame,
                            flag_yellow=False,
                            flag_other=False,
                            lap_time_seconds=lap_times[frame.driver_id],
                            session=session,
                            weather=current_weather,
                            session_info=session,
                            game_state=GameState.ACTIVE,
                            tracking_connector=connector_stub,
                         )

                if idx % 10 == 0:
                     engineer.tick_with_driver_info(
                        dict(receiver.registry),
                        receiver.get_session_info() or session
                    )

            engineer.tick_with_driver_info(
                dict(receiver.registry),
                receiver.get_session_info() or session
            )

            # Lap finalization runs on a background worker; block until the
            # final lap is processed and its results installed.
            engineer.flush_pending_laps(timeout=10.0)

            assert engineer is not None
            assert engineer.trackInfo is not None, "Track info missing after replay"
            assert engineer.trackInfo.last_player_lap is not None, "Player lap not recorded"
            assert engineer.trackInfo.reference_lap is not None, "Reference lap not loaded from DB"
            
            ux_snapshot = engineer.get_latest_ux_snapshot()
            assert ux_snapshot is not None, "UX snapshot missing"
            
            rec = engineer.telemetry_coach.last_lap_recommendation
            if rec:
                print(rec[0])

            lap_recordings.stop()
            (recorded_path,) = recordings_path.rglob("*-lap*.parquet")
            recorded = LapRecording.read(recorded_path)
            assert recorded.metadata["car"]["name"] == player_lap.car_name
            assert recorded.metadata["game"]["name"] == simulator
            assert len(recorded.columns["speed_kph"]) == len(player_lap.frames)
            assert recorded.columns["wheels.suspension_travel_mm"].shape == (len(player_lap.frames), 4)

    finally:
        shutil.rmtree(recordings_path, ignore_errors=True)
        DatabaseManager._instance = None
        DatabaseManager._initialized = False
        if os.path.exists(tmp_db_path):
            try:
                os.remove(tmp_db_path)
            except OSError:
                pass
