# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""LapRecordings: the last and fastest lap of each set of conditions, and every lap when asked, kept whole."""

import json
from datetime import datetime, timezone
from uuid import UUID, uuid4

import numpy as np
import pyarrow.parquet as pq

from models.core.game_quirks import GameContext, GameQuirk
from models.session import SessionFlag, SessionStatus, TelemetrySession
from models.telemetry import WheelData
from storage.lap_recordings import FASTEST_LAP_FILE, LAST_LAP_FILE, LapRecordings, LapRecording
from player_laps import player_frame, player_lap

RECORDED_AT = datetime(2026, 9, 30, 14, 5, 9, tzinfo=timezone.utc)
LAP_UUID = UUID("0123456789abcdef0123456789abcdef")
GAME = GameContext(
    game_name="Le Mans Ultimate",
    connector="LMUConnector",
    quirks=(GameQuirk(code="no-wetness-signal", description="Reports no track wetness."),),
)
CONDITIONS = "Le_Mans_Ultimate/Circuit_de_la_Sarthe_24h-13626m/Ford_Mustang_LMGT3/wet0-temp1"


def _session(**fields) -> TelemetrySession:
    return TelemetrySession(
        **{
            "session_id": UUID("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"),
            "simulator_name": "Le Mans Ultimate",
            "track_name": "Circuit de la Sarthe: 24h",
            "track_length_meters": 13626.0,
            "status": SessionStatus.PRACTICE,
            "flag": SessionFlag.GREEN,
            "session_time_seconds": 600.0,
            "track_wetness_bucket": 0,
            "track_temp_bucket": 1,
            "player_car_name": "Ford Mustang LMGT3",
            "player_car_class": "GT3",
            "player_name": "Player",
            "player_compound": "Medium",
            "track_wetness_percent": 4.0,
            **fields,
        }
    )


def _wheels(load: float) -> list[WheelData]:
    return [
        WheelData(
            index=slot,
            tyre_overall_temp_celsius=80.0,
            brake_temp_celsius=400.0,
            tyre_pressure_kpa=170.0,
            suspension_travel_mm=load + slot,
            slip_ratio=0.0,
            slip_angle_rad=0.0,
            rps=10.0,
        )
        for slot in range(4)
    ]


def _lap(lap_time_seconds: float = 211.5, lap_uuid: UUID = LAP_UUID, **fields):
    frames = [
        player_frame(
            car_name="Ford Mustang LMGT3",
            lap_number=4,
            lap_distance_meters=50.0 * index,
            position_x=12345.678901 + index,
            speed_kph=200.0 + index,
            downforce_front_n=1500.0 + index,
            downforce_rear_n=-40.0 * index,
            lateral_g=0.5 * index,
            wheels=_wheels(10.0 * index),
        )
        for index in range(3)
    ]
    return player_lap(frames, lap_uuid=lap_uuid, lap_time_seconds=lap_time_seconds, **fields)


def _recorder(tmp_path, keep_every_lap=False) -> LapRecordings:
    return LapRecordings(tmp_path, keep_every_lap=keep_every_lap, clock=lambda: RECORDED_AT)


def _recorded(tmp_path, *laps, session=None, keep_every_lap=False, recorder=None) -> list[str]:
    recorder = recorder or _recorder(tmp_path, keep_every_lap)
    for lap in laps:
        recorder.record(lap, session or _session(), GAME)
    recorder.stop()
    return sorted(path.relative_to(tmp_path).as_posix() for path in tmp_path.rglob("*") if path.is_file())


def _read(tmp_path, name: str) -> LapRecording:
    return LapRecording.read(tmp_path / CONDITIONS / name)


def _lap_id(tmp_path, name: str) -> str:
    return _read(tmp_path, name).metadata["lap"]["id"]


def test_a_valid_lap_is_kept_as_the_last_and_the_fastest_of_its_conditions(tmp_path):
    assert _recorded(tmp_path, _lap()) == [f"{CONDITIONS}/{FASTEST_LAP_FILE}", f"{CONDITIONS}/{LAST_LAP_FILE}"]


def test_asked_to_keep_every_lap_a_lap_also_gets_a_file_of_its_own(tmp_path):
    assert f"{CONDITIONS}/20260930-140509-lap004-01234567.parquet" in _recorded(tmp_path, _lap(), keep_every_lap=True)


def test_a_recording_holds_every_numeric_channel_the_frames_carried(tmp_path):
    _recorded(tmp_path, _lap())
    columns = _read(tmp_path, LAST_LAP_FILE).columns

    np.testing.assert_array_equal(columns["speed_kph"], [200.0, 201.0, 202.0])
    np.testing.assert_array_equal(columns["downforce_front_n"], [1500.0, 1501.0, 1502.0])
    np.testing.assert_array_equal(columns["downforce_rear_n"], [0.0, -40.0, -80.0])
    np.testing.assert_array_equal(columns["lateral_g"], [0.0, 0.5, 1.0])
    np.testing.assert_array_equal(columns["yaw_rate_rad_s"], [np.nan] * 3)
    np.testing.assert_array_equal(
        columns["wheels.suspension_travel_mm"],
        [[0.0, 1.0, 2.0, 3.0], [10.0, 11.0, 12.0, 13.0], [20.0, 21.0, 22.0, 23.0]],
    )


def test_the_file_holds_a_flat_column_per_wheel_and_full_precision_only_for_place_and_clock(tmp_path):
    _recorded(tmp_path, _lap())
    schema = pq.read_schema(tmp_path / CONDITIONS / LAST_LAP_FILE)

    assert str(schema.field("wheels.suspension_travel_mm.3").type) == "float"
    assert str(schema.field("speed_kph").type) == "float"
    assert str(schema.field("position_x").type) == "double"
    assert str(schema.field("time_from_lap_start_ms").type) == "double"
    np.testing.assert_array_equal(
        _read(tmp_path, LAST_LAP_FILE).columns["position_x"], [12345.678901, 12346.678901, 12347.678901]
    )


def test_a_recording_says_what_the_lap_was_driven_in(tmp_path):
    _recorded(tmp_path, _lap())

    assert _read(tmp_path, LAST_LAP_FILE).metadata == {
        "format": "setup_whisperer.lap_recording",
        "version": 2,
        "recorded_at": "2026-09-30T14:05:09+00:00",
        "game": {
            "name": "Le Mans Ultimate",
            "connector": "LMUConnector",
            "quirks": {"no-wetness-signal": "Reports no track wetness."},
        },
        "session": {
            "id": "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa",
            "status": "PRACTICE",
            "track": "Circuit de la Sarthe: 24h",
            "track_length_m": 13626.0,
            "wetness_bucket": 0,
            "wetness_percent": 4.0,
            "temperature_bucket": 1,
        },
        "car": {"name": "Ford Mustang LMGT3", "class": "GT3", "compound": "Medium"},
        "lap": {
            "id": "01234567-89ab-cdef-0123-456789abcdef",
            "number": 4,
            "time_s": 211.5,
            "is_valid": True,
            "is_racing_valid": True,
            "is_complete": True,
            "is_full_coverage": True,
            "validation_cause": None,
            "frame_count": 3,
            "pit_stop_count": 0,
            "segment_count": 0,
            "missing_segment_count": 0,
            "flags": {
                "game_invalid": False,
                "flag": False,
                "pit": False,
                "jitter": False,
                "teleport": False,
                "out_of_track": False,
                "impossible_avg_speed": False,
                "time_frame_mismatch": False,
                "frame_gap": False,
            },
        },
    }


def test_a_lap_that_does_not_count_is_recorded_with_the_reason(tmp_path):
    _recorded(tmp_path, _lap(is_valid=False, has_pit=True))
    lap = _read(tmp_path, LAST_LAP_FILE).metadata["lap"]

    assert (lap["is_valid"], lap["is_racing_valid"], lap["validation_cause"]) == (False, False, "pit_lane_on_lap")
    assert lap["flags"]["pit"] is True


def test_an_invalid_lap_replaces_the_last_but_never_the_fastest(tmp_path):
    valid, spun = _lap(211.5, uuid4()), _lap(240.0, uuid4(), is_valid=False, has_out_of_track=True)
    _recorded(tmp_path, valid, spun)

    assert _lap_id(tmp_path, LAST_LAP_FILE) == str(spun.lap_uuid)
    assert _lap_id(tmp_path, FASTEST_LAP_FILE) == str(valid.lap_uuid)


def test_only_a_quicker_valid_lap_replaces_the_fastest(tmp_path):
    first, slower, quicker = _lap(211.5, uuid4()), _lap(212.0, uuid4()), _lap(210.9, uuid4())
    _recorded(tmp_path, first, slower)
    assert _lap_id(tmp_path, FASTEST_LAP_FILE) == str(first.lap_uuid)

    _recorded(tmp_path, quicker)
    assert _lap_id(tmp_path, FASTEST_LAP_FILE) == str(quicker.lap_uuid)


def test_the_fastest_kept_by_an_earlier_run_is_beaten_only_by_a_quicker_lap(tmp_path):
    best, slower = _lap(211.5, uuid4()), _lap(212.0, uuid4())
    _recorded(tmp_path, best)
    _recorded(tmp_path, slower, recorder=_recorder(tmp_path))

    assert _lap_id(tmp_path, FASTEST_LAP_FILE) == str(best.lap_uuid)
    assert _lap_id(tmp_path, LAST_LAP_FILE) == str(slower.lap_uuid)


def test_an_unreadable_fastest_is_replaced_by_the_next_valid_lap(tmp_path):
    (tmp_path / CONDITIONS).mkdir(parents=True)
    (tmp_path / CONDITIONS / FASTEST_LAP_FILE).write_bytes(b"not parquet")
    _recorded(tmp_path, _lap(300.0))

    assert _lap_id(tmp_path, FASTEST_LAP_FILE) == str(LAP_UUID)


def test_a_lap_not_timed_or_not_covering_the_track_is_kept_only_when_every_lap_is(tmp_path):
    partial = [_lap(lap_uuid=uuid4(), is_complete=False), _lap(lap_uuid=uuid4(), is_full_coverage=False)]
    assert _recorded(tmp_path, *partial) == []

    kept = _recorded(tmp_path, *partial, keep_every_lap=True)
    assert len(kept) == 2 and not any(path.endswith((LAST_LAP_FILE, FASTEST_LAP_FILE)) for path in kept)


def test_each_weather_bucket_and_layout_keeps_its_own_laps(tmp_path):
    recorder = _recorder(tmp_path)
    recorder.record(_lap(), _session(), GAME)
    recorder.record(_lap(), _session(track_wetness_bucket=2, track_temp_bucket=0), GAME)
    recorder.record(_lap(), _session(track_length_meters=13240.4), GAME)
    recorder.stop()

    assert sorted(path.parent.relative_to(tmp_path).as_posix() for path in tmp_path.rglob(LAST_LAP_FILE)) == [
        "Le_Mans_Ultimate/Circuit_de_la_Sarthe_24h-13240m/Ford_Mustang_LMGT3/wet0-temp1",
        CONDITIONS,
        "Le_Mans_Ultimate/Circuit_de_la_Sarthe_24h-13626m/Ford_Mustang_LMGT3/wet2-temp0",
    ]


def test_the_session_is_read_when_the_lap_is_handed_over(tmp_path):
    session = _session()
    recorder = _recorder(tmp_path)
    recorder.record(_lap(), session, GAME)
    session.track_wetness_bucket = 3
    recorder.stop()

    assert _read(tmp_path, LAST_LAP_FILE).metadata["session"]["wetness_bucket"] == 0


def test_stopping_writes_every_lap_still_queued(tmp_path):
    recorder = _recorder(tmp_path, keep_every_lap=True)
    for number in range(1, 6):
        recorder.record(player_lap([player_frame(lap_number=number)]), _session(), GAME)
    recorder.stop()

    assert len(list(tmp_path.rglob("*-lap*.parquet"))) == 5
    assert not list(tmp_path.rglob("*.part"))


def test_a_recording_written_before_recordings_were_parquet_still_reads(tmp_path):
    path = tmp_path / "old.npz"
    np.savez_compressed(path, metadata=np.array(json.dumps({"version": 1})), speed_kph=np.array([1.0, 2.0]))

    recording = LapRecording.read(path)
    assert recording.metadata == {"version": 1}
    np.testing.assert_array_equal(recording.columns["speed_kph"], [1.0, 2.0])
