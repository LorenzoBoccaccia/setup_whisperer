# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Coaches stay silent until the player reaches the timed part of the track.

Grid formation and the out-lap are not racing, so proximity and rejoin callouts
must not fire there. The sector index is derived from the reference lap's own
braking phases, and the single latch lives on the registry every coach reads.
"""
from types import SimpleNamespace

import pytest

from game_monitor.tracking.driver_registry import DriverRegistry
from models.events.event_models import SegmentData
from models.track.segmented_lap import SegmentedLap

FIRST_SECTOR_INDEX = 12


def _lap_with_benchmarks(benchmarks):
    lap = SegmentedLap(3510.0)
    lap.sector_benchmarks = benchmarks
    return lap


def _track(reference_lap):
    return SimpleNamespace(layoutLength=3510.0, reference_lap=reference_lap)


def _player(lap_number):
    return SimpleNamespace(driver_id="player", lap_number=lap_number)


def _segment_data(segment_index, player):
    return SegmentData(
        segment_index=segment_index,
        elapsed_seconds=1.0,
        player_driver_id=player.driver_id,
        player=player,
        drivers={},
    )


def _registry_at(reference_lap):
    registry = DriverRegistry(track_length_m=3510.0)
    registry.set_track_info(_track(reference_lap))
    return registry


def test_first_sector_start_index_is_lowest_populated_benchmark():
    lap = _lap_with_benchmarks({40: object(), FIRST_SECTOR_INDEX: object()})
    assert lap.first_sector_start_index == FIRST_SECTOR_INDEX


def test_first_sector_start_index_ignores_unpopulated_benchmarks():
    # Index 5 was scanned and rejected (no braking before the next boundary),
    # so it is not where the timed track begins.
    lap = _lap_with_benchmarks({5: None, FIRST_SECTOR_INDEX: object()})
    assert lap.first_sector_start_index == FIRST_SECTOR_INDEX


def test_first_sector_start_index_raises_without_benchmarks():
    with pytest.raises(ValueError):
        _lap_with_benchmarks({}).first_sector_start_index


def test_first_sector_start_index_is_stable_once_derived():
    lap = _lap_with_benchmarks({FIRST_SECTOR_INDEX: object()})
    assert lap.first_sector_start_index == FIRST_SECTOR_INDEX
    # A second reference lap cannot retro-edit this one's answer.
    lap.sector_benchmarks[3] = object()
    assert lap.first_sector_start_index == FIRST_SECTOR_INDEX


def test_gate_starts_closed():
    assert _registry_at(_lap_with_benchmarks({})).player_has_reached_timed_track() is False


def test_gate_opens_when_player_crosses_first_sector_on_lap_one():
    registry = _registry_at(_lap_with_benchmarks({FIRST_SECTOR_INDEX: object()}))
    player = _player(lap_number=1)

    registry.emit_segment_completed(_segment_data(FIRST_SECTOR_INDEX, player), None)

    assert registry.player_has_reached_timed_track() is True


def test_gate_stays_closed_before_the_first_sector_marker():
    registry = _registry_at(_lap_with_benchmarks({FIRST_SECTOR_INDEX: object()}))
    player = _player(lap_number=1)

    registry.emit_segment_completed(_segment_data(FIRST_SECTOR_INDEX - 3, player), None)

    assert registry.player_has_reached_timed_track() is False


def test_gate_opens_for_a_player_who_joined_past_the_first_lap():
    # Nobody watched the crossing, so the lap number has to stand in for it.
    registry = _registry_at(_lap_with_benchmarks({FIRST_SECTOR_INDEX: object()}))

    registry.emit_player_frame_update({}, _player(lap_number=5), None, None, None)

    assert registry.player_has_reached_timed_track() is True


def test_gate_opens_without_a_reference_lap_when_past_the_first_lap():
    # The track is registered before any reference lap loads; the catch-up path
    # must not depend on one being present.
    registry = _registry_at(None)

    registry.emit_player_frame_update({}, _player(lap_number=5), None, None, None)

    assert registry.player_has_reached_timed_track() is True


def test_gate_closes_on_session_change():
    registry = _registry_at(_lap_with_benchmarks({FIRST_SECTOR_INDEX: object()}))
    registry.emit_player_frame_update({}, _player(lap_number=5), None, None, None)

    registry.emit_session_change(SimpleNamespace(), "new session")

    assert registry.player_has_reached_timed_track() is False


def test_gate_closes_on_session_end():
    registry = _registry_at(_lap_with_benchmarks({FIRST_SECTOR_INDEX: object()}))
    registry.emit_player_frame_update({}, _player(lap_number=5), None, None, None)

    registry.emit_session_end(SimpleNamespace())

    assert registry.player_has_reached_timed_track() is False


def test_every_listener_sees_the_gate_already_open_on_the_crossing_frame():
    # The latch lives on the registry: each coach flipping its own copy would
    # let one coach open while another is still gated on the crossing frame.
    registry = _registry_at(_lap_with_benchmarks({FIRST_SECTOR_INDEX: object()}))
    observed = []

    class _Listener:
        def __getattr__(self, _name):
            def _record(*_args, **_kwargs):
                observed.append(registry.player_has_reached_timed_track())
            return _record

    registry.add_listener(_Listener())
    registry.add_listener(_Listener())

    registry.emit_segment_completed(_segment_data(FIRST_SECTOR_INDEX, _player(lap_number=1)), None)

    assert observed == [True, True]
