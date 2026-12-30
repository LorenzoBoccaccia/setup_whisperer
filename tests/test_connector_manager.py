# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""ConnectorManager: what it builds each sim's connector with."""

from contextlib import ExitStack
from unittest.mock import MagicMock, patch

from game_monitor.connectors.assetto_corsa import AssettoCorsaConnector
from game_monitor.connectors.assetto_corsa_competizione import AssettoCorsaCompetizioneConnector
from game_monitor.connectors.beamng.beamng_connector import BeamNGConnector
from game_monitor.connectors.lmu import LMUConnector
from game_monitor.connectors.manager import ConnectorManager
from storage.lap_recordings import LapRecordings
from voice.voice_client import VoiceClient

CONNECTOR_TYPES = (AssettoCorsaConnector, AssettoCorsaCompetizioneConnector, BeamNGConnector, LMUConnector)


def _built_with(manager: ConnectorManager) -> dict:
    """What each connector type is constructed with when every one of the manager's games starts."""
    with ExitStack() as patches:
        inits = {
            connector_type: patches.enter_context(patch.object(connector_type, "__init__", return_value=None))
            for connector_type in CONNECTOR_TYPES
        }
        for factory in manager._connector_factories.values():
            factory()
    return {connector_type: [call.kwargs for call in init.call_args_list] for connector_type, init in inits.items()}


def test_every_connector_is_built_with_the_lap_recordings():
    voice = MagicMock(spec=VoiceClient)
    recorder = MagicMock(spec=LapRecordings)

    for connector_type, constructions in _built_with(ConnectorManager(voice, lap_recordings=recorder)).items():
        assert constructions, connector_type.__name__
        for construction in constructions:
            assert construction == {"voice_client": voice, "lap_recordings": recorder}, connector_type.__name__


def test_without_a_recorder_no_connector_records_laps():
    voice = MagicMock(spec=VoiceClient)

    for constructions in _built_with(ConnectorManager(voice)).values():
        for construction in constructions:
            assert construction == {"voice_client": voice, "lap_recordings": None}
