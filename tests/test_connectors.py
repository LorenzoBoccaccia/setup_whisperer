# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

import unittest
from unittest.mock import MagicMock, patch, ANY
import struct
import mmap
from game_monitor.connectors.assetto_corsa.ac_connector import AssettoCorsaConnector
from game_monitor.connectors.assetto_corsa.memory_layout import ACPhysics, ACGraphics, ACStatic
from game_monitor.connectors.assetto_corsa_competizione.acc_connector import AssettoCorsaCompetizioneConnector
from game_monitor.connectors.assetto_corsa_competizione.udp_high_level_listener import UDPHighLevelListener
from game_monitor.connectors.lmu.lmu_connector import LMUConnector
from game_monitor.connectors.lmu.rfactor2_shared_memory import rF2Telemetry, rF2Scoring, rF2ScoringInfo
from models.session import SessionStatus, SessionType
from models.core import GameState
from voice.voice_client import VoiceClient

class TestAssettoCorsaConnector(unittest.TestCase):
    def setUp(self):
        self.mock_voice = MagicMock(spec=VoiceClient)
        # Patch mmap to avoid real shared memory access
        self.mmap_patcher = patch('mmap.mmap')
        self.mock_mmap_cls = self.mmap_patcher.start()
        self.mock_mmap = self.mock_mmap_cls.return_value
        # Ensure mmap behaves like a buffer
        self.mock_mmap.__enter__.return_value = self.mock_mmap

        self.ac_physics_patcher = patch('game_monitor.connectors.assetto_corsa.ac_connector.ACPhysics')
        self.mock_ac_physics = self.ac_physics_patcher.start()

        self.ac_graphics_patcher = patch('game_monitor.connectors.assetto_corsa.ac_connector.ACGraphics')
        self.mock_ac_graphics = self.ac_graphics_patcher.start()

        self.ac_static_patcher = patch('game_monitor.connectors.assetto_corsa.ac_connector.ACStatic')
        self.mock_ac_static = self.ac_static_patcher.start()

        self.connector = AssettoCorsaConnector(self.mock_voice)

    def tearDown(self):
        patch.stopall()

    def test_update_state_connected(self):
        mock_physics = MagicMock()
        mock_physics.packetId = 1
        mock_physics.gas = 1.0
        mock_physics.speedKmh = 100.0
        mock_physics.rpms = 5000
        self.mock_ac_physics.from_buffer.return_value = mock_physics
        self.mock_ac_physics.from_buffer_copy.return_value = mock_physics

        mock_graphics = MagicMock()
        mock_graphics.status = 1 # AC_LIVE
        mock_graphics.completedLaps = 5
        mock_graphics.iCurrentTime = 10000
        mock_graphics.session = 2 # Race
        mock_graphics.tyreCompound = b"Soft"
        self.mock_ac_graphics.from_buffer.return_value = mock_graphics
        self.mock_ac_graphics.from_buffer_copy.return_value = mock_graphics

        mock_static = MagicMock()
        mock_static.track = b"Monza"
        mock_static.carModel = b"Ferrari"
        mock_static.playerName = b"Player"
        mock_static.playerNick = b"Nick"
        mock_static.sectorCount = 3
        self.mock_ac_static.from_buffer.return_value = mock_static
        self.mock_ac_static.from_buffer_copy.return_value = mock_static

        self.connector.update_state()

    def test_update_state_disconnected(self):
        self.mock_mmap_cls.side_effect = FileNotFoundError("No shared memory")

        self.connector.update_state()

        self.assertEqual(self.connector.get_game_state(), GameState.DISCONNECTED)

class TestACCConnector(unittest.TestCase):
    def setUp(self):
        self.mock_voice = MagicMock(spec=VoiceClient)

        # Patch UDPHighLevelListener to avoid networking
        self.udp_patcher = patch('game_monitor.connectors.assetto_corsa_competizione.acc_connector.UDPHighLevelListener')
        self.mock_udp_cls = self.udp_patcher.start()
        self.mock_udp = self.mock_udp_cls.return_value

        # Mock load_broadcasting_config
        self.config_patcher = patch('game_monitor.connectors.assetto_corsa_competizione.acc_connector.load_broadcasting_config')
        self.mock_config = self.config_patcher.start()
        self.mock_config.return_value.updListenerPort = 9000
        self.mock_config.return_value.connectionPassword = "asd"
        self.mock_config.return_value.commandPassword = ""

        self.connector = AssettoCorsaCompetizioneConnector(self.mock_voice)

    def tearDown(self):
        patch.stopall()

    def test_start_stop(self):
        # Mock mmap opening which happens in start()
        with patch('mmap.mmap'):
            self.connector.start()
            self.mock_udp.start.assert_called()

            self.connector.stop()
            self.mock_udp.stop.assert_called()

class TestLMUConnector(unittest.TestCase):
    def setUp(self):
        self.mock_voice = MagicMock(spec=VoiceClient)
        self.mmap_patcher = patch('mmap.mmap')
        self.mock_mmap_cls = self.mmap_patcher.start()
        self.mock_mmap = self.mock_mmap_cls.return_value
        self.mock_mmap.__enter__.return_value = self.mock_mmap

        self.connector = LMUConnector(self.mock_voice)

    def tearDown(self):
        patch.stopall()

    def test_start_stop(self):
        # Game not running: mmap raises and the connector stays DISCONNECTED.
        # (A MagicMock buffer would instead crash the thread in from_buffer_copy.)
        self.mock_mmap_cls.side_effect = FileNotFoundError("No shared memory")
        self.connector.start()
        self.connector.stop()

    def test_update_state(self):
        mock_telemetry = MagicMock(spec=rF2Telemetry)
        mock_scoring = MagicMock(spec=rF2Scoring)

        self.connector._game_state = GameState.LOADED

        with patch.object(self.connector, '_read_buffers_atomic', return_value=(mock_telemetry, mock_scoring)), \
             patch.object(self.connector, '_process_session', return_value=True), \
             patch.object(self.connector, '_process_drivers') as mock_process:
            self.connector.update_state()
            mock_process.assert_called_once_with(mock_scoring, mock_telemetry)

if __name__ == '__main__':
    unittest.main()
