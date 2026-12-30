# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

import sys
import types
import unittest
from unittest.mock import patch

from voice.voice_client import PrintVoiceClient, VoiceModuleClient


class _StubThread:
    def __init__(self, loads: bool = True):
        self._loads = loads
        self.started = False
        self.loaded_before_start = None

    def load_voice(self, voice_key: str) -> bool:
        self.loaded_before_start = voice_key if not self.started else None
        return self._loads

    def start(self) -> None:
        self.started = True


def _stub_voice_module(available: dict, loads: bool = True) -> types.ModuleType:
    """A stand-in for voice.voice that neither loads a model nor touches audio."""
    module = types.ModuleType("voice.voice")
    module.voice_player_thread = _StubThread(loads)
    module.VOICE_MAP = {"linnet-en-m1": {"speaker_name": "Linnet M1"}}
    module.get_available_voices = lambda: available
    return module


class TestVoiceModuleClientStart(unittest.TestCase):
    """A real TTS client with no model on disk refuses to run."""

    def _client(self, available: dict, loads: bool = True) -> VoiceModuleClient:
        module = _stub_voice_module(available, loads)
        with patch.dict(sys.modules, {"voice.voice": module}):
            client = VoiceModuleClient()
            self._module = module
            return client

    def test_start_raises_when_no_voice_models_are_present(self):
        client = self._client({})
        with patch.dict(sys.modules, {"voice.voice": self._module}):
            with self.assertRaises(RuntimeError) as caught:
                client.start(None)
        self.assertIn("No TTS voice models found", str(caught.exception))
        self.assertFalse(self._module.voice_player_thread.started)

    def test_start_names_the_expected_layout_and_a_known_voice_key(self):
        client = self._client({})
        with patch.dict(sys.modules, {"voice.voice": self._module}):
            with self.assertRaises(RuntimeError) as caught:
                client.start(None)
        message = str(caught.exception)
        self.assertIn("linnet/linnet-en-35m.fp16.safetensors", message)
        self.assertIn("linnet/tokenizer.model", message)
        self.assertIn("linnet/voices/<voice-key>.npy", message)
        self.assertIn("linnet-en-m1", message)

    def test_start_runs_the_thread_when_a_model_is_present(self):
        client = self._client({"linnet-en-m1": {"language": "en_US"}})
        with patch.dict(sys.modules, {"voice.voice": self._module}):
            client.start("linnet-en-m1")
        self.assertTrue(self._module.voice_player_thread.started)

    def test_the_model_is_loaded_before_the_voice_thread_runs(self):
        # A load on the running voice thread would overlap the tracking loop and
        # keep the first coaching call waiting.
        client = self._client({"linnet-en-m1": {"language": "en_US"}})
        with patch.dict(sys.modules, {"voice.voice": self._module}):
            client.start("linnet-en-m1")
        self.assertEqual(self._module.voice_player_thread.loaded_before_start, "linnet-en-m1")

    def test_start_raises_when_the_chosen_voice_fails_to_load(self):
        client = self._client({"linnet-en-m1": {"language": "en_US"}}, loads=False)
        with patch.dict(sys.modules, {"voice.voice": self._module}):
            with self.assertRaises(RuntimeError):
                client.start("linnet-en-m1")
        self.assertFalse(self._module.voice_player_thread.started)


class TestPrintVoiceClientStart(unittest.TestCase):
    """The print client speaks by other means, so it has nothing to validate."""

    def test_start_is_a_no_op_despite_reporting_no_voices(self):
        client = PrintVoiceClient()
        self.assertEqual(client.get_available_voices(), {})
        client.start(None)


if __name__ == "__main__":
    unittest.main()
