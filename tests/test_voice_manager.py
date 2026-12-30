# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

import unittest
from unittest.mock import MagicMock

from utils.constants import DEFAULT_VOICE_KEY
from utils.voice_manager import choose_voice_key


def _db(stored_voice_key):
    db = MagicMock()
    db.load_setting.return_value = stored_voice_key
    return db


class TestChooseVoiceKey(unittest.TestCase):
    """One decision of which voice speaks, shared by startup and the engineer."""

    def test_the_last_chosen_voice_while_it_is_installed(self):
        installed = {DEFAULT_VOICE_KEY: {}, "linnet-en-f1": {}}
        self.assertEqual(choose_voice_key(_db("linnet-en-f1"), installed), "linnet-en-f1")

    def test_the_default_once_the_last_chosen_voice_is_gone(self):
        installed = {"linnet-en-f1": {}, DEFAULT_VOICE_KEY: {}}
        self.assertEqual(choose_voice_key(_db("vits-piper-en_US-john-medium"), installed), DEFAULT_VOICE_KEY)

    def test_any_installed_voice_without_the_default(self):
        installed = {"linnet-en-f1": {}}
        self.assertEqual(choose_voice_key(_db(None), installed), "linnet-en-f1")

    def test_none_with_nothing_installed(self):
        self.assertIsNone(choose_voice_key(_db(None), {}))


if __name__ == "__main__":
    unittest.main()
