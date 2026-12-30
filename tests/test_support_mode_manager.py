# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Support-mode auto-detection compares a lifecycle status enum, not a display string."""

import unittest
from unittest.mock import MagicMock

from models.session import SessionType
from utils.support_mode_manager import SupportModeManager


class MaybeAutoSetModeTests(unittest.TestCase):
    def setUp(self):
        self.manager = SupportModeManager(MagicMock())
        self.manager.set_mode = MagicMock()

    def test_race_selects_race_mode(self):
        self.manager.maybe_auto_set_mode(SessionType.RACE, None, None)
        self.manager.set_mode.assert_called_once_with(self.manager.RACE_MODE)

    def test_non_race_does_not_select_race_mode(self):
        """A non-race status does not select race mode."""
        for session_type in (SessionType.PRACTICE, SessionType.QUALIFYING):
            self.manager.set_mode.reset_mock()
            self.manager.maybe_auto_set_mode(session_type, None, None)
            calls = [c.args[0] for c in self.manager.set_mode.call_args_list]
            self.assertNotIn(self.manager.RACE_MODE, calls)

    def test_player_override_wins(self):
        self.manager._mode_set_by_player = True
        self.manager.maybe_auto_set_mode(SessionType.RACE, None, None)
        self.manager.set_mode.assert_not_called()


if __name__ == "__main__":
    unittest.main()
