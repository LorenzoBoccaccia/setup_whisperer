# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""The installed CSP app is kept identical to the bundled one, file for file."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from game_monitor.connectors.assetto_corsa.csp_app_installer import (
    BUNDLED_APP,
    install_csp_app,
    sync_csp_app,
)


def _tree(folder: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in folder.iterdir()}


class TestSyncCspApp(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.ac_root = Path(self._tmp.name)
        self.installed = self.ac_root / "apps" / "lua" / "SetupWhisperer"

    def tearDown(self):
        self._tmp.cleanup()

    def test_fresh_install_copies_the_bundle(self):
        sync_csp_app(self.ac_root)
        self.assertEqual(_tree(self.installed), _tree(BUNDLED_APP))

    def test_outdated_and_stray_files_are_brought_back_to_the_bundle(self):
        sync_csp_app(self.ac_root)
        (self.installed / "SetupWhisperer.lua").write_text("-- an older version", encoding="utf-8")
        (self.installed / "retired.lua").write_text("-- no longer shipped", encoding="utf-8")
        (self.installed / "retired_dir").mkdir()

        sync_csp_app(self.ac_root)

        self.assertEqual(_tree(self.installed), _tree(BUNDLED_APP))

    def test_up_to_date_install_is_not_rewritten(self):
        sync_csp_app(self.ac_root)
        with patch.object(Path, "write_bytes") as write_bytes:
            sync_csp_app(self.ac_root)
        write_bytes.assert_not_called()


class TestInstallCspApp(unittest.TestCase):
    def test_no_steam_copy_of_ac_installs_nothing(self):
        with patch("game_monitor.connectors.assetto_corsa.csp_app_installer.find_steam_app", return_value=None), \
             patch("game_monitor.connectors.assetto_corsa.csp_app_installer.sync_csp_app") as sync:
            install_csp_app()
        sync.assert_not_called()

    def test_installs_into_the_steam_copy_of_ac(self):
        ac_root = Path("D:/SteamLibrary/steamapps/common/assettocorsa")
        with patch("game_monitor.connectors.assetto_corsa.csp_app_installer.find_steam_app",
                   return_value=ac_root) as find, \
             patch("game_monitor.connectors.assetto_corsa.csp_app_installer.sync_csp_app") as sync:
            install_csp_app()
        find.assert_called_once_with("assettocorsa")
        sync.assert_called_once_with(ac_root)


if __name__ == "__main__":
    unittest.main()
