# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""A Steam game is found in whichever library holds it."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from utils.steam_library import find_steam_app, steam_libraries

TARGET_STEAM_ROOT = "utils.steam_library.steam_root"


class TestSteamLibrary(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        base = Path(self._tmp.name)
        self.root = base / "Steam"
        self.second_library = base / "SteamLibrary"
        (self.root / "steamapps").mkdir(parents=True)
        (self.second_library / "steamapps" / "common" / "assettocorsa").mkdir(parents=True)
        escaped = lambda path: str(path).replace("\\", "\\\\")
        (self.root / "steamapps" / "libraryfolders.vdf").write_text(
            '"libraryfolders"\n{\n'
            f'\t"0"\n\t{{\n\t\t"path"\t\t"{escaped(self.root)}"\n\t}}\n'
            f'\t"1"\n\t{{\n\t\t"path"\t\t"{escaped(self.second_library)}"\n\t}}\n'
            "}\n",
            encoding="utf-8",
        )

    def tearDown(self):
        self._tmp.cleanup()

    def test_every_listed_library_is_read(self):
        self.assertEqual(steam_libraries(self.root), [self.root, self.second_library])

    def test_game_found_in_a_secondary_library(self):
        with patch(TARGET_STEAM_ROOT, return_value=self.root):
            self.assertEqual(
                find_steam_app("assettocorsa"),
                self.second_library / "steamapps" / "common" / "assettocorsa",
            )

    def test_game_in_no_library_is_not_found(self):
        with patch(TARGET_STEAM_ROOT, return_value=self.root):
            self.assertIsNone(find_steam_app("assettocorsa_competizione"))

    def test_no_steam_finds_nothing(self):
        with patch(TARGET_STEAM_ROOT, return_value=None):
            self.assertIsNone(find_steam_app("assettocorsa"))


if __name__ == "__main__":
    unittest.main()
