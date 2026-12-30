# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Locating games installed through Steam, in whichever library holds them."""

import re
import winreg
from pathlib import Path
from typing import Optional

_LIBRARY_PATH = re.compile(r'"path"\s+"([^"]+)"')


def steam_root() -> Optional[Path]:
    """Steam's own folder, from the key its installer writes; None without Steam."""
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam") as key:
            return Path(winreg.QueryValueEx(key, "SteamPath")[0])
    except FileNotFoundError:
        return None


def find_steam_app(install_dir: str) -> Optional[Path]:
    """The folder a Steam game is installed in, or None when no library has it."""
    root = steam_root()
    if root is None:
        return None
    for library in steam_libraries(root):
        candidate = library / "steamapps" / "common" / install_dir
        if candidate.is_dir():
            return candidate
    return None


def steam_libraries(root: Path) -> list[Path]:
    """Every Steam library; libraryfolders.vdf lists them all, Steam's own folder included."""
    folders = root / "steamapps" / "libraryfolders.vdf"
    if not folders.is_file():
        return [root]
    text = folders.read_text(encoding="utf-8")
    return [Path(path.replace("\\\\", "\\")) for path in _LIBRARY_PATH.findall(text)]
