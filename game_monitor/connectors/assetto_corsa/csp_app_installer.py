# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Keeps Setup Whisperer's CSP app (csp_app/SetupWhisperer) installed in AC's apps/lua, matching the bundle file for file."""

import logging
import shutil
from pathlib import Path

from utils.steam_library import find_steam_app

from .ac_connector import AssettoCorsa

logger = logging.getLogger(__name__)

BUNDLED_APP = Path(__file__).with_name("csp_app") / "SetupWhisperer"


def install_csp_app() -> None:
    """Install or update the app in the Steam copy of AC, when there is one."""
    ac_root = find_steam_app(AssettoCorsa.STEAM_INSTALL_DIR)
    if ac_root is None:
        logger.info("CSP app: Assetto Corsa not found in any Steam library; nothing to install")
        return
    sync_csp_app(ac_root)


def sync_csp_app(ac_root: Path) -> None:
    installed = ac_root / "apps" / "lua" / BUNDLED_APP.name
    installed.mkdir(parents=True, exist_ok=True)
    bundled = {file.name: file.read_bytes() for file in BUNDLED_APP.iterdir()}

    changed = [name for name, content in bundled.items() if _write_if_different(installed / name, content)]
    for stray in installed.iterdir():
        if stray.name in bundled:
            continue
        if stray.is_dir():
            shutil.rmtree(stray)
        else:
            stray.unlink()
        changed.append(stray.name)

    if changed:
        logger.info("CSP app: updated %s at %s", sorted(changed), installed)
    else:
        logger.info("CSP app: up to date at %s", installed)
    if not (ac_root / "extension").is_dir():
        logger.warning(
            "CSP app: Custom Shaders Patch is not installed in %s, so the app cannot "
            "run and AC laps will record no track wetness",
            ac_root,
        )


def _write_if_different(path: Path, content: bytes) -> bool:
    if path.is_file() and path.read_bytes() == content:
        return False
    path.write_bytes(content)
    return True
