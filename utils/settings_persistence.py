# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Settings persistence for user preferences and configuration."""

from typing import Optional


class SettingsPersistence:

    CONTROL_KEY_SETTING = "control_key"

    def __init__(self, db_manager):
        if db_manager is None:
            raise ValueError("db_manager is required")
        self._db_manager = db_manager

    def load_control_key(self) -> Optional[int]:
        raw_value = self._db_manager.load_setting(self.CONTROL_KEY_SETTING)
        if raw_value is None:
            return None
        return int(raw_value)
