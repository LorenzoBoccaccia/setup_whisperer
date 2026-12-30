# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Support mode management for switching between learning modes."""

import logging

from models.session import SessionType
from typing import Optional

logger = logging.getLogger(__name__)


class SupportModeManager:
    """Support mode state (Learning, Hotlap, Race) with automatic detection and manual switching."""

    LEARNING_MODE = 0
    HOTLAP_MODE = 1
    RACE_MODE = 2

    _SUPPORT_MODES = [LEARNING_MODE, HOTLAP_MODE, RACE_MODE]
    _MODE_NAMES = {0: "Learning", 1: "Hotlap", 2: "Race"}

    # A lap this fraction or more slower than the reference drops back to learning mode.
    HOTLAP_PACE_GAP_FRACTION = 0.05

    def __init__(self, voice_client=None):
        self._voice = voice_client
        self._current_mode = self.LEARNING_MODE
        self._mode_set_by_player = False
        logger.info(f"SMM - Init: Initial support mode set to {self._current_mode} (Learning), Automation Enabled.")

    @property
    def is_mode_set_by_player(self) -> bool:
        return self._mode_set_by_player

    def set_mode(self, mode: int, announce: bool = False) -> None:
        """Set the support mode; raises ValueError for an unknown mode, optionally announces it."""
        if mode not in self._SUPPORT_MODES:
            raise ValueError(f"Invalid support mode: {mode}")

        if mode != self._current_mode:
            self._current_mode = mode
            mode_name = self._MODE_NAMES.get(self._current_mode, "Unknown")
            logger.info(f"SMM - Support mode set to: {self._current_mode} ({mode_name})")

            if announce and self._voice:
                self._voice.alert(f"Switched to {mode_name} mode.")

    def switch_mode(self) -> None:
        """Switch to the next mode (Learning -> Hotlap -> Race) and disable automatic switching."""
        self._mode_set_by_player = True
        logger.info("SMM - Player manually switched support mode. Automation disabled.")

        current_index = self._SUPPORT_MODES.index(self._current_mode)
        next_index = (current_index + 1) % len(self._SUPPORT_MODES)
        next_mode = self._SUPPORT_MODES[next_index]

        self.set_mode(next_mode, announce=True)

    def maybe_auto_set_mode(
        self,
        session_type: SessionType,
        last_lap_session_best_time: Optional[float],
        ref_lap_session_best_time: Optional[float],
    ) -> None:
        """Set the mode from session type and lap times unless the player chose it manually."""
        if self._mode_set_by_player:
            return

        if session_type is SessionType.RACE:
            self.set_mode(self.RACE_MODE)
        else:
            if (
                last_lap_session_best_time is not None
                and ref_lap_session_best_time is not None
                and ref_lap_session_best_time > 0
            ):
                time_diff_percent = (
                    last_lap_session_best_time - ref_lap_session_best_time
                ) / ref_lap_session_best_time
                if time_diff_percent >= self.HOTLAP_PACE_GAP_FRACTION:
                    self.set_mode(self.LEARNING_MODE)
                else:
                    self.set_mode(self.HOTLAP_MODE)
            else:
                self.set_mode(self.LEARNING_MODE)
