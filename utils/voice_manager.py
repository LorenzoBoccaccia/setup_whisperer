# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Voice management wrapper for handling TTS voice state and operations."""

import logging
from typing import Dict, Optional

from voice.voice_client import VoiceClient
from utils.constants import DEFAULT_VOICE_KEY

logger = logging.getLogger(__name__)

LAST_VOICE_KEY_SETTING = "last_voice_key"


def choose_voice_key(db_manager, available_voices: Dict[str, Dict]) -> Optional[str]:
    """The voice to speak with: the last one chosen while it is still installed, else the default, else any."""
    stored_voice_key = db_manager.load_setting(LAST_VOICE_KEY_SETTING)
    if stored_voice_key and stored_voice_key in available_voices:
        logger.info(f"VM - Loaded last used voice key from DB: {stored_voice_key}")
        return stored_voice_key

    if stored_voice_key:
        logger.warning(
            f"VM - Loaded voice key '{stored_voice_key}' from DB is no longer available. Falling back."
        )
    else:
        logger.info("VM - No 'last_voice_key' found in DB settings. Falling back.")

    if DEFAULT_VOICE_KEY in available_voices:
        voice_key = DEFAULT_VOICE_KEY
    elif available_voices:
        voice_key = next(iter(available_voices))
    else:
        voice_key = None
        logger.error("VM - No voices available at all!")
    logger.info(f"VM - Using default/fallback voice key: {voice_key}")
    return voice_key


class VoiceManager:
    """
    Manages voice state including voice key selection and persistence of
    voice preferences.
    """

    def __init__(self, voice_client: VoiceClient, db_manager):
        if voice_client is None:
            raise ValueError("voice_client is required")
        if db_manager is None:
            raise ValueError("db_manager is required")

        self._voice = voice_client
        self._db_manager = db_manager
        self._available_voices = self._voice.get_available_voices()
        self._current_voice_key: Optional[str] = None

        self._initialize_voice_state()

    @property
    def available_voices(self) -> Dict[str, Dict]:
        return self._available_voices

    @property
    def current_voice_key(self) -> Optional[str]:
        return self._current_voice_key

    def _initialize_voice_state(self) -> None:
        self._current_voice_key = choose_voice_key(self._db_manager, self._available_voices)

        if self._current_voice_key:
            logger.info(f"VM - Instructing voice thread to load initial model: {self._current_voice_key}")
            self._voice.change_voice(self._current_voice_key)

    def set_voice(self, voice_key: str, announce: bool = False) -> None:
        logger.info(f"VM - set_voice called with key: {voice_key}, announce: {announce}")

        if voice_key not in self._available_voices:
            logger.error(
                f"VM - Requested voice key '{voice_key}' not found in available voices: {list(self._available_voices.keys())}"
            )
            return

        if voice_key == self._current_voice_key and not announce:
            logger.info(f"VM - Voice '{voice_key}' is already active, skipping change.")
            return

        self._voice.change_voice(voice_key)
        self._current_voice_key = voice_key
        logger.info(f"VM - Changed voice key to {self._current_voice_key}")

        if announce:
            speaker_name = self._available_voices.get(voice_key, {}).get("speaker_name", "Unknown")
            self._voice.speak(f"Hello, {speaker_name} here.", cacheable=False, repeat=False)
            logger.info(f"VM - Announced voice change to {speaker_name}")

        self._db_manager.save_setting(LAST_VOICE_KEY_SETTING, self._current_voice_key)
        logger.info(f"VM - Saved current voice key '{self._current_voice_key}' to DB settings.")

    def speak(self, text: str, **kwargs) -> None:
        self._voice.speak(text, **kwargs)

    def alert(self, text: str, **kwargs) -> None:
        self._voice.alert(text, **kwargs)

    def shutdown(self) -> None:
        self._voice.shutdown()
