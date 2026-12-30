# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import logging
from typing import Protocol


class VoiceClient(Protocol):
    def start(self, voice_key: str | None) -> None:
        pass

    def shutdown(self) -> None:
        pass

    def speak(self, text: str, cacheable: bool = False, repeat: bool = True) -> None:
        pass

    def alert(self, text: str, cacheable: bool = False) -> None:
        pass

    def precache(self, text: str) -> None:
        pass

    def interrupt(self) -> None:
        pass

    def change_voice(self, voice_key: str) -> None:
        pass

    def get_available_voices(self) -> dict[str, dict]:
        pass


class VoiceModuleClient:
    def __init__(self) -> None:
        from voice.voice import voice_player_thread

        self._thread = voice_player_thread

    def start(self, voice_key: str | None) -> None:
        """Bring the voice subsystem up speaking with voice_key, refusing to run without a model.

        The model loads on the caller's thread before the voice thread starts, so
        a load failure stops startup here and the first call never waits for it.
        """
        from voice.voice import VOICE_MAP, get_available_voices

        if not get_available_voices():
            raise RuntimeError(
                "No TTS voice models found. Every coaching call would be "
                "silently dropped. Expected linnet/linnet-en-35m.fp16.safetensors, "
                "linnet/tokenizer.model and linnet/voices/<voice-key>.npy, for one of: "
                f"{', '.join(sorted(VOICE_MAP))}."
            )
        if not self._thread.load_voice(voice_key):
            raise RuntimeError(f"TTS voice '{voice_key}' failed to load; the error above says why.")
        self._thread.start()

    def shutdown(self) -> None:
        from voice.voice import terminate

        terminate()
        self._thread.join(timeout=3)
        if self._thread.is_alive():
            logging.getLogger(__name__).warning("Voice thread did not terminate within timeout")

    def speak(self, text: str, cacheable: bool = False, repeat: bool = True) -> None:
        from voice.voice import speak

        speak(text, cacheable=cacheable, repeat=repeat)

    def alert(self, text: str, cacheable: bool = False) -> None:
        from voice.voice import alert

        alert(text, cacheable=cacheable)

    def precache(self, text: str) -> None:
        from voice.voice import precache

        precache(text)

    def interrupt(self) -> None:
        from voice.voice import interrupt

        interrupt()

    def change_voice(self, voice_key: str) -> None:
        from voice.voice import change_voice

        change_voice(voice_key)

    def get_available_voices(self) -> dict[str, dict]:
        from voice.voice import get_available_voices

        return get_available_voices()


class PrintVoiceClient:
    def start(self, voice_key: str | None) -> None:
        return

    def shutdown(self) -> None:
        return

    def speak(self, text: str, cacheable: bool = False, repeat: bool = True) -> None:
        print(f"VOICE speak cacheable={cacheable} repeat={repeat} text={text}")

    def alert(self, text: str, cacheable: bool = False) -> None:
        print(f"VOICE alert cacheable={cacheable} text={text}")

    def precache(self, text: str) -> None:
        print(f"VOICE precache text={text}")

    def interrupt(self) -> None:
        print("VOICE interrupt")

    def change_voice(self, voice_key: str) -> None:
        print(f"VOICE change_voice key={voice_key}")

    def get_available_voices(self) -> dict[str, dict]:
        return {}
