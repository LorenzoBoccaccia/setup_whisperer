# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

import os
import threading
import time
import numpy as np
import pygame
import queue
import hashlib
import wave
import tempfile
import sys
import logging
import re
from dataclasses import dataclass
from linnet_tts import Model
from utils.constants import DEFAULT_VOICE_KEY

LINNET_SAMPLE_RATE = 24000
LINNET_THREADS = 2
LINNET_SEED = 0
# 80 ms of audio per step, so 48 s: well past the longest briefing.
LINNET_MAX_STEPS = 600


def _init_mixer(sample_rate: int) -> None:
    # allowedchanges=0 makes SDL convert to whatever the device runs at, instead
    # of handing back a mixer at the device's own rate.
    pygame.mixer.init(frequency=sample_rate, channels=2, allowedchanges=0)


_init_mixer(LINNET_SAMPLE_RATE)
logger = logging.getLogger(__name__)

# Playback channel that VoicePlayerThread uses; speaker_busy()/interrupt() must
# query and stop the same channel to observe/interrupt what the thread plays.
VOICE_CHANNEL = 1

def resource_path(relative_path):
    base_path = getattr(sys, '_MEIPASS', os.path.abspath("."))
    return os.path.join(base_path, relative_path)

@dataclass(frozen=True)
class _LinnetFiles:
    """The files one voice needs; the weights and tokenizer are shared by every voice."""
    weights: str
    tokenizer: str
    voice: str

    @classmethod
    def for_voice(cls, voice_key: str) -> "_LinnetFiles":
        root = resource_path('linnet')
        return cls(
            weights=os.path.join(root, 'linnet-en-35m.fp16.safetensors'),
            tokenizer=os.path.join(root, 'tokenizer.model'),
            voice=os.path.join(root, 'voices', f'{voice_key}.npy'),
        )

    def missing(self) -> list[str]:
        return [path for path in (self.weights, self.tokenizer, self.voice) if not os.path.isfile(path)]


# Initialisms that are read letter by letter. Any other all-caps word is shouting.
_PRESERVED_ACRONYMS = frozenset({
    "ABS", "AC", "ACC", "AMG", "BMW", "DRS", "ECU", "ERS", "GT", "KPH", "LMH", "LMP", "LMU",
    "MGU", "MPH", "RPM", "TC",
})
_WORD = re.compile(r"\b[^\W\d_]{2,}\b")
_LAP_TIME = re.compile(r"(?<![\d:.])(\d+):(\d{2})\.(\d{1,3})\b")


def _lowercase_if_shouted(match: re.Match) -> str:
    word = match.group(0)
    return word.lower() if word.isupper() and word not in _PRESERVED_ACRONYMS else word


def _spoken_lap_time(match: re.Match) -> str:
    minutes, seconds, fraction = match.groups()
    if seconds == "00":
        spoken_seconds = "zero zero"
    elif seconds.startswith("0"):
        spoken_seconds = f"oh {seconds[1]}"
    else:
        spoken_seconds = seconds
    return f"{int(minutes)} {spoken_seconds} point {' '.join(fraction)}"


def prepare_text_for_linnet(text: str) -> str:
    """Rewrite what Linnet's own text normalizer, which runs after this, does not cover.

    The model drops all-caps words and then fails to stop, and the normalizer
    leaves the dot of ``1:23.323`` unspoken. Every other number is left to the
    normalizer.
    """
    return _LAP_TIME.sub(_spoken_lap_time, _WORD.sub(_lowercase_if_shouted, text))


class _Audio:
    """Minimal audio container matching the interface the playback pipeline
    expects (float samples in [-1, 1] plus a sample rate)."""
    __slots__ = ("samples", "sample_rate")

    def __init__(self, samples, sample_rate):
        self.samples = samples
        self.sample_rate = sample_rate


class _LinnetVoiceTTS:
    """One Linnet voice on a loaded model."""

    def __init__(self, model: Model, voice_path: str):
        self._model = model
        self._voice = model.load_voice(voice_path)

    def generate(self, text: str) -> _Audio:
        # A session left at its default thread count would put the model back on automatic threads.
        session = self._model.session(
            self._voice, seed=LINNET_SEED, max_frames=LINNET_MAX_STEPS, threads=LINNET_THREADS)
        chunks = list(session.prime(prepare_text_for_linnet(text)))
        if session.frames >= LINNET_MAX_STEPS:
            raise RuntimeError(f"Linnet reached its limit of {LINNET_MAX_STEPS} steps before finishing {text!r}")
        if not chunks:
            raise RuntimeError(f"Linnet produced no audio for {text!r}")
        return _Audio(np.concatenate(chunks), self._model.sample_rate)


def _stereo_pcm(samples: np.ndarray) -> bytes:
    """Interleaved int16 stereo. Vocoder peaks can pass full scale and would wrap around if not clipped."""
    mono = np.int16(np.clip(samples, -1.0, 1.0) * 32767)
    return np.column_stack((mono, mono)).tobytes()


def _read_stereo_wav(path: str) -> tuple[bytes, int]:
    with wave.open(path, 'rb') as wf:
        return wf.readframes(wf.getnframes()), wf.getframerate()


def _write_stereo_wav(path: str, pcm: bytes, sample_rate: int) -> None:
    with wave.open(path, 'wb') as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)  # int16
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)


def _make_sound(pcm: bytes, sample_rate: int) -> pygame.mixer.Sound:
    """A playable sound, once the mixer runs at its rate: another pygame user may have initialised it first."""
    mixer = pygame.mixer.get_init()
    if mixer is None or (mixer[0], mixer[2]) != (sample_rate, 2):
        logger.warning(f"Reinitializing mixer from {mixer} to {sample_rate}Hz stereo")
        pygame.mixer.quit()
        _init_mixer(sample_rate)
    return pygame.mixer.Sound(buffer=pcm)


message_queue = queue.Queue()

PRIORITY_ALERT = 0
PRIORITY_INFO = 1
PRIORITY_CHANGE_LANGUAGE = -1
PRIORITY_PRECACHE = 99

class Message:
    # PRIORITY_CHANGE_LANGUAGE messages carry the voice key in `text`; all other priorities use `text` as the spoken string.
    def __init__(self, text: str, priority:int, cacheable:bool, repeat:bool = True ):
        self.text = text
        self.priority = priority
        self.cacheable = cacheable
        self.repeat = repeat
         

class VoicePlayerThread(threading.Thread):
    """Loads voice models and speaks; VoiceManager alone decides which voice to use."""

    def __init__(self):
        super().__init__()
        self.current_message = None
        self.tts = None
        self.current_voice_key = None
        self._model = None

    def run(self):
        logger.info("VoicePlayerThread: Started")
        while True:
            message = message_queue.get()
            terminate = self._handle_message(message)
            # One task_done() per get() keeps queue.join() able to complete.
            message_queue.task_done()
            if terminate:
                return

    def _handle_message(self, message) -> bool:
        """Dispatch a single dequeued message; return True if the thread should stop."""
        if message == "terminate":
            logger.info("VoicePlayerThread: Terminate signal received, exiting...")
            try:
                pygame.mixer.quit()
            except Exception as e:
                logger.error(f"VoicePlayerThread: Error quitting mixer: {e}")
            logger.info("VoicePlayerThread: Terminated")
            return True

        # Handle language change message before checking current_playing for audio messages
        if isinstance(message, Message) and message.priority == PRIORITY_CHANGE_LANGUAGE:
            requested_voice_key = message.text
            if requested_voice_key != self.current_voice_key:
                logger.info(f"Received request to change voice to: {requested_voice_key}")
                if not self.load_voice(requested_voice_key):
                    logger.error(f"Failed to switch voice to {requested_voice_key}. Keeping previous voice.")
            else:
                logger.info(f"Voice {requested_voice_key} is already loaded.")
            return False

        if not isinstance(message, Message):
            logger.warning(f"Received non-Message object in queue: {message}. Skipping.")
            return False

        current_playing = self._get_playing()

        if message.priority == PRIORITY_ALERT:
            if not current_playing:
                self._generate(message)
                return False
            if current_playing and current_playing.priority == PRIORITY_ALERT:
                return False
            if current_playing and current_playing.priority == PRIORITY_INFO:
                self._interrupt()
                if current_playing.repeat:
                    message_queue.put(current_playing)
                self._generate(message)
                return False

        if message.priority == PRIORITY_INFO:
            if current_playing:
                pygame.time.wait(250)
                message_queue.put(message)
            else:
                self._generate(message)

        return False

    def _interrupt(self):
        interrupt()
        
    def _get_playing(self):
        if pygame.mixer.get_init() is None:
            logger.warning("_get_playing called but mixer is not initialized.")
            return None

        # Channel allocation can fail if mixer is busy quitting/initializing
        channel = pygame.mixer.Channel(VOICE_CHANNEL)
        if channel and channel.get_busy():
            return self.current_message
        else:
            return None
    
    def _text_to_wav(self, text: str, cacheable: bool = False) -> pygame.mixer.Sound:
        """The whole utterance as one sound, kept as a WAV in the OS temporary directory when cacheable."""
        cache_dir = os.path.join(tempfile.gettempdir(), "race_engineer_voice_cache")
        cache_key = hashlib.md5(f"{self.current_voice_key}-{text}".encode()).hexdigest()
        cache_filepath = os.path.join(cache_dir, f"{cache_key}.wav")

        if cacheable and os.path.exists(cache_filepath):
            return _make_sound(*_read_stereo_wav(cache_filepath))

        logger.info(f"Generating audio for: {text}")
        audio = self.tts.generate(text)
        pcm = _stereo_pcm(audio.samples)
        if cacheable:
            logger.info(f"Saving to cache: {cache_filepath}")
            os.makedirs(cache_dir, exist_ok=True)
            _write_stereo_wav(cache_filepath, pcm, audio.sample_rate)
        return _make_sound(pcm, audio.sample_rate)

    def load_voice(self, voice_key: str) -> bool:
        """Makes voice_key the speaking voice; returns False, keeping the current one, if files are missing.

        The model is loaded once and shared: a later switch only loads the voice's own small file.
        """
        files = _LinnetFiles.for_voice(voice_key)
        missing = files.missing()
        if missing:
            logger.error(f"Missing Linnet files for {voice_key}: {', '.join(missing)}")
            return False

        if self._model is None:
            logger.info(f"Loading TTS model from {files.weights}...")
            self._model = Model(files.weights, files.tokenizer)
            self._model.set_threads(LINNET_THREADS)

        self.tts = _LinnetVoiceTTS(self._model, files.voice)
        self.current_voice_key = voice_key
        logger.info(f"TTS voice '{voice_key}' loaded successfully.")
        self._clear_audio_cache()
        return True

    def _clear_audio_cache(self):
        cache_dir = os.path.join(tempfile.gettempdir(), "race_engineer_voice_cache")
        if os.path.isdir(cache_dir):
            logger.info(f"Clearing audio cache directory: {cache_dir}")
            try:
                for filename in os.listdir(cache_dir):
                    file_path = os.path.join(cache_dir, filename)
                    try:
                        if os.path.isfile(file_path) or os.path.islink(file_path):
                            os.unlink(file_path)
                    except Exception as e:
                        logger.error(f'Failed to delete {file_path}. Reason: {e}')
            except Exception as e:
                logger.error(f"Error listing cache directory {cache_dir} for clearing: {e}")

    def _generate(self, m):
        if not self.tts:
            # VoiceModuleClient.start() refuses to run without a voice, and
            # VoiceManager loads one before any coach can speak.
            raise RuntimeError(
                f"No TTS model loaded; the coaching call {m.text!r} would be lost."
            )

        start_time = time.time()
        sound = self._text_to_wav(m.text, cacheable=m.cacheable)
        self.current_message = m
        logger.info(f"PLAY (load/gen: {time.time() - start_time:.2f}s): {m.text}")
        # Looked up after the sound exists: making it may have restarted the mixer.
        pygame.mixer.Channel(VOICE_CHANNEL).play(sound)


def speaker_busy():
   channel = pygame.mixer.Channel(VOICE_CHANNEL)
   return channel.get_busy()

def interrupt():
   channel = pygame.mixer.Channel(VOICE_CHANNEL)
   channel.stop()

def alert(text, cacheable=False):
    
    message_queue.put(Message(text, PRIORITY_ALERT,cacheable))
    

def precache(text):
    message_queue.put(Message(text, PRIORITY_PRECACHE,True)
                      )
def speak(text, cacheable=False, repeat=True):
    
    message_queue.put(Message(text, PRIORITY_INFO, cacheable, repeat))

def terminate():
    message_queue.put("terminate")

# English-only: both are Linnet's built-in synthetic voices (Apache-2.0).
VOICE_MAP = {
    "linnet-en-m1": {"speaker_name": "Linnet M1", "language": "en_US"},
    "linnet-en-f1": {"speaker_name": "Linnet F1", "language": "en_US"},
}

def get_available_voices() -> dict:
    """Returns only the VOICE_MAP entries whose model files are present on disk."""
    available_voices_map = {}
    logger.info("Checking for available voices...")
    for voice_key, voice_details in VOICE_MAP.items():
        missing = _LinnetFiles.for_voice(voice_key).missing()
        if missing:
            logger.info(f"Voice '{voice_key}' check failed, missing: {', '.join(missing)}")
        else:
            logger.info(f"Voice '{voice_key}' validated.")
            available_voices_map[voice_key] = voice_details

    logger.info(f"Available voices map: {available_voices_map}")
    return available_voices_map

def change_voice(voice_key: str):
    available_map = get_available_voices()
    if voice_key not in available_map:
        logger.error(f"Requested voice '{voice_key}' is not available or invalid. Available keys: {list(available_map.keys())}")
        return

    logger.info(f"Requesting voice change to: {voice_key}")
    message_queue.put(Message(
        text=voice_key,
        priority=PRIORITY_CHANGE_LANGUAGE,
        cacheable=False,
        repeat=False
    ))

voice_player_thread = VoicePlayerThread()


if __name__ == "__main__":
    voice_player_thread.load_voice(DEFAULT_VOICE_KEY)
    voice_player_thread.start()

    speak("  minimum speed 115 k.p.h.", cacheable=True)
    speak("  minimum speed 150 k.p.h.", cacheable=True)
    speak("  later by 10 meters", cacheable=True)

    print("Waiting for initial messages...")
    time.sleep(5)

    available_voices_data = get_available_voices()
    print("\nAvailable Voices Map:")
    for key, details in available_voices_data.items():
        print(f"  - Key: {key}, Speaker: {details['speaker_name']}, Language: {details['language']}")

    print("\nAttempting to change voice to Linnet F1...")
    change_voice('linnet-en-f1')
    time.sleep(3)
    print("Speaking with Linnet F1 (if loaded)...")
    speak("Testing the F1 voice.", cacheable=False)
    time.sleep(5)

    print("\nAttempting to change to a non-existent voice...")
    change_voice('non-existent-voice')
    time.sleep(2)

    print("\nAttempting to change back to the default voice...")
    change_voice(DEFAULT_VOICE_KEY)
    time.sleep(3)
    print("Speaking with the default voice (if loaded)...")
    speak("Returning to the original voice.", cacheable=False)
    time.sleep(5)

    print("\nTerminating...")
    terminate()
    voice_player_thread.join()
    print("Voice thread finished.")
