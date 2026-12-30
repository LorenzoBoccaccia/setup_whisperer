# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

import os

import numpy as np
import pytest

os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from voice import voice  # noqa: E402  (opens the mixer on import)

SAMPLE_RATE = 24000


class FakeSession:
    def __init__(self, chunks, frames):
        self._chunks = chunks
        self.frames = frames

    def prime(self, text):
        self.primed_text = text
        return iter(self._chunks)


class FakeModel:
    """Stands in for linnet_tts.Model: records what it is asked and emits fixed audio."""

    sample_rate = SAMPLE_RATE
    loaded = []

    def __init__(self, weights, tokenizer):
        self.chunks = [np.zeros(1200, np.float32), np.full(1920, 0.5, np.float32)]
        self.frames = 2
        self.threads = None
        self.voices = []
        self.sessions = []
        FakeModel.loaded.append(self)

    def set_threads(self, threads):
        self.threads = threads

    def load_voice(self, path):
        self.voices.append(os.path.basename(path))
        return path

    def session(self, voice_latents, **options):
        session = FakeSession(self.chunks, self.frames)
        session.options = options
        self.sessions.append(session)
        return session


@pytest.fixture
def installed(tmp_path, monkeypatch):
    """A linnet/ directory with every file, a private cache directory and a fake model."""
    root = tmp_path / "app"
    (root / "linnet" / "voices").mkdir(parents=True)
    for name in ("linnet-en-35m.fp16.safetensors", "tokenizer.model", "voices/linnet-en-m1.npy", "voices/linnet-en-f1.npy"):
        (root / "linnet" / name).touch()
    temp = tmp_path / "temp"
    temp.mkdir()
    monkeypatch.setattr(voice, "resource_path", lambda relative: str(root / relative))
    monkeypatch.setattr(voice.tempfile, "gettempdir", lambda: str(temp))
    monkeypatch.setattr(FakeModel, "loaded", [])
    monkeypatch.setattr(voice, "Model", FakeModel)
    return root / "linnet"


@pytest.fixture
def player(installed):
    thread = voice.VoicePlayerThread()
    assert thread.load_voice("linnet-en-m1")
    return thread


@pytest.mark.parametrize("text, prepared", [
    (
        "LOAD 105 LITER OF FUEL AND START WITH Soft TIRES. That is 19 laps, the full race.",
        "load 105 liter of fuel and start with Soft tires. That is 19 laps, the full race.",
    ),
    ("LOAD 48 LITER OF FUEL, 2 STOPS TOTAL", "load 48 liter of fuel, 2 stops total"),
    ("NÜRBURGRING", "nürburgring"),
    ("ABS active, TC active.", "ABS active, TC active."),
    ("GT3 car approaching", "GT3 car approaching"),
    ("LMU and ACC", "LMU and ACC"),
    ("Box in two laps.", "Box in two laps."),
])
def test_shouted_words_are_lowercased_and_acronyms_kept(text, prepared):
    assert voice.prepare_text_for_linnet(text) == prepared


@pytest.mark.parametrize("text, prepared", [
    ("Last lap 1:23.323.", "Last lap 1 23 point 3 2 3."),
    ("Best lap 1:05.042", "Best lap 1 oh 5 point 0 4 2"),
    ("1:00.008", "1 zero zero point 0 0 8"),
    ("1:32.700", "1 32 point 7 0 0"),
    ("10:59.5", "10 59 point 5"),
])
def test_lap_times_are_spelled_with_a_point(text, prepared):
    assert voice.prepare_text_for_linnet(text) == prepared


@pytest.mark.parametrize("text", ["1:54", "45.678", "+0.232", "1:02:03.456", "1 28 and 4 tenths"])
def test_other_numbers_are_left_to_the_normalizer(text):
    assert voice.prepare_text_for_linnet(text) == text


def test_both_voices_are_available_once_installed(installed):
    assert list(voice.get_available_voices()) == ["linnet-en-m1", "linnet-en-f1"]


@pytest.mark.parametrize("name", ["linnet-en-35m.fp16.safetensors", "tokenizer.model"])
def test_no_voice_is_available_without_a_shared_file(installed, name):
    (installed / name).unlink()
    assert voice.get_available_voices() == {}


def test_a_voice_without_its_own_file_is_not_available(installed):
    (installed / "voices" / "linnet-en-f1.npy").unlink()
    assert list(voice.get_available_voices()) == ["linnet-en-m1"]


def test_switching_voice_reuses_the_loaded_model(player):
    assert player.load_voice("linnet-en-f1")
    (model,) = FakeModel.loaded
    assert model.voices == ["linnet-en-m1.npy", "linnet-en-f1.npy"]
    assert model.threads == voice.LINNET_THREADS
    assert player.current_voice_key == "linnet-en-f1"


def test_a_missing_voice_keeps_the_current_one(player, installed):
    (installed / "voices" / "linnet-en-f1.npy").unlink()
    current = player.tts
    assert not player.load_voice("linnet-en-f1")
    assert player.tts is current
    assert player.current_voice_key == "linnet-en-m1"


def test_an_utterance_is_synthesized_whole_and_prepared(player):
    audio = player.tts.generate("LOAD 105 LITER, last lap 1:23.323")
    (session,) = FakeModel.loaded[0].sessions
    assert session.primed_text == "load 105 liter, last lap 1 23 point 3 2 3"
    assert session.options == {
        "seed": voice.LINNET_SEED, "max_frames": voice.LINNET_MAX_STEPS, "threads": voice.LINNET_THREADS,
    }
    assert audio.sample_rate == SAMPLE_RATE
    assert len(audio.samples) == 3120


def test_reaching_the_step_limit_raises(player):
    FakeModel.loaded[0].frames = voice.LINNET_MAX_STEPS
    with pytest.raises(RuntimeError, match="limit"):
        player.tts.generate("Box box.")


def test_no_audio_raises(player):
    FakeModel.loaded[0].chunks = []
    with pytest.raises(RuntimeError, match="no audio"):
        player.tts.generate("Box box.")


def test_peaks_past_full_scale_are_clipped_not_wrapped():
    pcm = np.frombuffer(voice._stereo_pcm(np.array([1.5, -1.5, 0.0], np.float32)), np.int16)
    assert pcm.reshape(-1, 2).tolist() == [[32767, 32767], [-32767, -32767], [0, 0]]


def test_a_cacheable_utterance_is_synthesized_once(player):
    first = player._text_to_wav("Track limit", cacheable=True)
    second = player._text_to_wav("Track limit", cacheable=True)
    assert len(FakeModel.loaded[0].sessions) == 1
    assert first.get_raw() == second.get_raw()


def test_an_uncacheable_utterance_leaves_no_file(player, tmp_path):
    player._text_to_wav("Last lap 1:23.323")
    player._text_to_wav("Last lap 1:23.323")
    assert len(FakeModel.loaded[0].sessions) == 2
    assert not list((tmp_path / "temp").rglob("*.wav"))


def test_a_sound_restarts_a_mixer_running_at_another_rate(player):
    voice.pygame.mixer.quit()
    voice.pygame.mixer.init(frequency=44100, channels=1, allowedchanges=0)
    sound = player._text_to_wav("Box box.")
    assert voice.pygame.mixer.get_init() == (SAMPLE_RATE, -16, 2)
    assert sound.get_length() == pytest.approx(3120 / SAMPLE_RATE)


def test_speaking_without_a_model_raises():
    with pytest.raises(RuntimeError, match="No TTS model loaded"):
        voice.VoicePlayerThread()._generate(voice.Message("Box box.", voice.PRIORITY_INFO, False))


def test_a_message_is_played_on_the_voice_channel(player):
    message = voice.Message("Box box.", voice.PRIORITY_INFO, cacheable=False)
    player._handle_message(message)
    assert voice.speaker_busy()
    assert player.current_message is message
    voice.interrupt()
    assert not voice.speaker_busy()
