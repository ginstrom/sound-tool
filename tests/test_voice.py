"""The clip chain, and the fake engines the voice tests share: no weights, no network."""

import numpy as np
import pytest

from sound_tool import loudness
from sound_tool.config import load_config
from sound_tool.errors import AudioError
from sound_tool.voice import postprocess

ENGINE_SR = 24000


def babble(seed: int, text: str, sr: int = ENGINE_SR, level: float = 0.3, noisy: bool = False) -> np.ndarray:
    """Speech-like sound: voiced syllables with silence around them, its length
    by the text's, deterministic by seed and text. `noisy` makes it peaky
    (noise bursts), so that post-processing has to limit it."""
    rng = np.random.default_rng([seed, len(text)])
    syllables = max(3, len(text) // 4)
    syllable = int(0.12 * sr)
    envelope = np.concatenate([np.hanning(syllable) * rng.uniform(0.5, 1.0) for _ in range(syllables)])
    tone = np.sin(2 * np.pi * rng.uniform(110, 220) * np.arange(len(envelope)) / sr)
    speech = level * envelope * tone
    if noisy:
        speech = speech + level * envelope * rng.standard_normal(len(envelope))
    pad = np.zeros(int(0.5 * sr))
    return np.concatenate([pad, speech, pad]).astype(np.float32)


class FakeEngine:
    def __init__(self, name):
        self.name = name
        self.jobs = []

    def render(self, job):
        self.jobs.append(job)
        return babble(job.seed, job.text), ENGINE_SR

    def fingerprint(self):
        return {"engine": self.name}


class FakeDesign(FakeEngine):
    def __init__(self):
        super().__init__("qwen3_design")
        self.designs = []
        self.languages = []

    def design(self, description, text, instruction, seed, language="en"):
        self.designs.append((description, text, instruction, seed))
        self.languages.append(language)
        return babble(seed + 17 * len(instruction or ""), text), ENGINE_SR


class FakeEncoder:
    """Embeds a clip by the order it is asked: each call's vector comes from
    `vectors` in turn, else a fixed one."""

    def __init__(self, vectors=None):
        self.vectors = list(vectors or [])

    def embed(self, pcm, sr):
        return np.array(self.vectors.pop(0) if self.vectors else [1.0, 0.0])


def fake_engines():
    return {
        "chatterbox": FakeEngine("chatterbox"),
        "chatterbox_turbo": FakeEngine("chatterbox_turbo"),
        "qwen3_custom": FakeEngine("qwen3_custom"),
        "qwen3_design": FakeDesign(),
    }


# Post-processing -----------------------------------------------------------------


def test_postprocess_meets_the_voice_targets(project):
    config = load_config(project)
    x = postprocess(babble(3, "A fairly long line of speech to measure.", noisy=True), ENGINE_SR, config)
    settings = config.voice
    assert loudness.integrated(x, config.sample_rate) == pytest.approx(settings["target_lufs_i"], abs=1.0)
    assert loudness.true_peak_db(x) <= settings["peak_dbtp"] + 1e-6


def test_postprocess_trims_silence_keeping_the_margins(project):
    config = load_config(project)
    raw = babble(4, "Trim me.")
    x = postprocess(raw, ENGINE_SR, config)
    sr = config.sample_rate
    # 0.5 s of silence each side becomes ~120 ms before and ~250 ms after.
    expected = (len(raw) - ENGINE_SR) / ENGINE_SR + 0.12 + 0.25
    assert len(x) / sr == pytest.approx(expected, abs=0.03)


def test_postprocess_refuses_silence(project):
    config = load_config(project)
    with pytest.raises(AudioError, match="silent"):
        postprocess(np.zeros(ENGINE_SR, dtype=np.float32), ENGINE_SR, config, what="line 1")
