"""Chatterbox Multilingual v3 (Resemble AI): 23 languages, cloning the emotion's
reference clip, with `exaggeration` (by intensity) and `cfg_weight` as
Chatterbox has them. Backend: mlx-audio.

Japanese kanji are read by pykakasi, which guesses. mlx-audio only logs a
warning when it is missing and then speaks the raw text, so this refuses
instead. Give a line whose reading matters its `spoken` text in kana."""
from importlib.util import find_spec

from ..errors import AudioError
from . import _mlx
from .base import CHATTERBOX_LANGUAGES, RenderJob, emotion_spec, exaggeration
from .models import PINS


class Engine:
    name = "chatterbox_multilingual"

    def __init__(self, pin=PINS["chatterbox_multilingual"]):
        self.pin = pin

    def render(self, job: RenderJob):
        if job.language not in CHATTERBOX_LANGUAGES:
            raise AudioError(f"{self.name}: can't speak '{job.language}' (only {', '.join(sorted(CHATTERBOX_LANGUAGES))})")
        if job.reference_clip is None:
            raise AudioError(f"{self.name}: '{job.text[:40]}' needs a reference clip")
        if job.language == "ja" and find_spec("pykakasi") is None:
            raise AudioError(f"{self.name}: Japanese needs pykakasi, from the tts extra")
        params = _mlx.params(job)
        model = _mlx.load(self.pin)
        _mlx.seed(job.seed)
        results = model.generate(
            text=job.text,
            audio_prompt=str(job.reference_clip),
            audio_prompt_sr=model.sample_rate,
            exaggeration=exaggeration(job.emotion, job.intensity),
            cfg_weight=params.get("cfg_weight", emotion_spec(job.emotion).cfg_weight),
            temperature=params.get("temperature", 0.8),
            lang_code=job.language,
            verbose=False,
        )
        return _mlx.gather(results, f"{self.name}: '{job.text[:40]}'")

    def fingerprint(self) -> dict:
        return _mlx.fingerprint(self.name, self.pin)
