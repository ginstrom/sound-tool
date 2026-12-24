"""Qwen3-TTS 1.7B Base: clones the emotion's reference clip, given what the clip
says. It takes no instruction, so emotion comes from the clip and the words.
Backend: mlx-audio."""
from ..errors import AudioError
from . import _mlx
from .base import RenderJob, qwen_language
from .models import PINS


class Engine:
    name = "qwen3_clone"

    def __init__(self, pin=PINS["qwen3_clone"]):
        self.pin = pin

    def render(self, job: RenderJob):
        language = qwen_language(self.name, job.language)
        if job.reference_clip is None or not job.reference_text:
            raise AudioError(f"{self.name}: '{job.text[:40]}' needs a reference clip and what it says")
        params = _mlx.params(job)
        model = _mlx.load(self.pin)
        _mlx.seed(job.seed)
        results = model.generate(
            text=job.text,
            ref_audio=str(job.reference_clip),
            ref_text=job.reference_text,
            lang_code=language,
            verbose=False,
            **({"temperature": params["temperature"]} if "temperature" in params else {}),
        )
        return _mlx.gather(results, f"{self.name}: '{job.text[:40]}'")

    def fingerprint(self) -> dict:
        return _mlx.fingerprint(self.name, self.pin)
