"""The adapter's pure parts: the emotion table, intensity, the Qwen3 wording,
and that the engines import without the `tts` extra."""
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from sound_tool.errors import AudioError
from sound_tool.tts import (
    _mlx, chatterbox, chatterbox_multilingual, chatterbox_turbo, qwen3_clone, qwen3_custom, qwen3_design,
)
from sound_tool.tts.base import (
    ADAPTER_VERSION,
    EMOTION_MAP,
    RenderJob,
    exaggeration,
    qwen_instruction,
)

DESIGN_TABLE = {
    "neutral": ((0.35, 0.50), 0.50, "Speak calmly and evenly, as a storyteller."),
    "warm": ((0.40, 0.60), 0.50, "Warm, gentle and reassuring."),
    "grave": ((0.40, 0.65), 0.45, "Low, solemn and slow, with gravity."),
    "tense": ((0.50, 0.80), 0.40, "Tense and urgent, hushed but quick."),
    "afraid": ((0.60, 0.90), 0.35, "Frightened, breath unsteady."),
    "angry": ((0.60, 1.00), 0.30, "Angry and forceful, clipped."),
    "sad": ((0.40, 0.70), 0.45, "Sorrowful and subdued, slow."),
    "triumphant": ((0.60, 0.90), 0.35, "Triumphant and rousing, ringing."),
    "whisper": ((0.30, 0.50), 0.50, "Whispering, breathy and close."),
}


def test_adapter_version_is_one():
    assert ADAPTER_VERSION == 1


def test_emotion_map_matches_the_design_table():
    assert list(EMOTION_MAP) == list(DESIGN_TABLE)
    for emotion, (span, cfg, instruction) in DESIGN_TABLE.items():
        spec = EMOTION_MAP[emotion]
        assert spec.clip == emotion
        assert spec.exaggeration == span
        assert spec.cfg_weight == cfg
        assert spec.instruction == instruction


@pytest.mark.parametrize(
    "emotion, intensity, expected",
    [
        ("neutral", 0.0, 0.35), ("neutral", 0.5, 0.425), ("neutral", 1.0, 0.50),
        ("angry", 0.0, 0.60), ("angry", 0.5, 0.80), ("angry", 1.0, 1.00),
        ("whisper", 0.5, 0.40),
    ],
)
def test_exaggeration_is_interpolated_by_intensity(emotion, intensity, expected):
    assert exaggeration(emotion, intensity) == pytest.approx(expected)


@pytest.mark.parametrize("bad", [-0.01, 1.01])
def test_intensity_outside_zero_to_one_is_refused(bad):
    with pytest.raises(AudioError, match="intensity"):
        exaggeration("warm", bad)


def test_an_unknown_emotion_is_named():
    with pytest.raises(AudioError, match="'gleeful'"):
        exaggeration("gleeful", 0.5)
    with pytest.raises(AudioError, match="'gleeful'"):
        qwen_instruction("gleeful", 0.5)


def test_qwen_instruction_words_the_intensity():
    base = EMOTION_MAP["warm"].instruction
    low, mid, high = (qwen_instruction("warm", i) for i in (0.2, 0.5, 0.8))
    assert mid == base
    assert "slightly" in low.lower() and base in low and "very" not in low.lower()
    assert "very" in high.lower() and base in high and "slightly" not in high.lower()


def test_qwen_instruction_boundaries():
    base = EMOTION_MAP["sad"].instruction
    assert qwen_instruction("sad", 0.34) == base
    assert qwen_instruction("sad", 0.67) == base
    assert qwen_instruction("sad", 0.33) != base
    assert qwen_instruction("sad", 0.68) != base


def test_render_job_is_frozen():
    job = RenderJob(text="Hi.", emotion="neutral", intensity=0.5, seed=1, voice={}, reference_clip=None, instruction=None)
    with pytest.raises(Exception):
        job.text = "Bye."  # type: ignore[misc]


def test_engines_import_without_the_tts_extra():
    """The engine modules and the CLI load without touching mlx or torch."""
    code = (
        "import sys\n"
        "import sound_tool.cli, sound_tool.voice\n"
        "from sound_tool.tts import models\n"
        "from sound_tool.voice import real_engines\n"
        "assert set(real_engines()) == set(models.PINS)\n"
        "for name in ('mlx', 'mlx_audio', 'torch'):\n"
        "    assert name not in sys.modules, name\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def spoken(language, **kwargs):
    return RenderJob(text="こんにちは", emotion="neutral", intensity=0.5, seed=1, voice={"preset": "Ryan"},
                     reference_clip=Path("clip.flac"), instruction=None, language=language, **kwargs)


@pytest.mark.parametrize("module, language", [
    (chatterbox, "ja"), (chatterbox_turbo, "ja"), (chatterbox_multilingual, "xx"), (qwen3_custom, "sv"), (qwen3_clone, "sv"),
])
def test_an_engine_refuses_a_language_it_cannot_speak_before_loading(module, language, monkeypatch):
    monkeypatch.setattr(_mlx, "load", lambda pin: pytest.fail("loaded a model"))
    with pytest.raises(AudioError, match=f"'{language}'"):
        module.Engine().render(spoken(language))


class Model:
    sample_rate = 24000

    def __init__(self):
        self.asked = {}

    def _take(self, **kwargs):
        self.asked = kwargs
        return [SimpleNamespace(audio=[0.1, 0.2], sample_rate=self.sample_rate)]

    generate = generate_custom_voice = generate_voice_design = _take


@pytest.fixture
def model(monkeypatch):
    model = Model()
    monkeypatch.setattr(_mlx, "load", lambda pin: model)
    monkeypatch.setattr(_mlx, "seed", lambda value: None)
    return model


def test_the_language_reaches_each_engine_in_its_own_words(model, monkeypatch):
    qwen3_custom.Engine().render(spoken("ja"))
    assert model.asked["language"] == "japanese"
    qwen3_design.Engine().design("A bear.", "こんにちは", None, 1, "ja")
    assert model.asked["language"] == "japanese"
    qwen3_clone.Engine().render(spoken("ja", reference_text="どうも"))
    assert (model.asked["lang_code"], model.asked["ref_text"]) == ("japanese", "どうも")
    monkeypatch.setattr(chatterbox_multilingual, "find_spec", lambda name: object())
    chatterbox_multilingual.Engine().render(spoken("ja"))
    assert model.asked["lang_code"] == "ja"


def test_english_is_asked_for_as_it_always_was(model):
    qwen3_custom.Engine().render(spoken("en"))
    assert model.asked["language"] == "english"


def test_japanese_without_the_kanji_reader_is_refused(model, monkeypatch):
    monkeypatch.setattr(chatterbox_multilingual, "find_spec", lambda name: None)
    with pytest.raises(AudioError, match="pykakasi"):
        chatterbox_multilingual.Engine().render(spoken("ja"))


def test_qwen_clone_needs_to_know_what_its_clip_says(model):
    with pytest.raises(AudioError, match="what it says"):
        qwen3_clone.Engine().render(spoken("ja"))
