"""What every recorded clip shares: the engines, and the chain it goes through.

Every clip written, designed or rendered, goes through `postprocess`
(audio.toml's [voice]): resampled to the project's rate, high-passed,
silence trimmed with margins, normalised to LUFS-I with a true-peak ceiling.
"""
from fractions import Fraction
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.ndimage import maximum_filter1d
from scipy.signal import resample_poly

from . import dsp, loudness
from .config import Config, read_toml
from .errors import AudioError
from .tts.models import PINS

CANDIDATES = 4
VOICES_FILE = "voices.toml"


# Post-processing -------------------------------------------------------------------


def _resample(x: np.ndarray, sr: int, to: int) -> np.ndarray:
    if sr == to:
        return np.asarray(x, dtype=np.float64)
    ratio = Fraction(to, sr)
    return resample_poly(np.asarray(x, dtype=np.float64), ratio.numerator, ratio.denominator)


def _trim(x: np.ndarray, sr: int, threshold_db: float, before_ms: float, after_ms: float) -> np.ndarray:
    """Cuts silence (below `threshold_db` dBFS, held over 5 ms) at both ends,
    keeping `before_ms` before the first sound and `after_ms` after the last."""
    envelope = maximum_filter1d(np.abs(x), size=max(1, dsp.samples(5, sr)))
    loud = np.nonzero(envelope >= dsp.db2lin(threshold_db))[0]
    if not len(loud):
        return x[:0]
    start = max(0, loud[0] - dsp.samples(before_ms, sr))
    end = min(len(x), loud[-1] + 1 + dsp.samples(after_ms, sr))
    out = x[start:end]
    # A margin the source did not have is padded with silence.
    pad_before = dsp.samples(before_ms, sr) - (loud[0] - start)
    pad_after = dsp.samples(after_ms, sr) - (end - loud[-1] - 1)
    return np.concatenate([np.zeros(max(0, pad_before)), out, np.zeros(max(0, pad_after))])


def postprocess(pcm: np.ndarray, sr: int, config: Config, what: str = "clip") -> np.ndarray:
    """audio.toml's [voice] chain: resample to the project's rate, high-pass
    (4th order), trim silence with margins, normalise to `target_lufs_i`, and
    hold the true peak at or under `peak_dbtp` (limiting, then if need be
    lowering the whole clip)."""
    settings = config.voice
    out_sr = config.sample_rate
    x = _resample(np.nan_to_num(np.asarray(pcm, dtype=np.float64)).ravel(), sr, out_sr)
    if not np.any(np.abs(x) > 1e-6):
        raise AudioError(f"{what}: is silent")
    highpass = {"type": "highpass", "hz": settings["highpass_hz"]}
    x = dsp.apply_filter(dsp.apply_filter(x, out_sr, highpass), out_sr, highpass)
    target, ceiling = settings["target_lufs_i"], settings["peak_dbtp"]
    x = loudness.normalise(x, out_sr, "integrated", target, what)
    x = _trim(x, out_sr, settings["trim_db"], settings["keep_before_ms"], settings["keep_after_ms"])
    if not len(x):
        raise AudioError(f"{what}: is silent")
    for attempt in range(6):
        x = loudness.normalise(x, out_sr, "integrated", target, what)
        if loudness.true_peak_db(x) <= ceiling:
            return x
        x = dsp.limit(x, out_sr, ceiling - 0.5 - 0.25 * attempt, release_ms=80)
    peak = loudness.true_peak_db(x)
    return x * dsp.db2lin(min(0.0, ceiling - 0.05 - peak))


def write_wav(path: Path, x: np.ndarray, sr: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.asarray(x, dtype=np.float64), sr, subtype="PCM_24")
    return path


# The registry against the pins ------------------------------------------------------


def pin_problems(root: Path) -> list[str]:
    """Every engine in `voices.toml` whose model or revision isn't the one this
    version of the tool would load, a line each."""
    data = read_toml(Path(root) / VOICES_FILE, VOICES_FILE)
    found = []
    for name, table in data.items():
        if not isinstance(table, dict):
            continue
        tables = {name: (table, table.get("engine"))}
        if isinstance(table.get("design"), dict):
            tables[f"{name}.design"] = (table["design"], "qwen3_design")
        if isinstance(table.get("fallback"), dict):
            tables[f"{name}.fallback"] = (table["fallback"], table["fallback"].get("engine"))
        for where, (part, engine) in tables.items():
            if engine not in PINS:
                found.append(f"{VOICES_FILE}: {where}: no engine {engine!r} (expected one of {', '.join(sorted(PINS))})")
                continue
            pin = PINS[engine]
            for key, want in (("model", pin.repo), ("revision", pin.revision)):
                if part.get(key) != want:
                    found.append(f"{VOICES_FILE}: {where}.{key} is {part.get(key)!r}, but {engine} loads {want!r}")
    return found


def real_engines() -> dict:
    from .tts import (
        chatterbox, chatterbox_multilingual, chatterbox_turbo, qwen3_clone, qwen3_custom, qwen3_design,
    )

    modules = (chatterbox, chatterbox_multilingual, chatterbox_turbo, qwen3_clone, qwen3_custom, qwen3_design)
    return {m.Engine.name: m.Engine() for m in modules}


def real_encoder():
    from .tts.similarity import ChatterboxEncoder

    return ChatterboxEncoder()
