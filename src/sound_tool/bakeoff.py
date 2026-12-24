"""`voice bakeoff`: a blind listening test between engines, for a person to score.

The project's `bakeoff.toml` says what is compared:

    label_seed = 1                  # the blind labels' shuffle
    candidates = 4                  # neutral readings designed for each voice

    [voices.bear]                   # a voice, designed from a description
    description = "..."             # never a real person's voice
    reference_text = "..."          # what its reference clips say, in its language
    language = "ja"                 # default "en"
    seed = 7

    [[configuration]]
    id = "a"
    engine = "qwen3_clone"
    clip = "neutral"                # or "emotion": the line's emotion clip; none for a preset
    # preset = "Ryan"               # qwen3_custom's speaker

    [[run]]                         # which configuration reads as which voice
    configuration = "a"
    voice = "bear"

    [[line]]
    text = "..."                    # shown on the score sheet
    spoken = "..."                  # what the engine is given, when it differs
    emotion = "neutral"
    voice = "bear"                  # leave out for a line every voice reads
    only = { b = "[sigh] ..." }     # what one configuration is given instead

It designs each voice (unless `bakeoff/designed/` holds it): Qwen3-TTS
VoiceDesign reads the reference text from the description with seeds `seed` to
`seed + N - 1`, which are the neutral candidates; candidate 0 is the neutral
clip. For each other emotion the voice's lines need, it reads the same text
with the emotion's instruction appended; those under 0.75 speaker similarity
to the neutral clip are discarded and the most similar is kept (or, with none
above, the best, flagged).

Then it renders every run's lines, shuffles their labels, and writes the blind
clips, `key.json`, `score.md`, `neutral_candidates/` and `designed/` into
`<root>/bakeoff/`.
"""
import hashlib
import json
import random
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import loudness
from .config import Config, read_toml
from .errors import AudioError
from .tts.base import ADAPTER_VERSION, CLONING, DEFAULT_LANGUAGE, INSTRUCTED, RenderJob, emotion_spec, qwen_instruction
from .tts.models import PINS
from .tts.similarity import THRESHOLD, cosine
from .voice import CANDIDATES, postprocess, write_wav

BAKEOFF_FILE = "bakeoff.toml"
ID = re.compile(r"[A-Za-z0-9_-]+")


@dataclass(frozen=True)
class Voice:
    id: str
    description: str
    reference_text: str
    seed: int = 7
    language: str = DEFAULT_LANGUAGE


@dataclass(frozen=True)
class Configuration:
    id: str
    engine: str
    clip: str | None = None         # "emotion": the line's emotion clip; "neutral": the neutral clip
    preset: str | None = None       # qwen3_custom's speaker


@dataclass(frozen=True)
class Line:
    text: str
    emotion: str = "neutral"
    spoken: str | None = None
    voice: str | None = None
    only: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Bakeoff:
    voices: dict[str, Voice]
    configurations: dict[str, Configuration]
    runs: tuple[tuple[str, str], ...]
    lines: tuple[Line, ...]
    label_seed: int = 1
    candidates: int = CANDIDATES

    def voice(self, id: str) -> Voice:
        if id not in self.voices:
            raise AudioError(f"{BAKEOFF_FILE}: unknown voice '{id}' (expected one of {', '.join(self.voices)})")
        return self.voices[id]

    def lines_of(self, voice: str) -> list[tuple[int, Line]]:
        """The lines a voice reads, each with its number on the score sheet."""
        return [(n, line) for n, line in enumerate(self.lines, start=1) if line.voice in (None, voice)]

    def emotions(self, voice: str) -> list[str]:
        """The clips a voice needs designed: neutral, then what its lines ask for
        where a configuration clones the emotion's own clip."""
        by_emotion = any(self.configurations[c].clip == "emotion" for c, v in self.runs if v == voice)
        asked = [line.emotion for _, line in self.lines_of(voice)] if by_emotion else []
        return list(dict.fromkeys(["neutral", *asked]))


def _make(kind, table, where: str, **given):
    if not isinstance(table, dict):
        raise AudioError(f"{BAKEOFF_FILE}: {where} must be a table")
    try:
        return kind(**given, **table)
    except TypeError as error:
        raise AudioError(f"{BAKEOFF_FILE}: {where}: {str(error).split('__init__() ')[-1]}") from None


def load_bakeoff(root: Path) -> Bakeoff:
    data = read_toml(Path(root) / BAKEOFF_FILE, BAKEOFF_FILE)
    unknown = set(data) - {"voices", "configuration", "run", "line", "label_seed", "candidates"}
    if unknown:
        raise AudioError(f"{BAKEOFF_FILE}: unknown {', '.join(sorted(unknown))}")
    voices = {id: _make(Voice, table, f"voices.{id}", id=id) for id, table in data.get("voices", {}).items()}
    configurations = {}
    for n, table in enumerate(data.get("configuration", []), start=1):
        c = _make(Configuration, table, f"configuration {n}")
        if c.id in configurations:
            raise AudioError(f"{BAKEOFF_FILE}: two configurations are called '{c.id}'")
        if c.engine not in PINS or c.engine == "qwen3_design":
            raise AudioError(f"{BAKEOFF_FILE}: configuration {c.id}: no engine '{c.engine}' to compare")
        if c.engine in CLONING and c.clip not in ("neutral", "emotion"):
            raise AudioError(f"{BAKEOFF_FILE}: configuration {c.id}: {c.engine} needs clip = \"neutral\" or \"emotion\"")
        if c.engine == "qwen3_custom" and not c.preset:
            raise AudioError(f"{BAKEOFF_FILE}: configuration {c.id}: {c.engine} needs a preset")
        configurations[c.id] = c
    lines = tuple(_make(Line, table, f"line {n}") for n, table in enumerate(data.get("line", []), start=1))
    runs = []
    for n, table in enumerate(data.get("run", []), start=1):
        if not isinstance(table, dict) or set(table) != {"configuration", "voice"}:
            raise AudioError(f"{BAKEOFF_FILE}: run {n} needs a configuration and a voice, and nothing else")
        runs.append((table["configuration"], table["voice"]))
    test = Bakeoff(
        voices, configurations, tuple(runs), lines,
        data.get("label_seed", 1), data.get("candidates", CANDIDATES),
    )
    if not runs or not lines:
        raise AudioError(f"{BAKEOFF_FILE}: needs at least one [[run]] and one [[line]]")
    if not isinstance(test.candidates, int) or test.candidates < 1:
        raise AudioError(f"{BAKEOFF_FILE}: candidates must be at least 1")
    for id in voices:
        if not ID.fullmatch(id):    # it names a folder
            raise AudioError(f"{BAKEOFF_FILE}: voice '{id}' may hold only letters, digits, - and _")
    for configuration, voice in runs:
        if configuration not in configurations:
            raise AudioError(f"{BAKEOFF_FILE}: a run names configuration '{configuration}', which isn't there")
        test.voice(voice)
        if not test.lines_of(voice):
            raise AudioError(f"{BAKEOFF_FILE}: voice '{voice}' has no line to read")
    for n, line in enumerate(lines, start=1):
        emotion_spec(line.emotion)
        if line.voice is not None:
            test.voice(line.voice)
        for id in line.only:
            if id not in configurations:
                raise AudioError(f"{BAKEOFF_FILE}: line {n}: only names configuration '{id}', which isn't there")
    return test


# Design --------------------------------------------------------------------------------


def select_candidate(similarities: list[float], threshold: float = THRESHOLD) -> tuple[int, bool]:
    """The candidate kept: the most similar of those at or above `threshold`;
    with none there, the most similar, flagged (True)."""
    if not similarities:
        raise AudioError("no candidates to choose from")
    best = int(np.argmax(similarities))
    return best, similarities[best] < threshold


@dataclass
class DesignResult:
    narrator: str
    similarities: dict[str, list[float]] = field(default_factory=dict)
    kept: dict[str, int] = field(default_factory=dict)
    flagged: list[str] = field(default_factory=list)

    def to_json(self) -> dict:
        return {"narrator": self.narrator, "similarities": self.similarities, "kept": self.kept, "flagged": self.flagged}

    @classmethod
    def from_json(cls, data: dict) -> "DesignResult":
        return cls(data["narrator"], data["similarities"], data["kept"], data["flagged"])


def design_voice(
    config: Config,
    test: Bakeoff,
    narrator: str,
    engine,
    encoder,
    out: Path,
    emotions: list[str] | None = None,
    candidates: int = CANDIDATES,
    echo=print,
) -> DesignResult:
    """Designs a narrator's clips into `out/neutral_candidates/<N>_<k>.wav` and
    `out/designed/<N>/<emotion>.wav` (and `design.json`, the similarities)."""
    voice = test.voice(narrator)
    emotions = emotions or test.emotions(narrator)
    for emotion in emotions:
        emotion_spec(emotion)
    sr = config.sample_rate
    folder = Path(out) / "designed" / narrator
    result = DesignResult(narrator)

    neutral = []
    for k in range(candidates):
        pcm, engine_sr = engine.design(voice.description, voice.reference_text, None, voice.seed + k, voice.language)
        clip = postprocess(pcm, engine_sr, config, f"narrator {narrator} neutral candidate {k}")
        write_wav(Path(out) / "neutral_candidates" / f"{narrator}_{k}.wav", clip, sr)
        neutral.append(clip)
    write_wav(folder / "neutral.wav", neutral[0], sr)
    # The encoder is another model to load, so only when something is compared with it.
    reference = encoder.embed(neutral[0], sr) if set(emotions) - {"neutral"} else None
    echo(f"narrator {narrator}: neutral = candidate 0 of {candidates}")

    for emotion in emotions:
        if emotion == "neutral":
            continue
        instruction = emotion_spec(emotion).instruction
        clips, scores = [], []
        for k in range(candidates):
            pcm, engine_sr = engine.design(voice.description, voice.reference_text, instruction, voice.seed + k, voice.language)
            clip = postprocess(pcm, engine_sr, config, f"narrator {narrator} {emotion} candidate {k}")
            clips.append(clip)
            scores.append(round(cosine(reference, encoder.embed(clip, sr)), 4))
        kept, flagged = select_candidate(scores)
        result.similarities[emotion] = scores
        result.kept[emotion] = kept
        if flagged:
            result.flagged.append(emotion)
        write_wav(folder / f"{emotion}.wav", clips[kept], sr)
        marks = "  ".join(f"{k}:{s:.3f}{'*' if k == kept else ''}" for k, s in enumerate(scores))
        echo(f"narrator {narrator} {emotion:<10} {marks}{'   FLAGGED: none reaches 0.75' if flagged else ''}")
    record = {**result.to_json(), "voice": asdict(voice)}
    (folder / "design.json").write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


# The bake-off ------------------------------------------------------------------------------


@dataclass(frozen=True)
class BakeoffJob:
    line: int
    configuration: str
    narrator: str
    emotion: str
    text: str
    seed: int


def _seed(configuration: str, narrator: str, line: int) -> int:
    digest = hashlib.sha256(f"bakeoff:{configuration}:{narrator}:{line}".encode()).hexdigest()
    return int(digest[:8], 16)


def bakeoff_jobs(test: Bakeoff) -> list[BakeoffJob]:
    jobs = []
    for configuration, narrator in test.runs:
        for number, line in test.lines_of(narrator):
            text = line.only.get(configuration, line.spoken or line.text)
            jobs.append(
                BakeoffJob(number, configuration, narrator, line.emotion, text, _seed(configuration, narrator, number))
            )
    return jobs


def _designed(out: Path, voice: Voice, emotions: list[str], candidates: int) -> DesignResult | None:
    narrator = voice.id
    folder = out / "designed" / narrator
    record = folder / "design.json"
    files = [folder / f"{e}.wav" for e in emotions] + [
        out / "neutral_candidates" / f"{narrator}_{k}.wav" for k in range(candidates)
    ]
    if not record.exists() or not all(f.exists() for f in files):
        return None
    data = json.loads(record.read_text(encoding="utf-8"))
    if data.get("voice") != asdict(voice):
        return None
    result = DesignResult.from_json(data)
    # A design of fewer emotions or other candidates since leaves clips its record does not vouch for.
    for emotion in emotions:
        if emotion != "neutral" and len(result.similarities.get(emotion, [])) != candidates:
            return None
    return result


def _render_job(test: Bakeoff, job: BakeoffJob, out: Path) -> RenderJob:
    configuration = test.configurations[job.configuration]
    speaker = test.voice(job.narrator)
    pin = PINS[configuration.engine]
    voice = {"engine": configuration.engine, "model": pin.repo, "revision": pin.revision, "params": {}}
    clip, instruction = None, None
    if configuration.clip == "emotion":
        clip = out / "designed" / job.narrator / f"{job.emotion}.wav"
    elif configuration.clip == "neutral":
        clip = out / "designed" / job.narrator / "neutral.wav"
    if configuration.preset:
        voice["preset"] = configuration.preset
    if configuration.engine in INSTRUCTED:
        instruction = qwen_instruction(job.emotion)
    return RenderJob(
        text=job.text, emotion=job.emotion, intensity=0.5, seed=job.seed, voice=voice,
        reference_clip=clip, instruction=instruction, language=speaker.language,
        reference_text=speaker.reference_text,
    )


SCORE_HEAD = """# Listening test: score sheet

**Do not open `key.json` until the first pass is done**: it says which clip
is which engine and voice.

**First pass, blind.** Listen to each clip `{first}.wav` … `{last}.wav` in this
folder (in any order; the labels are shuffled; the line list below gives each
line's intended mood) and fill these columns of its row:

- **Naturalness 1–5**: 5 sounds like a person speaking; 1 is plainly synthetic.
- **Emotion fit 1–5**: how well the delivery fits the line's mood.
- **Artifact (y/n, note)**: a mispronunciation, a misread word, wrong pitch
  accent, a glitch, a click, a cut word, a strange breath. Name it.

**Second pass, with the key.** Now open `key.json`: each clip's `configuration`
and `narrator` say which set it belongs to ({runs}), and `line` which line it
reads. For each set, play its first line and then each of its other clips, and
fill **Same voice as its first line (y/n)**: does it sound like the same
speaker?

The gate: a configuration is adoptable when its mean naturalness is at least
**4.0**, its mean emotion fit at least **3.5**, every clip is the same voice,
and every artifact would be fixed by at most three takes.

Then listen to `neutral_candidates/` ({candidates} neutral readings for each
voice; `_0` is the one the clips were cloned from) and name the one to keep for
each voice.

Return: this sheet filled; the configuration you choose, or "none passes"; and
the neutral candidate to keep for each voice.

The lines, for reference:

{lines}
{flags}
| Label | Naturalness 1–5 | Emotion fit 1–5 | Same voice as its first line (y/n) | Artifact (y/n, note) |
| --- | --- | --- | --- | --- |
"""


def _score_sheet(test: Bakeoff, labels: list[str], designs: dict[str, DesignResult], candidates: int) -> str:
    lines = "\n".join(
        f"{n}. ({', '.join(filter(None, (line.voice, line.emotion)))}) {line.text}" for n, line in enumerate(test.lines, start=1)
    )
    flagged = [
        f"- {d.narrator} {e} (best similarity {max(d.similarities[e]):.2f})"
        for d in designs.values()
        for e in d.flagged
    ]
    flags = (
        "\n**Designed clips flagged** (no candidate reached speaker similarity 0.75 to the "
        "neutral clip, so the closest was kept; expect those clips to drift from the voice):\n\n"
        + "\n".join(flagged)
        + "\n"
        if flagged
        else ""
    )
    head = SCORE_HEAD.format(
        lines=lines, flags=flags, first=labels[0], last=labels[-1], candidates=candidates,
        runs=", ".join(f"{c}/{n}" for c, n in test.runs),
    )
    return head + "".join(f"| {label} |  |  |  |  |\n" for label in labels)


def bakeoff(
    config: Config,
    engines: dict,
    encoder,
    redesign: bool = False,
    candidates: int | None = None,
    echo=print,
) -> Path:
    test = load_bakeoff(config.root)
    candidates = test.candidates if candidates is None else candidates
    out = Path(config.root) / "bakeoff"
    out.mkdir(parents=True, exist_ok=True)
    sr = config.sample_rate
    designs = {}
    for narrator in sorted({n for _, n in test.runs}):
        emotions = test.emotions(narrator)
        found = None if redesign else _designed(out, test.voice(narrator), emotions, candidates)
        if found:
            echo(f"narrator {narrator}: reusing designed/{narrator}/ (--redesign to make it again)")
            designs[narrator] = found
        else:
            designs[narrator] = design_voice(
                config, test, narrator, engines["qwen3_design"], encoder, out, emotions, candidates, echo
            )

    # An earlier test's clips would be taken for this one's.
    for old in out.glob("c[0-9]*.wav"):
        old.unlink()
    jobs = bakeoff_jobs(test)
    order = list(range(len(jobs)))
    random.Random(test.label_seed).shuffle(order)
    labels = [f"c{n:02d}" for n in range(1, len(jobs) + 1)]
    key = {}
    echo(f"{'label':<5}  {'run':<4} {'line':>4}  {'LUFS-I':>6}  {'dBTP':>5}  {'s':>5}")
    for label, index in zip(labels, order):
        job = jobs[index]
        engine = engines[test.configurations[job.configuration].engine]
        what = f"line {job.line}, configuration {job.configuration}, narrator {job.narrator}"
        pcm, engine_sr = engine.render(_render_job(test, job, out))
        clip = postprocess(pcm, engine_sr, config, what)
        write_wav(out / f"{label}.wav", clip, sr)
        key[label] = {
            "line": job.line,
            "configuration": job.configuration,
            "narrator": job.narrator,
            "emotion": job.emotion,
            "text": job.text,
            "seed": job.seed,
            "engine": engine.fingerprint(),
            "adapter_version": ADAPTER_VERSION,
        }
        echo(
            f"{label:<5}  {job.configuration}/{job.narrator}  {job.line:>4}  "
            f"{loudness.integrated(clip, sr):>6.1f}  {loudness.true_peak_db(clip):>5.1f}  {len(clip) / sr:>5.1f}"
        )
    (out / "key.json").write_text(json.dumps(key, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "score.md").write_text(_score_sheet(test, labels, designs, candidates), encoding="utf-8")
    return out
