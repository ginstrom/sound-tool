"""`audio.toml`: the build's settings, where the project root is, and where the
finished files go."""
import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from .errors import AudioError
from .loudness import MEASURES

CONFIG_FILE = "audio.toml"
FORMATS = ("opus", "mp3")

# Where a project keeps what the tool reads and writes, relative to its root.
# `audio.toml`'s [paths] overrides any of them. The three voice paths may hold
# {language}, for a project that records its lines in several languages.
PATHS = {
    "sfx": "../public/assets/audio/sfx",
    "voice": "../public/assets/voice",
    "voice_manifest": "voice.manifest.json",
    "voice_jobs": "narration.jobs.json",
}
LANGUAGE_SLOT = "{language}"


def default_root() -> Path:
    """The nearest `audio/` holding an `audio.toml`, from the working directory up."""
    for folder in [Path.cwd(), *Path.cwd().parents]:
        if (folder / "audio" / CONFIG_FILE).exists():
            return folder / "audio"
    return Path.cwd() / "audio"


@dataclass(frozen=True)
class Group:
    name: str
    measure: str
    target: float
    tolerance: float
    peak: float


@dataclass(frozen=True)
class Config:
    root: Path
    sample_rate: int
    gap_ms: float
    banks: tuple[str, ...]
    budgets: dict
    groups: dict[str, Group]
    encode: dict
    voice: dict
    paths: dict = field(default_factory=lambda: dict(PATHS))
    formats: tuple[str, ...] = FORMATS

    def path(self, name: str, language: str | None = None) -> Path:
        """One of the project's paths, its {language} filled in."""
        text = self.paths[name]
        if LANGUAGE_SLOT in text:
            if not language:
                raise AudioError(f"{CONFIG_FILE}: paths.{name} is one a language; say which with --language")
            text = text.replace(LANGUAGE_SLOT, language)
        elif language:
            raise AudioError(f"--language {language}: {CONFIG_FILE}'s paths.{name} has no {LANGUAGE_SLOT}")
        return Path(os.path.normpath(self.root / text))


def read_toml(path: Path, what: str | None = None) -> dict:
    what = what or path.name
    if not path.exists():
        raise AudioError(f"{what}: not found at {path}")
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as error:
        raise AudioError(f"{what}: invalid TOML: {error}") from None


def _number(table: dict, key: str, where: str) -> float:
    value = table.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AudioError(f"{CONFIG_FILE}: {where}.{key} must be a number")
    return value


def load_config(root: Path) -> Config:
    root = Path(root)
    data = read_toml(root / CONFIG_FILE, CONFIG_FILE)
    groups = {}
    for name, table in data.get("groups", {}).items():
        where = f"groups.{name}"
        measure = table.get("measure")
        if measure not in MEASURES:
            raise AudioError(f"{CONFIG_FILE}: {where}.measure must be one of {', '.join(MEASURES)}, not {measure!r}")
        groups[name] = Group(
            name=name,
            measure=measure,
            target=_number(table, "target", where),
            tolerance=_number(table, "tolerance", where),
            peak=_number(table, "peak", where),
        )
    sample_rate = data.get("sample_rate")
    if not isinstance(sample_rate, int) or sample_rate <= 0:
        raise AudioError(f"{CONFIG_FILE}: sample_rate must be a positive integer")
    paths = data.get("paths", {})
    for name, value in paths.items():
        if name not in PATHS:
            raise AudioError(f"{CONFIG_FILE}: paths.{name} is not one of {', '.join(PATHS)}")
        if not isinstance(value, str) or not value:
            raise AudioError(f"{CONFIG_FILE}: paths.{name} must be a path")
    if LANGUAGE_SLOT in paths.get("sfx", ""):
        raise AudioError(f"{CONFIG_FILE}: paths.sfx can't hold {LANGUAGE_SLOT}: effects have no language")
    paths = {**PATHS, **paths}
    if len({LANGUAGE_SLOT in paths[name] for name in ("voice", "voice_manifest", "voice_jobs")}) > 1:
        raise AudioError(
            f"{CONFIG_FILE}: paths.voice, voice_manifest and voice_jobs must all hold {LANGUAGE_SLOT}, or none"
        )
    formats = tuple(data.get("formats", FORMATS))
    if not formats or len(set(formats)) != len(formats) or not set(formats) <= set(FORMATS):
        raise AudioError(f"{CONFIG_FILE}: formats must list one or more of {', '.join(FORMATS)}")
    return Config(
        root=root,
        sample_rate=sample_rate,
        gap_ms=data.get("gap_ms", 50),
        banks=tuple(data.get("banks", ())),
        budgets=dict(data.get("budgets", {})),
        groups=groups,
        encode=dict(data.get("encode", {})),
        voice=dict(data.get("voice", {})),
        paths=paths,
        formats=formats,
    )
