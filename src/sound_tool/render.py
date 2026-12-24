"""`voice render`: the shipped lines.

Reads the project's job file (`paths.voice_jobs`, which the project writes),
compares each job's hash with `paths.voice_manifest` and renders only
the lines whose hash differs, that have no entry or whose files are missing.
A line is rendered by the engine its voice table names (a cloning engine is
given the voice's clip for the emotion, else its neutral clip; a Qwen3 engine
that takes instructions is told the emotion) in the voice's `language`, put
through audio.toml's [voice] chain, encoded into `paths.voice` as `<line>.opus`
(mono, voip) and `.mp3` (mono VBR), whichever `formats` lists, and recorded in
the manifest. With {language} in the paths, one run renders one language. Files of lines no longer in the jobs are deleted
with their entries. Nothing is written when the job file's adapter version
differs from `voices.toml`'s or the adapter's.
"""
import json
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from . import loudness
from .build import manifest_text
from .config import Config, read_toml
from .errors import AudioError
from .tts.base import ADAPTER_VERSION, CLONING, INSTRUCTED, RenderJob, language_of, qwen_instruction
from .voice import VOICES_FILE, postprocess, write_wav

PEAK_SLACK_DB = 0.01      # true-peak measurement noise allowed over the ceiling


@dataclass
class RenderReport:
    rendered: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)


def _read_json(path: Path, jobs: bool = False) -> dict:
    what = path.name
    if not path.exists():
        raise AudioError(f"{what}: not found at {path}" + (" (export the project's lines first)" if jobs else ""))
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise AudioError(f"{what}: invalid JSON: {error}") from None


def _reference(root: Path, job: dict) -> Path | None:
    """The clip a cloning engine is given for the job's emotion: the emotion's
    own clip, else the voice's neutral one."""
    table = job["voiceTable"]
    if table["engine"] not in CLONING:
        return None
    clips = table.get("clips") or {}
    relative = clips.get(job["emotion"]) or clips.get("neutral")
    if relative is None:
        raise AudioError(f"line {job['line']}: voice {job['voice']} has no clip for {job['emotion']} and no neutral clip")
    path = root / relative
    if not path.exists():
        raise AudioError(f"line {job['line']}: reference clip {relative} is missing")
    return path


def _render_job(root: Path, job: dict) -> RenderJob:
    table = job["voiceTable"]
    instruction = qwen_instruction(job["emotion"], job["intensity"]) if table["engine"] in INSTRUCTED else None
    return RenderJob(
        text=job["spoken"], emotion=job["emotion"], intensity=job["intensity"], seed=job["seed"],
        voice=table, reference_clip=_reference(root, job), instruction=instruction,
        language=language_of(table), reference_text=(table.get("design") or {}).get("reference_text"),
    )


def _encode(wav: Path, out: Path, fmt: str, settings: dict) -> None:
    common = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(wav), "-ac", "1", "-ar", "48000",
              "-map_metadata", "-1", "-fflags", "+bitexact", "-flags:a", "+bitexact"]
    if fmt == "opus":
        codec = ["-c:a", "libopus", "-b:a", f"{settings.get('opus_kbps', 32)}k", "-vbr", "on", "-application", "voip"]
    else:
        codec = ["-c:a", "libmp3lame", "-q:a", str(settings.get("mp3_q", 7))]
    result = subprocess.run([*common, *codec, str(out)], capture_output=True, text=True)
    if result.returncode != 0:
        raise AudioError(f"ffmpeg could not encode {out.name}: {' '.join(result.stderr.split())}")


def _needs_render(job: dict, manifest: dict, folder: Path, formats: tuple[str, ...]) -> bool:
    entry = manifest["lines"].get(job["line"])
    files = all((folder / f"{job['line']}.{fmt}").is_file() for fmt in formats)
    return entry is None or entry.get("hash") != job["hash"] or not files


def render_lines(config: Config, engines: dict, language: str | None = None, echo=print) -> RenderReport:
    root = Path(config.root)
    jobs_path = config.path("voice_jobs", language)
    jobs_file = _read_json(jobs_path, jobs=True)
    registry = read_toml(root / VOICES_FILE, VOICES_FILE)
    for what, version in (("voices.toml", registry.get("adapter_version")), ("the adapter", ADAPTER_VERSION)):
        if jobs_file.get("adapter_version") != version:
            raise AudioError(
                f"{jobs_path.name}: adapter_version {jobs_file.get('adapter_version')} differs from {what}'s {version}; "
                "export the project's lines again"
            )
    jobs = jobs_file["jobs"]
    if language:
        for job in jobs:
            if language_of(job["voiceTable"]) != language:
                raise AudioError(
                    f"line {job['line']}: voice {job['voice']} speaks {language_of(job['voiceTable'])}, not {language}"
                )
    manifest_path = config.path("voice_manifest", language)
    manifest = _read_json(manifest_path) if manifest_path.exists() else {"version": 1, "lines": {}}
    manifest.setdefault("lines", {})
    folder = config.path("voice", language)
    folder.mkdir(parents=True, exist_ok=True)
    sr = config.sample_rate
    report = RenderReport()
    ceiling = config.voice["peak_dbtp"]

    for job in jobs:
        line = job["line"]
        if not _needs_render(job, manifest, folder, config.formats):
            report.skipped.append(line)
            continue
        engine_name = job["voiceTable"]["engine"]
        if engine_name not in engines:
            raise AudioError(f"line {line}: no engine '{engine_name}'")
        try:
            engine = engines[engine_name]
            pcm, engine_sr = engine.render(_render_job(root, job))
            clip = postprocess(pcm, engine_sr, config, f"line {line}")
            peak = loudness.true_peak_db(clip)
            if peak > ceiling + PEAK_SLACK_DB:
                raise AudioError(f"line {line}: true peak {peak:.2f} dBTP is over {ceiling}")
            with tempfile.TemporaryDirectory() as tmp:
                wav = write_wav(Path(tmp) / f"{line}.wav", clip, sr)
                for fmt in config.formats:
                    _encode(wav, folder / f"{line}.{fmt}", fmt, config.encode.get("voice", {}))
        except AudioError as error:
            raise AudioError(str(error) if str(error).startswith(f"line {line}") else f"line {line}: {error}") from None
        table = job["voiceTable"]
        manifest["lines"][line] = {
            "hash": job["hash"],
            "durationMs": round(len(clip) / sr * 1000),
            "voice": job["voice"],
            "engine": f"{engine_name}@{table['revision']}",
        }
        report.rendered.append(line)
        echo(f"rendered {line}: {len(clip) / sr:.2f} s, {loudness.integrated(clip, sr):.1f} LUFS-I, {peak:.2f} dBTP")

    wanted = {job["line"] for job in jobs}
    for path in sorted(folder.glob("*")):
        if path.suffix[1:] in config.formats and path.stem not in wanted:
            path.unlink()
            if path.stem not in report.deleted:
                report.deleted.append(path.stem)
    for line in sorted(set(manifest["lines"]) - wanted):
        del manifest["lines"][line]
        if line not in report.deleted:
            report.deleted.append(line)

    limit = config.budgets.get("voice_bytes_per_format")
    if limit is not None:
        for fmt in config.formats:
            used = sum(p.stat().st_size for p in folder.glob(f"*.{fmt}"))
            if used > int(limit):
                raise AudioError(f"budget voice_bytes_per_format: {folder.name}/*.{fmt} hold {used:,} bytes, over {int(limit):,}")

    text = manifest_text(manifest)
    if not manifest_path.exists() or manifest_path.read_text(encoding="utf-8") != text:
        manifest_path.write_text(text, encoding="utf-8")
    echo(f"rendered {len(report.rendered)}, skipped {len(report.skipped)}, deleted {len(report.deleted)}")
    return report
