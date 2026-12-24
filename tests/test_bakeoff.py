"""`voice bakeoff` over fake engines: no weights, no network."""
import json
import re

import pytest
import soundfile as sf

from sound_tool import loudness
from sound_tool.bakeoff import bakeoff, bakeoff_jobs, design_voice, load_bakeoff, select_candidate
from sound_tool.config import load_config
from sound_tool.errors import AudioError
from test_voice import FakeDesign, FakeEncoder, FakeEngine, fake_engines

# Selection ---------------------------------------------------------------------


def test_select_keeps_the_most_similar_above_the_threshold():
    assert select_candidate([0.80, 0.91, 0.60, 0.88]) == (1, False)


def test_select_discards_below_the_threshold_and_flags_when_none_passes():
    assert select_candidate([0.70, 0.74, 0.20, 0.10]) == (1, True)


def test_select_refuses_no_candidates():
    with pytest.raises(AudioError):
        select_candidate([])


# Design ----------------------------------------------------------------------------


def test_design_writes_candidates_and_keeps_the_most_similar_clip(project, tmp_path):
    config = load_config(project)
    engine = FakeDesign()
    # Neutral candidate 0 is the reference; then 4 candidates for "warm".
    encoder = FakeEncoder([[1, 0], [0.5, 1], [1, 0.1], [1, 0.9], [0, 1]])
    result = design_voice(
        config, load_bakeoff(project), "A", engine, encoder, tmp_path, emotions=["neutral", "warm"], candidates=4, echo=lambda *_: None
    )
    assert sorted(p.name for p in (tmp_path / "neutral_candidates").iterdir()) == [f"A_{k}.wav" for k in range(4)]
    assert result.kept["warm"] == 1
    assert result.flagged == []
    assert (tmp_path / "designed" / "A" / "warm.wav").exists()
    assert (tmp_path / "designed" / "A" / "neutral.wav").exists()
    seeds = [d[3] for d in engine.designs]
    base = load_bakeoff(project).voices["A"].seed
    assert seeds == [base, base + 1, base + 2, base + 3] * 2
    # The neutral candidates read the description alone; the emotions append their instruction.
    assert [d[2] for d in engine.designs[:4]] == [None] * 4
    assert all("Warm, gentle" in d[2] for d in engine.designs[4:])
    assert all(d[1] == load_bakeoff(project).voices["A"].reference_text for d in engine.designs)


def test_design_flags_an_emotion_with_no_candidate_above_the_threshold(project, tmp_path):
    config = load_config(project)
    encoder = FakeEncoder([[1, 0], [0, 1], [0.2, 1], [0.1, 1], [0, 1]])
    result = design_voice(
        config, load_bakeoff(project), "B", FakeDesign(), encoder, tmp_path, emotions=["neutral", "grave"], candidates=4, echo=lambda *_: None
    )
    assert result.flagged == ["grave"]
    assert result.kept["grave"] == 1


def test_design_refuses_an_unknown_narrator(project, tmp_path):
    with pytest.raises(AudioError, match="'C'"):
        design_voice(load_config(project), load_bakeoff(project), "C", FakeDesign(), FakeEncoder(), tmp_path, echo=lambda *_: None)


# Bake-off ------------------------------------------------------------------------


def test_bakeoff_has_32_distinct_jobs_with_sighs_only_on_turbo_lines_3_6_7(project):
    jobs = bakeoff_jobs(load_bakeoff(project))
    assert len(jobs) == 32
    assert len({(j.line, j.configuration, j.narrator) for j in jobs}) == 32
    assert {(j.configuration, j.narrator) for j in jobs} == {("a", "A"), ("b", "A"), ("c", "A"), ("a", "B")}
    tagged = {(j.configuration, j.line) for j in jobs if "[sigh]" in j.text}
    assert tagged == {("b", 3), ("b", 6), ("b", 7)}


def test_bakeoff_writes_the_listening_test(project):
    config = load_config(project)
    engines = fake_engines()
    out = bakeoff(config, engines, FakeEncoder(), echo=lambda *_: None)
    assert out == project / "bakeoff"
    labels = [f"c{n:02d}" for n in range(1, 33)]
    assert sorted(p.stem for p in out.glob("*.wav")) == labels

    key = json.loads((out / "key.json").read_text())
    assert sorted(key) == labels
    triples = {(v["line"], v["configuration"], v["narrator"]) for v in key.values()}
    assert len(triples) == 32
    assert {(c, n) for _, c, n in triples} == {("a", "A"), ("b", "A"), ("c", "A"), ("a", "B")}

    score = (out / "score.md").read_text()
    rows = re.findall(r"^\| (c\d\d) \|", score, flags=re.M)
    assert rows == labels
    assert "key.json" in score.split("|")[0]
    for word in ("Naturalness", "Emotion fit", "Same voice", "Artifact", "4.0", "3.5"):
        assert word in score

    candidates = sorted(p.name for p in (out / "neutral_candidates").iterdir())
    assert candidates == [f"{n}_{k}.wav" for n in "AB" for k in range(4)]
    for narrator in "AB":
        for emotion in ("neutral", "warm", "grave", "tense", "triumphant", "sad", "whisper"):
            assert (out / "designed" / narrator / f"{emotion}.wav").exists()

    for wav in [*out.glob("*.wav"), *(out / "neutral_candidates").glob("*.wav"), *(out / "designed").rglob("*.wav")]:
        x, sr = sf.read(wav)
        assert sr == config.sample_rate
        assert loudness.integrated(x, sr) == pytest.approx(-18, abs=1.0), wav
        assert loudness.true_peak_db(x) <= -1.5 + 0.05, wav


def test_bakeoff_routes_each_configuration_to_its_engine_and_clip(project):
    config = load_config(project)
    engines = fake_engines()
    out = bakeoff(config, engines, FakeEncoder(), echo=lambda *_: None)
    a_jobs = engines["chatterbox"].jobs
    assert len(a_jobs) == 16
    for job in a_jobs:
        narrator = job.reference_clip.parent.name
        assert job.reference_clip == out / "designed" / narrator / f"{job.emotion}.wav"
        assert job.instruction is None
    turbo = engines["chatterbox_turbo"].jobs
    assert len(turbo) == 8 and all(j.reference_clip == out / "designed" / "A" / "neutral.wav" for j in turbo)
    custom = engines["qwen3_custom"].jobs
    assert len(custom) == 8
    assert all(j.voice["preset"] == "Ryan" and j.instruction for j in custom)
    assert all(j.reference_clip is None for j in custom)


def test_bakeoff_labels_are_deterministic_and_designs_are_reused(project):
    config = load_config(project)
    first = bakeoff(config, fake_engines(), FakeEncoder(), echo=lambda *_: None)
    key_one = (first / "key.json").read_text()
    engines = fake_engines()
    bakeoff(config, engines, FakeEncoder(), echo=lambda *_: None)
    assert (first / "key.json").read_text() == key_one
    assert engines["qwen3_design"].designs == []  # designed/ was reused
    engines = fake_engines()
    bakeoff(config, engines, FakeEncoder(), redesign=True, echo=lambda *_: None)
    assert len(engines["qwen3_design"].designs) == 2 * 4 * 7


def test_bakeoff_flags_a_weak_design_in_the_score_sheet(project):
    config = load_config(project)
    # A's neutral, then 4 per emotion; make every candidate of A's first emotion dissimilar.
    vectors = [[1, 0]] + [[0, 1]] * 4
    out = bakeoff(config, fake_engines(), FakeEncoder(vectors), echo=lambda *_: None)
    header = (out / "score.md").read_text().split("| Label")[0]
    assert "A warm" in header


def test_bakeoff_designs_a_narrator_again_when_its_record_lacks_an_emotion(project):
    config = load_config(project)
    out = bakeoff(config, fake_engines(), FakeEncoder(), echo=lambda *_: None)
    # A later design of one emotion leaves design.json without the others, though their clips remain.
    design_voice(
        config, load_bakeoff(project), "A", FakeDesign(), FakeEncoder(), out, emotions=["neutral", "warm"], echo=lambda *_: None)
    engines = fake_engines()
    bakeoff(config, engines, FakeEncoder(), echo=lambda *_: None)
    designs = engines["qwen3_design"].designs
    assert len(designs) == 4 * 7  # A designed again in full, B reused
    assert {d[0] for d in designs} == {load_bakeoff(project).voices["A"].description}
    record = json.loads((out / "designed" / "A" / "design.json").read_text())
    assert sorted(record["similarities"]) == sorted(["warm", "grave", "tense", "triumphant", "sad", "whisper"])


def test_bakeoff_designs_a_narrator_again_when_its_record_has_other_candidates(project):
    config = load_config(project)
    out = bakeoff(config, fake_engines(), FakeEncoder(), echo=lambda *_: None)
    emotions = ["neutral", "warm", "grave", "tense", "triumphant", "sad", "whisper"]
    design_voice(
        config, load_bakeoff(project), "B", FakeDesign(), FakeEncoder(), out, emotions=emotions, candidates=2, echo=lambda *_: None)
    engines = fake_engines()
    bakeoff(config, engines, FakeEncoder(), echo=lambda *_: None)
    assert {d[0] for d in engines["qwen3_design"].designs} == {load_bakeoff(project).voices["B"].description}


# What a project can ask for -------------------------------------------------------

JAPANESE = """
candidates = 2

[voices.bear]
description = "A slow, pleasant bear."
reference_text = "今日はいい天気ですね。"
language = "ja"

[voices.pig]
description = "A mumbling pig."
reference_text = "ここは寒いです。"
language = "ja"

[[configuration]]
id = "q"
engine = "qwen3_clone"
clip = "neutral"

[[run]]
configuration = "q"
voice = "bear"

[[run]]
configuration = "q"
voice = "pig"

[[line]]
voice = "bear"
text = "今日中で。"
spoken = "きょうじゅうで。"

[[line]]
voice = "pig"
text = "席替え……"
emotion = "sad"
"""


def test_each_voice_reads_its_own_lines_in_its_language(project):
    (project / "bakeoff.toml").write_text(JAPANESE, encoding="utf-8")
    engines = {"qwen3_clone": FakeEngine("qwen3_clone"), "qwen3_design": FakeDesign()}

    class NoEncoder:
        def embed(self, pcm, sr):
            raise AssertionError("neutral clips alone need no comparison")

    out = bakeoff(load_config(project), engines, NoEncoder(), echo=lambda *_: None)
    jobs = {j.reference_clip.parent.name: j for j in engines["qwen3_clone"].jobs}
    assert jobs["bear"].text == "きょうじゅうで。" and jobs["bear"].reference_text == "今日はいい天気ですね。"
    assert jobs["pig"].text == "席替え……"
    assert {j.language for j in jobs.values()} == {"ja"} and set(engines["qwen3_design"].languages) == {"ja"}
    score = (out / "score.md").read_text(encoding="utf-8")
    assert "1. (bear, neutral) 今日中で。" in score and "2. (pig, sad) 席替え……" in score


def test_a_changed_description_designs_that_voice_again(project):
    config = load_config(project)
    bakeoff(config, fake_engines(), FakeEncoder(), echo=lambda *_: None)
    path = project / "bakeoff.toml"
    path.write_text(path.read_text().replace("A woman in her forties", "A woman in her sixties"))
    engines = fake_engines()
    bakeoff(config, engines, FakeEncoder(), echo=lambda *_: None)
    assert len({d[0] for d in engines["qwen3_design"].designs}) == 1
    assert engines["qwen3_design"].designs[0][0].startswith("A woman in her sixties")


@pytest.mark.parametrize(
    "old, new, message",
    [
        ('engine = "qwen3_clone"', 'engine = "whistle"', "no engine 'whistle'"),
        ('clip = "neutral"', "", "needs clip"),
        ('configuration = "q"\nvoice = "pig"', 'configuration = "z"\nvoice = "pig"', "configuration 'z'"),
        ("[voices.pig]", "[voices.hog]", "unknown voice 'pig'"),
        ('emotion = "sad"', 'emotion = "gleeful"', "'gleeful'"),
        ('language = "ja"\n\n[[', 'tongue = "ja"\n\n[[', "voices.pig.*tongue"),
        ("candidates = 2", "candidates = 0", "at least 1"),
    ],
)
def test_a_mistake_in_the_file_is_named(project, old, new, message):
    assert old in JAPANESE
    (project / "bakeoff.toml").write_text(JAPANESE.replace(old, new), encoding="utf-8")
    with pytest.raises(AudioError, match=message):
        load_bakeoff(project)
