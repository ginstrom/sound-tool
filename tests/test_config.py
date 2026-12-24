import pytest

from sound_tool.config import load_config
from sound_tool.errors import AudioError
from conftest import FIXTURE


def test_reads_groups_and_settings():
    config = load_config(FIXTURE)
    assert config.sample_rate == 48000
    assert config.gap_ms == 50
    assert config.banks == ("ui", "battle", "world", "stings")
    impact = config.groups["impact"]
    assert (impact.measure, impact.target, impact.tolerance, impact.peak) == ("momentary_max", -19, 1.0, -1.0)
    assert config.groups["sting"].measure == "integrated"
    assert config.budgets["sfx_bytes_per_format"] == 3_000_000
    assert config.encode["voice"]["opus_kbps"] == 32
    assert config.voice["target_lufs_i"] == -18


def test_a_bad_group_names_it(empty_project):
    text = (empty_project / "audio.toml").read_text()
    (empty_project / "audio.toml").write_text(text.replace('measure = "integrated"', 'measure = "loudest"'))
    with pytest.raises(AudioError, match="groups.sting.*measure"):
        load_config(empty_project)


def test_a_missing_file_is_an_error(tmp_path):
    with pytest.raises(AudioError, match="audio.toml"):
        load_config(tmp_path)


def configure(project, text):
    path = project / "audio.toml"
    path.write_text(text + "\n" + path.read_text())
    return load_config(project)


def test_paths_default_to_a_web_project(project):
    config = load_config(project)
    assert config.path("sfx") == project.parent / "public" / "assets" / "audio" / "sfx"
    assert config.path("voice") == project.parent / "public" / "assets" / "voice"
    assert config.formats == ("opus", "mp3")


LOCALES = '''formats = ["opus"]
paths.voice = "../src/locales/{language}/voice"
paths.voice_manifest = "../src/locales/{language}/voice/manifest.json"
paths.voice_jobs = "voice.{language}.jobs.json"
'''


def test_voice_paths_can_be_one_a_language(project):
    config = configure(project, LOCALES)
    assert config.path("voice", "ja") == project.parent / "src" / "locales" / "ja" / "voice"
    assert config.path("voice_jobs", "ja") == project / "voice.ja.jobs.json"
    with pytest.raises(AudioError, match="--language"):
        config.path("voice")


def test_a_language_for_a_project_with_one_is_refused(project):
    with pytest.raises(AudioError, match="no {language}"):
        load_config(project).path("voice", "ja")


@pytest.mark.parametrize("text, message", [
    ('paths.music = "x"', "paths.music"),
    ('paths.voice = "x/{language}"', "must all hold"),
    ('paths.sfx = "x/{language}"', "no language"),
    ('formats = ["wav"]', "formats"),
    ("formats = []", "formats"),
])
def test_a_bad_path_or_format_is_named(project, text, message):
    with pytest.raises(AudioError, match=message):
        configure(project, text)
