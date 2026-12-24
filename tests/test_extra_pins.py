"""A model's own code fetches a tokenizer without naming a commit. Ours names it."""

import sys
from types import SimpleNamespace

import pytest

from sound_tool.tts import _mlx
from sound_tool.tts.models import EXTRA_PINS


def test_a_side_download_is_held_to_its_commit_and_only_while_loading(monkeypatch):
    calls = []
    note = lambda repo_id, *args, **kw: calls.append((repo_id, kw.get("revision")))
    hub = SimpleNamespace(snapshot_download=note, hf_hub_download=note)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    repo, commit = next(iter(EXTRA_PINS.items()))

    with pytest.raises(RuntimeError), _mlx._extras_pinned():
        hub.snapshot_download(repo_id=repo)
        hub.hf_hub_download(repo_id=repo, filename="model.safetensors")
        hub.snapshot_download("someone/else", revision="abc")
        raise RuntimeError
    assert calls == [(repo, commit), (repo, commit), ("someone/else", "abc")]
    assert hub.snapshot_download is note and hub.hf_hub_download is note
