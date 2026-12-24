"""The fixture's recipes render what they rendered when RENDERER_VERSION was last
raised. A change to the samples without a raise would leave every project's
manifest vouching for sounds the tool no longer makes.

After a change that is meant: raise `RENDERER_VERSION` in build.py, then

    uv run python tests/test_golden.py
"""
import json
from pathlib import Path

import numpy as np

from sound_tool.build import RENDERER_VERSION
from sound_tool.config import load_config
from sound_tool.recipe import load_recipe, render_variant
from sound_tool.sources import Registry

ROOT = Path(__file__).parent / "fixtures" / "project"
GOLDEN = Path(__file__).parent / "golden.json"
CUES = ("ui.click", "battle.hit.slash", "battle.impact.fireball")
PARTS = 24


def sketch(x: np.ndarray) -> list[float]:
    """The level of each of 24 stretches, and of its differences, so a change of
    timing, level or tone shows. Rounding hides what differs between machines."""
    return [float(np.sqrt(np.mean(part**2))) for y in (x, np.diff(x)) for part in np.array_split(y, PARTS)]


def current() -> dict:
    config, registry = load_config(ROOT), Registry.load(ROOT)
    out = {}
    for cue in CUES:
        recipe = load_recipe(config, cue)
        for k in range(recipe.variants):
            x = render_variant(recipe, k, registry, config.sample_rate)
            out[f"{cue}#{k}"] = {"samples": len(x), "sketch": sketch(x)}
    return {"renderer": RENDERER_VERSION, "variants": out}


def test_recipes_render_what_they_did():
    golden, now = json.loads(GOLDEN.read_text()), current()
    assert golden["renderer"] == now["renderer"], "RENDERER_VERSION was raised: write golden.json again"
    assert list(golden["variants"]) == list(now["variants"])
    for name, want in golden["variants"].items():
        got = now["variants"][name]
        assert got["samples"] == want["samples"], name
        np.testing.assert_allclose(got["sketch"], want["sketch"], rtol=1e-5, atol=1e-7, err_msg=name)


if __name__ == "__main__":
    GOLDEN.write_text(json.dumps(current(), indent=1) + "\n")
