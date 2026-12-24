"""Projects run this tool with uvx, which reads pyproject.toml and not uv.lock."""

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).parent.parent


def _name(requirement: str) -> str:
    return re.match(r"[A-Za-z0-9._-]+", requirement)[0].lower().replace("_", "-")


def test_every_package_under_the_voices_is_pinned_to_the_locked_version():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    packages = {p["name"]: p for p in tomllib.loads((ROOT / "uv.lock").read_text())["package"]}
    pins = {_name(r): r for r in project["optional-dependencies"]["tts"]}

    def under(names):
        found, queue = set(), list(names)
        while queue:
            name = queue.pop()
            if name not in found:
                found.add(name)
                # Some are only for Windows, or for a Python this tool doesn't run on.
                queue += [
                    d["name"] for d in packages[name].get("dependencies", [])
                    if d.get("marker") not in ("sys_platform == 'win32'", "python_version < '0'")
                ]
        return found

    needed = under(["mlx-audio", "pykakasi"]) - under(_name(r) for r in project["dependencies"])
    assert set(pins) == needed
    for name in needed:
        assert pins[name].split(";")[0].strip() == f"{name}=={packages[name]['version']}"
