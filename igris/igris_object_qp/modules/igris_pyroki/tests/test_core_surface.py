from __future__ import annotations

import importlib.util
from pathlib import Path
import tomllib


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SCRIPTS = {
    "igris-box-skills-viser",
    "igris-collision-editor-viser",
    "igris-live-grasp-viser",
    "igris-real-preflight",
    "igris-real-palm-align-viser",
    "igris-real-viser",
    "igris-vr-neutral-viser",
    "igris-vr-virtual-bridge",
}
REMOVED_MODULES = (
    "igris_pyroki.gui.gmr_replay",
    "igris_pyroki.gui.object_teleop",
    "igris_pyroki.gui.realtime_benchmark",
    "igris_pyroki.gui.viser_app",
    "igris_pyroki.gui.waist_assist",
    "igris_pyroki.realtime.benchmark",
    "igris_pyroki.realtime.source",
    "igris_pyroki.sim",
)


def test_console_script_surface_is_intentional() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert set(project["project"]["scripts"]) == EXPECTED_SCRIPTS
    assert project["project"]["version"] == "0.5.1"
    assert "sim" not in project["project"].get("optional-dependencies", {})
    assert project["project"]["optional-dependencies"]["dev"] == ["pytest>=8"]


def test_removed_modules_are_not_importable() -> None:
    for module in REMOVED_MODULES:
        assert importlib.util.find_spec(module) is None, module
