# IGRIS PyRoki Core Cleanup Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Remove superseded PyRoki simulation, visualization, video, and benchmark surfaces while preserving live object-centric grasp, VR preparation, and real-robot preparation.

**Architecture:** Treat the supported console scripts and importable modules as an explicit surface. First add a failing source-tree contract, then remove obsolete CLIs and modules in dependency order, moving the shared Viser port helper before deleting its former owner. Preserve the GMR trajectory loader only because the virtual VR bridge consumes it; preserve realtime metrics because the VR session consumes them.

**Tech Stack:** Python 3.13, setuptools `pyproject.toml`, PyRoki/JAX, Viser, pytest

**Spec:** `docs/superpowers/specs/2026-09-04-igris-pyroki-core-cleanup-design.md`

## Global Constraints

- Keep package version `0.4.0`.
- Do not build or publish a wheel.
- Do not push or merge the feature branch.
- Preserve `igris-live-grasp-viser`, VR neutral/ZMQ/virtual bridge, and real-robot preflight/Viser paths.
- Preserve the rule that simulation and read-only preview do not implicitly construct a real LowCmd publisher.
- Do not modify or add `.codex/`.
- Show the cleaned source tree and verification results before any later push.

---

### Task 1: Lock the supported source and CLI surface

**Files:**
- Create: `igris/igris_pyroki/tests/test_core_surface.py`
- Inspect: `igris/igris_pyroki/pyproject.toml`

**Interfaces:**
- Consumes: the current setuptools script table and source tree.
- Produces: `EXPECTED_SCRIPTS` and `REMOVED_MODULES`, the cleanup acceptance contract used by all later tasks.

- [ ] **Step 1: Write the failing surface contract**

```python
from __future__ import annotations

import importlib.util
from pathlib import Path
import tomllib


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SCRIPTS = {
    "igris-live-grasp-viser",
    "igris-real-preflight",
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
    assert project["project"]["version"] == "0.4.0"
    assert "sim" not in project["project"].get("optional-dependencies", {})
    assert project["project"]["optional-dependencies"]["dev"] == ["pytest>=8"]


def test_removed_modules_are_not_importable() -> None:
    for module in REMOVED_MODULES:
        assert importlib.util.find_spec(module) is None, module
```

- [ ] **Step 2: Run the contract and confirm the current tree fails it**

Run: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_core_surface.py`

Expected: FAIL because obsolete scripts, the `sim` extra, and removed modules still exist.

- [ ] **Step 3: Commit only the failing contract**

```bash
git add igris/igris_pyroki/tests/test_core_surface.py
git commit -m "test(igris): define supported PyRoki core surface"
```

### Task 2: Move the shared Viser port helper and remove duplicate viewers

**Files:**
- Modify: `igris/igris_pyroki/src/igris_pyroki/gui/_viser_compat.py`
- Modify: `igris/igris_pyroki/src/igris_pyroki/gui/real_robot.py`
- Modify: `igris/igris_pyroki/src/igris_pyroki/gui/vr_neutral.py`
- Modify: `igris/igris_pyroki/src/igris_pyroki/gui/__init__.py`
- Modify: `igris/igris_pyroki/tests/test_viser_compat.py`
- Modify: `igris/igris_pyroki/tests/test_gui_contract.py`
- Delete: `igris/igris_pyroki/src/igris_pyroki/gui/gmr_replay.py`
- Delete: `igris/igris_pyroki/src/igris_pyroki/gui/object_teleop.py`
- Delete: `igris/igris_pyroki/src/igris_pyroki/gui/realtime_benchmark.py`
- Delete: `igris/igris_pyroki/src/igris_pyroki/gui/viser_app.py`
- Delete: `igris/igris_pyroki/src/igris_pyroki/gui/waist_assist.py`
- Delete: `igris/igris_pyroki/tests/test_realtime_viewer.py`

**Interfaces:**
- Consumes: Viser port values accepted by retained `RealRobotViewer` and `VRNeutralViewer`.
- Produces: `resolve_viser_port(value: int) -> int` in `gui._viser_compat`; `gui.__all__` containing only `LiveGraspTeleopViewer`, `ViserLiveGraspSource`, `RealRobotViewer`, and `VRNeutralViewer`.

- [ ] **Step 1: Add failing helper tests**

Append to `tests/test_viser_compat.py`:

```python
def test_resolve_viser_port_rejects_out_of_range_values() -> None:
    from igris_pyroki.gui._viser_compat import resolve_viser_port

    for value in (-1, 65536):
        with pytest.raises(ValueError, match="port"):
            resolve_viser_port(value)


def test_resolve_viser_port_preserves_explicit_port() -> None:
    from igris_pyroki.gui._viser_compat import resolve_viser_port

    assert resolve_viser_port(8090) == 8090
```

- [ ] **Step 2: Run the helper tests and confirm the import fails**

Run: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_viser_compat.py`

Expected: FAIL because `resolve_viser_port` does not exist.

- [ ] **Step 3: Implement the shared helper**

Add to `gui/_viser_compat.py`:

```python
import socket


def resolve_viser_port(value: int) -> int:
    port = int(value)
    if port == 0:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind(("127.0.0.1", 0))
            port = int(probe.getsockname()[1])
    if not 1 <= port <= 65535:
        raise ValueError("port must be between 0 and 65535")
    return port
```

Replace retained imports of `igris_pyroki.gui.gmr_replay._port` with:

```python
from igris_pyroki.gui._viser_compat import resolve_viser_port
```

and replace `_port(port)` calls with `resolve_viser_port(port)`.

- [ ] **Step 4: Remove deleted-viewer assertions from the mixed GUI test**

Keep only live-grasp, VR-neutral, real-robot, and Viser compatibility tests in
`test_gui_contract.py`. Delete test methods whose only subject is
`BimanualIKViewer`, `WaistAssistedIKViewer`, `ObjectCentricIKViewer`,
`GmrReplayViewer`, or `RealtimeBenchmarkViewer`.

- [ ] **Step 5: Delete duplicate viewer modules and prune GUI exports**

```bash
git rm \
  igris/igris_pyroki/src/igris_pyroki/gui/gmr_replay.py \
  igris/igris_pyroki/src/igris_pyroki/gui/object_teleop.py \
  igris/igris_pyroki/src/igris_pyroki/gui/realtime_benchmark.py \
  igris/igris_pyroki/src/igris_pyroki/gui/viser_app.py \
  igris/igris_pyroki/src/igris_pyroki/gui/waist_assist.py \
  igris/igris_pyroki/tests/test_realtime_viewer.py
```

Set `gui/__init__.py` to:

```python
"""Supported Viser applications for live, VR, and real-robot workflows."""

from igris_pyroki.gui.live_grasp import LiveGraspTeleopViewer, ViserLiveGraspSource
from igris_pyroki.gui.real_robot import RealRobotViewer
from igris_pyroki.gui.vr_neutral import VRNeutralViewer

__all__ = [
    "LiveGraspTeleopViewer",
    "ViserLiveGraspSource",
    "RealRobotViewer",
    "VRNeutralViewer",
]
```

- [ ] **Step 6: Run the retained GUI tests**

Run outside the socket-restricted sandbox:
`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_viser_compat.py tests/test_gui_contract.py tests/test_vr_neutral_gui.py tests/test_real_robot_gui.py`

Expected: PASS; no import references a deleted viewer.

- [ ] **Step 7: Commit the viewer cleanup**

```bash
git add igris/igris_pyroki/src/igris_pyroki/gui igris/igris_pyroki/tests
git commit -m "refactor(igris): keep only supported Viser workflows"
```

### Task 3: Remove obsolete CLI entry points and direct GMR tools

**Files:**
- Modify: `igris/igris_pyroki/pyproject.toml`
- Modify: `igris/igris_pyroki/src/igris_pyroki/cli.py`
- Modify: `igris/igris_pyroki/src/igris_pyroki/gmr.py`
- Modify: `igris/igris_pyroki/src/igris_pyroki/__init__.py`
- Modify: `igris/igris_pyroki/tests/test_gmr_trajectory.py`
- Modify: `igris/igris_pyroki/tests/test_public_api.py`
- Modify: `igris/igris_pyroki/tests/test_examples.py`
- Delete: `igris/igris_pyroki/tests/test_installed_wheel.py`
- Delete: `igris/igris_pyroki/examples/replay_gmr_mujoco.py`
- Delete: `igris/igris_pyroki/examples/replay_gmr_viser.py`
- Delete: `igris/igris_pyroki/examples/viser_bimanual.py`

**Interfaces:**
- Consumes: `GmrTrajectory` for `vr_virtual_bridge()`.
- Produces: exactly five supported console functions: `live_grasp_viser`, `vr_virtual_bridge`, `vr_neutral_viser`, `real_robot_preflight`, and `real_robot_viser`; keeps top-level `GmrTrajectory` but removes `GmrUpperBodyReplay`.

- [ ] **Step 1: Prune the setuptools script table**

Set `[project.scripts]` to:

```toml
[project.scripts]
igris-live-grasp-viser = "igris_pyroki.cli:live_grasp_viser"
igris-real-preflight = "igris_pyroki.cli:real_robot_preflight"
igris-real-viser = "igris_pyroki.cli:real_robot_viser"
igris-vr-neutral-viser = "igris_pyroki.cli:vr_neutral_viser"
igris-vr-virtual-bridge = "igris_pyroki.cli:vr_virtual_bridge"
```

- [ ] **Step 2: Delete obsolete CLI function blocks**

Delete these complete functions from `cli.py`:

```text
object_teleop_viser
waist_assisted_viser
vr_realtime_benchmark
gmr_viser
gmr_mujoco
gmr_video
gmr_comparison_video
gmr_reference_video
```

Do not change argument or transport behavior in the five retained functions.

- [ ] **Step 3: Narrow the GMR module to the loader used by VR**

Delete `GmrUpperBodyReplay` from `gmr.py`, its `TYPE_CHECKING` import, `__all__`
entry, and lazy `__getattr__` branch in top-level `__init__.py`. Retain
`GmrTrajectory`, including pickle validation, `configuration`, `root_pose`, and
`frame_count`.

Update `test_gmr_trajectory.py` to retain loader/shape/root/configuration tests
and delete replay-solver tests. Update `test_public_api.py` so it expects
`GmrTrajectory` but not `GmrUpperBodyReplay`.

- [ ] **Step 4: Remove obsolete examples and narrow example tests**

```bash
git rm \
  igris/igris_pyroki/examples/replay_gmr_mujoco.py \
  igris/igris_pyroki/examples/replay_gmr_viser.py \
  igris/igris_pyroki/examples/viser_bimanual.py
```

Keep `examples/solve_absolute.py` and `examples/solve_delta.py`; make
`test_examples.py` assert that only those two Python examples remain.
Delete `tests/test_installed_wheel.py` and remove `build>=1.2` from the `dev`
extra, leaving `dev = ["pytest>=8"]`. Editable setuptools installation remains
supported; only the project-specific wheel-content test and build helper are
removed.

- [ ] **Step 5: Run CLI, public API, GMR loader, and virtual bridge tests**

Run:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q \
  tests/test_core_surface.py \
  tests/test_gmr_trajectory.py \
  tests/test_public_api.py \
  tests/test_examples.py \
  tests/test_virtual_tracker_bridge.py \
  tests/test_vr_neutral_cli.py \
  tests/test_real_robot_preflight_cli.py
```

Expected: the source contract still fails only for `sim` and the realtime
benchmark/source modules, which Task 4 removes; all other selected tests pass.

- [ ] **Step 6: Commit the supported CLI surface**

```bash
git add igris/igris_pyroki
git commit -m "refactor(igris): narrow PyRoki command surface"
```

### Task 4: Remove MuJoCo/video and realtime benchmark implementations

**Files:**
- Modify: `igris/igris_pyroki/pyproject.toml`
- Modify: `igris/igris_pyroki/src/igris_pyroki/realtime/__init__.py`
- Modify: `igris/igris_pyroki/src/igris_pyroki/realtime/virtual_bridge.py`
- Modify: `igris/igris_pyroki/src/igris_pyroki/waist_assist.py`
- Delete: `igris/igris_pyroki/src/igris_pyroki/sim/__init__.py`
- Delete: `igris/igris_pyroki/src/igris_pyroki/sim/gmr_replay.py`
- Delete: `igris/igris_pyroki/src/igris_pyroki/sim/mujoco_model.py`
- Delete: `igris/igris_pyroki/src/igris_pyroki/sim/video.py`
- Delete: `igris/igris_pyroki/src/igris_pyroki/realtime/benchmark.py`
- Delete: `igris/igris_pyroki/src/igris_pyroki/realtime/source.py`
- Delete: `igris/igris_pyroki/tests/test_gmr_mujoco_replay.py`
- Delete: `igris/igris_pyroki/tests/test_gmr_video.py`
- Delete: `igris/igris_pyroki/tests/test_mujoco_model.py`
- Delete: `igris/igris_pyroki/tests/test_realtime_benchmark.py`
- Delete: `igris/igris_pyroki/tests/test_realtime_source.py`

**Interfaces:**
- Consumes: retained realtime metrics, session, target generator, VR transport,
  virtual bridge, and the core `_rigid.slerp_wxyz` helper.
- Produces: no importable `igris_pyroki.sim`,
  `igris_pyroki.realtime.benchmark`, or `igris_pyroki.realtime.source`;
  retained realtime exports omit `BenchmarkConfig`, `GmrTrackerSource`,
  `impair_sample`, `run_gmr_realtime_benchmark`, and `slerp_wxyz`.

- [ ] **Step 1: Remove the optional MuJoCo dependency**

Delete this line from `[project.optional-dependencies]`:

```toml
sim = ["mujoco>=3,<4"]
```

- [ ] **Step 2: Reuse the core quaternion SLERP before deleting replay source**

Change both retained consumers:

```python
# waist_assist.py and realtime/virtual_bridge.py
from igris_pyroki._rigid import slerp_wxyz
```

Remove their imports from `igris_pyroki.realtime.source`. `_rigid.slerp_wxyz`
has the same `(start_wxyz, end_wxyz, fraction) -> np.ndarray` contract already
used by grasp alignment.

- [ ] **Step 3: Delete simulation and benchmark files**

```bash
git rm \
  igris/igris_pyroki/src/igris_pyroki/sim/__init__.py \
  igris/igris_pyroki/src/igris_pyroki/sim/gmr_replay.py \
  igris/igris_pyroki/src/igris_pyroki/sim/mujoco_model.py \
  igris/igris_pyroki/src/igris_pyroki/sim/video.py \
  igris/igris_pyroki/src/igris_pyroki/realtime/benchmark.py \
  igris/igris_pyroki/src/igris_pyroki/realtime/source.py \
  igris/igris_pyroki/tests/test_gmr_mujoco_replay.py \
  igris/igris_pyroki/tests/test_gmr_video.py \
  igris/igris_pyroki/tests/test_mujoco_model.py \
  igris/igris_pyroki/tests/test_realtime_benchmark.py \
  igris/igris_pyroki/tests/test_realtime_source.py
```

- [ ] **Step 4: Prune realtime exports without removing shared metrics**

Remove imports and `__all__` entries for:

```text
BenchmarkConfig
GmrTrackerSource
impair_sample
run_gmr_realtime_benchmark
slerp_wxyz
```

Keep `RealtimeMetricsSnapshot`, because `realtime.session` and its tests consume
the metrics implementation.

- [ ] **Step 5: Run the source-surface and retained realtime tests**

Run:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q \
  tests/test_core_surface.py \
  tests/test_realtime_mailbox.py \
  tests/test_realtime_session.py \
  tests/test_streaming_target_generator.py \
  tests/test_virtual_tracker_bridge.py \
  tests/test_tracker_packet.py \
  tests/test_zmq_transport.py
```

Expected: PASS, including both tests in `test_core_surface.py`.

- [ ] **Step 6: Commit simulation and benchmark removal**

```bash
git add igris/igris_pyroki
git commit -m "refactor(igris): remove obsolete replay and benchmark tools"
```

### Task 5: Rewrite README around the three supported workflows

**Files:**
- Modify: `igris/igris_pyroki/README.md`

**Interfaces:**
- Consumes: five retained CLI commands and preserved Python APIs.
- Produces: one development README with no command or module reference removed
by Tasks 2-4.

- [ ] **Step 1: Remove obsolete documentation sections**

Delete these sections and their commands:

```text
GMR trajectory replay and direct Viser/MuJoCo playback
Standalone Viser ghost
VR realtime benchmark and realtime overlay
Optional MuJoCo model
```

- [ ] **Step 2: Keep and tighten the supported workflow sections**

The README must retain, in this order:

```text
installation for editable development
core Python IK API
RCV bilateral friction-clamp grasp lock
VR neutral-delta read-only preview and virtual bridge
real-robot Viser, preflight, ownership, and safety boundary
current exclusions
```

Replace any `pip install -e '.[sim]'` instruction with only:

```bash
python -m pip install -e .
```

Keep explicit text that `igris-live-grasp-viser` creates no robot transport,
DDS publisher, or LowCmd streamer.

- [ ] **Step 3: Search the documentation for removed names**

Run:

```bash
rg -n "igris-(waist-assisted|object-teleop|gmr-|vr-realtime)|igris_pyroki\.sim|MuJoCo model|Standalone Viser" \
  igris/igris_pyroki/README.md
```

Expected: no matches.

- [ ] **Step 4: Commit the focused README**

```bash
git add igris/igris_pyroki/README.md
git commit -m "docs(igris): focus README on supported workflows"
```

### Task 6: Complete source-tree regression and live Viser smoke test

**Files:**
- Modify only if a stale reference is found: files reported by the searches or
  tests below.

**Interfaces:**
- Consumes: the cleaned source tree from Tasks 1-5.
- Produces: evidence that live grasp, VR preparation, and mocked real-robot
  preparation still work and deleted surfaces do not remain.

- [ ] **Step 1: Search all tracked sources for deleted names**

Run:

```bash
rg -n "BimanualIKViewer|WaistAssistedIKViewer|ObjectCentricIKViewer|GmrReplayViewer|RealtimeBenchmarkViewer|FixedPelvisGmrSimulator|run_gmr_realtime_benchmark|igris_pyroki\.sim" \
  igris/igris_pyroki/src igris/igris_pyroki/tests igris/igris_pyroki/examples igris/igris_pyroki/README.md
```

Expected: no matches.

- [ ] **Step 2: Run core IK and live grasp tests in a fresh process**

Run:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q \
  tests/test_assets.py tests/test_configuration.py tests/test_joint_map.py \
  tests/test_solver.py tests/test_delta_solver.py tests/test_upper_body_solver.py \
  tests/test_waist_assist.py tests/test_workspace.py tests/test_palm_contact.py \
  tests/test_grasp_approach.py tests/test_grasp_alignment.py \
  tests/test_object_pose.py tests/test_object_control.py \
  tests/test_object_teleop_profiles.py tests/test_live_grasp.py \
  tests/test_live_grasp_profiles.py tests/test_public_api.py
```

Expected: PASS.

- [ ] **Step 3: Run VR preparation tests in a fresh process**

Run:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q \
  tests/test_realtime_fixed_waist.py tests/test_realtime_mailbox.py \
  tests/test_realtime_session.py \
  tests/test_realtime_upper_body_solver.py tests/test_streaming_target_generator.py \
  tests/test_tracker_neutral.py tests/test_tracker_packet.py \
  tests/test_tracker_transforms.py tests/test_virtual_tracker_bridge.py \
  tests/test_vr_neutral_cli.py tests/test_vr_neutral_gui.py \
  tests/test_vr_object_fusion.py tests/test_vr_replay_campaign.py \
  tests/test_vr_teleop_log.py tests/test_vr_teleop_session.py \
  tests/test_zmq_transport.py
```

Expected: PASS.

- [ ] **Step 4: Run mocked real-robot safety tests in a fresh process**

Run:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q \
  tests/test_bimanual_experiment_dry_run.py tests/test_experiment_log.py \
  tests/test_fault_telemetry.py tests/test_real_robot_gui.py \
  tests/test_real_robot_preflight_cli.py tests/test_robot_command.py \
  tests/test_robot_home.py tests/test_robot_motion.py tests/test_robot_preflight.py \
  tests/test_robot_session.py tests/test_robot_trajectory.py \
  tests/test_robot_trajectory_executor.py tests/test_robot_trajectory_planner.py \
  tests/test_robot_types.py tests/test_sdk_transport.py
```

Expected: PASS without connecting to or publishing commands to a real robot.

- [ ] **Step 5: Run syntax and diff checks**

Run:

```bash
python -m compileall -q src tests examples
git diff --check
```

Expected: both commands exit 0.

- [ ] **Step 6: Restart the DDS-free live Viser**

Stop the existing development server with `Ctrl-C`, then run:

```bash
igris-live-grasp-viser --port 8090 --no-browser
```

Expected terminal evidence:

```text
Warming up live grasp-lock IK...
Viser: http://localhost:8090
```

Keep the verified server running for user inspection.

- [ ] **Step 7: Commit any final stale-reference fixes**

If Step 1-5 required tracked fixes, commit exactly those fixes:

```bash
git add igris/igris_pyroki
git commit -m "fix(igris): remove stale cleanup references"
```

If no tracked fixes were required, do not create an empty commit.

- [ ] **Step 8: Report without pushing**

Report deleted commands/modules, preserved workflows, test counts, the live
Viser URL, local commit hashes, and that `.codex/` remains untouched. Do not run
`git push`.
