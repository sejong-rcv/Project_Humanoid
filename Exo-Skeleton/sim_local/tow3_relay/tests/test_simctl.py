import os
from pathlib import Path
import subprocess

import pytest
import yaml

from tow3_relay.config import RelayMode, SimulatorRole
from tow3_relay.runtime_files import RuntimeFiles
from tow3_relay.simctl import build_parser, main


class RecordingImageManager:
    def __init__(self):
        self.ensure_calls = 0

    def ensure_loaded(self):
        self.ensure_calls += 1


def test_hardware_relay_uses_runtime_without_simulator_or_mode_change(config_path):
    stack = RecordingStack(kinds={SimulatorRole.VALIDATION: "validation-sdk-runtime"})
    result = main(["--config", str(config_path), "relay", "relay",
                   "--hardware-target", "--tow3-ip", "192.168.99.25"],
                  stack_factory=lambda config, root: stack, preflight_fn=_preflight)
    assert result == 7
    assert ("container_kind", SimulatorRole.TARGET) not in stack.calls
    assert all(call[0] not in ("start", "bringup", "set_mode") for call in stack.calls)
    assert stack.calls[-1][0] == "run_worker"


class RecordingStack:
    def __init__(self, kinds=None, images=None):
        self.calls = []
        self.kinds = dict(kinds or {})
        self.images = dict(images or {})

    def start(self, role, runtime_files):
        self.calls.append(("start", role, runtime_files))

    def bringup(self, role):
        self.calls.append(("bringup", role))

    def set_mode(self, role, mode):
        self.calls.append(("set_mode", role, mode))

    def wait_bringup(self, role, timeout):
        self.calls.append(("wait_bringup", role, timeout))

    def wait_relay_active(self, timeout):
        self.calls.append(("wait_relay_active", timeout))

    def wait_mujoco_gui_exit(self):
        self.calls.append(("wait_mujoco_gui_exit",))

    def stop(self, role):
        self.calls.append(("stop", role))

    def container_kind(self, role):
        self.calls.append(("container_kind", role))
        return self.kinds.get(role)

    def container_image(self, role):
        self.calls.append(("container_image", role))
        return self.images.get(role)

    def start_validation_runtime(self):
        self.calls.append(("start_validation_runtime",))

    def start_pyroki_worker(self):
        self.calls.append(("start_pyroki_worker",))

    def wait_pyroki_ready(self, timeout):
        self.calls.append(("wait_pyroki_ready", timeout))

    def run_worker(self, mode, tow3_ip, worker_config=None):
        self.calls.append(("run_worker", mode, tow3_ip, worker_config))
        return type("Result", (), {"returncode": 7})()


def test_top_level_wrapper_uses_sibling_relay_yaml_by_default(tmp_path):
    fake_python = tmp_path / "python3"
    fake_python.write_text(
        "#!/bin/sh\nprintf '%s\\n' \"$@\"\n",
        encoding="utf-8",
    )
    fake_python.chmod(0o755)
    wrapper = Path(__file__).resolve().parents[2] / "simctl"
    env = os.environ.copy()
    env["PATH"] = f"{tmp_path}:{env['PATH']}"

    result = subprocess.run(
        [str(wrapper), "load"],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )

    assert result.returncode == 0
    assert result.stdout.splitlines() == [
        "-m",
        "tow3_relay.simctl",
        "--config",
        str(wrapper.parent / "relay.yaml"),
        "load",
    ]


def _runtime_files(config, role, interface, *, runtime_root, baseline_robot):
    return RuntimeFiles(runtime_root / "robot.yaml", runtime_root / "cyclone.xml",
                        runtime_root / "resolved.yaml", runtime_root / "logs")


def test_load_dispatches_only_to_image_manager(config_path):
    image = RecordingImageManager()

    result = main(["--config", str(config_path), "load"],
                  image_manager_factory=lambda config: image,
                  stack_factory=lambda config, root: None)

    assert result == 0
    assert image.ensure_calls == 1


def test_up_generates_auto_runtime_then_starts_and_brings_up_selected_role(config_path, tmp_path):
    image = RecordingImageManager()
    stack = RecordingStack()
    observed = []

    def prepare(config, role, interface, **kwargs):
        observed.append((role, interface, kwargs["runtime_root"], kwargs["baseline_robot"]))
        return _runtime_files(config, role, interface, **kwargs)

    result = main(["--config", str(config_path), "up", "target"],
                  image_manager_factory=lambda config: image,
                  stack_factory=lambda config, root: stack,
                  prepare_runtime_files_fn=prepare)

    assert result == 0
    assert image.ensure_calls == 1
    assert observed == [(SimulatorRole.TARGET, "auto", config_path.parent / ".runtime" / "target",
                        config_path.parent / "robot.yaml")]
    assert [call[:2] for call in stack.calls] == [("start", SimulatorRole.TARGET),
                                                    ("bringup", SimulatorRole.TARGET)]


def test_target_up_with_tow3_ip_pins_runtime_to_route_interface(config_path):
    image = RecordingImageManager()
    stack = RecordingStack()
    observed = []

    def prepare(config, role, interface, **kwargs):
        observed.append((role, interface))
        return _runtime_files(config, role, interface, **kwargs)

    result = main(
        ["--config", str(config_path), "up", "target", "--tow3-ip", "192.168.99.25"],
        image_manager_factory=lambda config: image,
        stack_factory=lambda config, root: stack,
        prepare_runtime_files_fn=prepare,
        preflight_fn=_preflight,
    )

    assert result == 0
    assert observed == [(SimulatorRole.TARGET, "enx-test")]


def test_down_dispatches_only_selected_role(config_path):
    stack = RecordingStack()

    result = main(["--config", str(config_path), "--interface", "eth9", "down", "validation"],
                  image_manager_factory=lambda config: RecordingImageManager(),
                  stack_factory=lambda config, root: stack)

    assert result == 0
    assert stack.calls == [("stop", SimulatorRole.VALIDATION)]


def test_mode_dispatches_target_low_walk_to_stack(config_path):
    stack = RecordingStack()

    result = main(["--config", str(config_path), "mode", "target", "low-walk"],
                  image_manager_factory=lambda config: RecordingImageManager(),
                  stack_factory=lambda config, root: stack)

    assert result == 0
    assert stack.calls == [("set_mode", SimulatorRole.TARGET, "low-walk")]


def test_wait_dispatches_simulator_and_relay_readiness(config_path):
    stack = RecordingStack()

    assert main(["--config", str(config_path), "wait", "target"],
                image_manager_factory=lambda config: RecordingImageManager(),
                stack_factory=lambda config, root: stack) == 0
    assert main(["--config", str(config_path), "wait", "relay"],
                image_manager_factory=lambda config: RecordingImageManager(),
                stack_factory=lambda config, root: stack) == 0

    assert stack.calls == [
        ("wait_bringup", SimulatorRole.TARGET, 45.0),
        ("wait_relay_active", 300.0),
    ]


def test_wait_pyroki_uses_container_marker_and_unix_socket(config_path):
    stack = RecordingStack()

    result = main(
        ["--config", str(config_path), "wait", "pyroki"],
        stack_factory=lambda config, root: stack,
    )

    assert result == 0
    assert stack.calls == [("wait_pyroki_ready", 45.0)]


def test_watch_gui_waits_for_target_mujoco_viewer_exit(config_path):
    stack = RecordingStack()

    result = main(
        ["--config", str(config_path), "watch-gui"],
        image_manager_factory=lambda config: RecordingImageManager(),
        stack_factory=lambda config, root: stack,
    )

    assert result == 0
    assert stack.calls == [("wait_mujoco_gui_exit",)]


def test_parser_accepts_container_lifecycle_commands_and_rejects_host_worker():
    parser = build_parser()

    runtime_up = parser.parse_args([
        "--config", "relay.yaml", "runtime-up", "--tow3-ip", "192.168.99.25",
    ])
    pyroki_up = parser.parse_args(["--config", "relay.yaml", "pyroki-up"])

    assert (runtime_up.command, runtime_up.tow3_ip) == ("runtime-up", "192.168.99.25")
    assert pyroki_up.command == "pyroki-up"
    with pytest.raises(SystemExit):
        parser.parse_args(["--config", "relay.yaml", "pyroki-worker"])


def _preflight(config_path, tow3_ip):
    from tow3_relay.config import load_config
    return load_config(config_path), object(), "enx-test"


def test_runtime_up_runs_preflight_prepares_runtime_and_replaces_validation_container(
    config_path, tmp_path,
):
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    checkout = tmp_path / "igris_pyroki"
    (checkout / "src" / "igris_pyroki").mkdir(parents=True)
    data["pyroki"]["checkout"] = str(checkout)
    config_path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    stack = RecordingStack()
    observed = []

    def prepare(config, role, interface, **kwargs):
        observed.append((role, interface, kwargs["runtime_root"], kwargs["baseline_robot"]))
        return _runtime_files(config, role, interface, **kwargs)

    result = main([
        "--config", str(config_path), "runtime-up", "--tow3-ip", "192.168.99.25",
    ], stack_factory=lambda config, root: stack, prepare_runtime_files_fn=prepare,
       preflight_fn=_preflight)

    assert result == 0
    assert observed == [(
        SimulatorRole.VALIDATION, "enx-test", config_path.parent / ".runtime" / "validation",
        config_path.parent / "robot.yaml",
    )]
    assert stack.calls == [
        ("stop", SimulatorRole.VALIDATION),
        ("start_validation_runtime",),
    ]


def test_runtime_up_rejects_missing_pyroki_source_before_docker_mutation(config_path, tmp_path):
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    data["pyroki"]["checkout"] = str(tmp_path / "missing-pyroki-checkout")
    config_path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    stack = RecordingStack()

    with pytest.raises(FileNotFoundError, match="Igris_pyroki source package not found"):
        main(
            ["--config", str(config_path), "runtime-up", "--tow3-ip", "192.168.99.25"],
            stack_factory=lambda config, root: stack,
            prepare_runtime_files_fn=_runtime_files,
            preflight_fn=_preflight,
        )

    assert stack.calls == []


def test_pyroki_up_requires_runtime_and_starts_internal_worker(config_path, tmp_path):
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    checkout = tmp_path / "igris_pyroki"
    (checkout / "src" / "igris_pyroki").mkdir(parents=True)
    data["pyroki"]["checkout"] = str(checkout)
    config_path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    stack = RecordingStack(
        {SimulatorRole.VALIDATION: "validation-sdk-runtime"},
        {SimulatorRole.VALIDATION: "igris-c-pyroki-dev:0.1"},
    )

    result = main(
        ["--config", str(config_path), "pyroki-up"],
        stack_factory=lambda config, root: stack,
    )

    assert result == 0
    assert stack.calls == [
        ("container_kind", SimulatorRole.VALIDATION),
        ("container_image", SimulatorRole.VALIDATION),
        ("start_pyroki_worker",),
    ]


def test_pyroki_up_rejects_runtime_container_with_wrong_image(config_path, tmp_path):
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    checkout = tmp_path / "igris_pyroki"
    (checkout / "src" / "igris_pyroki").mkdir(parents=True)
    data["pyroki"]["checkout"] = str(checkout)
    config_path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    stack = RecordingStack(
        {SimulatorRole.VALIDATION: "validation-sdk-runtime"},
        {SimulatorRole.VALIDATION: "igris-c-vanilla:2.1.0post1"},
    )

    with pytest.raises(RuntimeError, match="derived runtime image"):
        main(["--config", str(config_path), "pyroki-up"],
             stack_factory=lambda config, root: stack)

    assert stack.calls == [
        ("container_kind", SimulatorRole.VALIDATION),
        ("container_image", SimulatorRole.VALIDATION),
    ]


def test_dual_sim_relay_requires_both_running_then_executes_worker(config_path):
    stack = RecordingStack({
        SimulatorRole.VALIDATION: "validation-simulator",
        SimulatorRole.TARGET: "target-simulator",
    })

    result = main([
        "--config", str(config_path), "relay", "dual-sim", "--tow3-ip", "192.168.99.30",
    ], image_manager_factory=lambda config: RecordingImageManager(),
       stack_factory=lambda config, root: stack, preflight_fn=_preflight)

    assert result == 7
    assert stack.calls == [
        ("container_kind", SimulatorRole.VALIDATION),
        ("container_kind", SimulatorRole.TARGET),
        ("run_worker", RelayMode.DUAL_SIM, "192.168.99.30",
         "/workspace/sim_local/.runtime/validation/relay-worker.yaml"),
    ]


def test_relay_copies_exact_selected_nondefault_config_for_worker(config_path):
    selected = config_path.with_name("selected-endpoints.yaml")
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    data["tow3"]["namespace"] = "igris_c_SELECTED_SOURCE"
    selected_contents = yaml.safe_dump(data, sort_keys=False)
    selected.write_text(selected_contents, encoding="utf-8")
    stack = RecordingStack({
        SimulatorRole.VALIDATION: "validation-simulator",
        SimulatorRole.TARGET: "target-simulator",
    })

    result = main([
        "--config", str(selected), "relay", "dual-sim", "--tow3-ip", "192.168.99.30",
    ], image_manager_factory=lambda config: RecordingImageManager(),
       stack_factory=lambda config, root: stack, preflight_fn=_preflight)

    worker_copy = selected.parent / ".runtime" / "validation" / "relay-worker.yaml"
    assert result == 7
    assert worker_copy.read_text(encoding="utf-8") == selected_contents
    assert stack.calls[-1] == (
        "run_worker", RelayMode.DUAL_SIM, "192.168.99.30",
        "/workspace/sim_local/.runtime/validation/relay-worker.yaml",
    )


@pytest.mark.parametrize("missing", [SimulatorRole.VALIDATION, SimulatorRole.TARGET])
def test_dual_sim_relay_rejects_missing_required_container(config_path, missing):
    kinds = {
        SimulatorRole.VALIDATION: "validation-simulator",
        SimulatorRole.TARGET: "target-simulator",
    }
    kinds.pop(missing)
    stack = RecordingStack(kinds)

    with pytest.raises(RuntimeError, match="dual-sim.*validation and target"):
        main([
            "--config", str(config_path), "relay", "dual-sim", "--tow3-ip", "192.168.99.30",
        ], image_manager_factory=lambda config: RecordingImageManager(),
           stack_factory=lambda config, root: stack, preflight_fn=_preflight)

    assert not any(call[0] == "run_worker" for call in stack.calls)


def test_dual_sim_rejects_sdk_runtime_left_by_previous_relay(config_path):
    stack = RecordingStack({
        SimulatorRole.VALIDATION: "validation-sdk-runtime",
        SimulatorRole.TARGET: "target-simulator",
    })

    with pytest.raises(RuntimeError, match="dual-sim.*validation and target simulators"):
        main([
            "--config", str(config_path), "relay", "dual-sim", "--tow3-ip", "192.168.99.30",
        ], image_manager_factory=lambda config: RecordingImageManager(),
           stack_factory=lambda config, root: stack, preflight_fn=_preflight)

    assert not any(call[0] == "run_worker" for call in stack.calls)


def test_relay_mode_requires_target_runtime_and_pyroki_readiness(config_path):
    stack = RecordingStack({
        SimulatorRole.TARGET: "target-simulator",
        SimulatorRole.VALIDATION: "validation-sdk-runtime",
    })

    result = main([
        "--config", str(config_path), "relay", "relay", "--tow3-ip", "192.168.99.30",
    ], image_manager_factory=lambda config: RecordingImageManager(),
       stack_factory=lambda config, root: stack, prepare_runtime_files_fn=_runtime_files,
       preflight_fn=_preflight)

    assert result == 7
    assert stack.calls == [
        ("container_kind", SimulatorRole.TARGET),
        ("container_kind", SimulatorRole.VALIDATION),
        ("wait_pyroki_ready", 45.0),
        ("run_worker", RelayMode.RELAY, "192.168.99.30",
         "/workspace/sim_local/.runtime/validation/relay-worker.yaml"),
    ]


def test_relay_mode_rejects_missing_target_without_starting_runtime(config_path):
    stack = RecordingStack()

    with pytest.raises(RuntimeError, match="relay.*target"):
        main([
            "--config", str(config_path), "relay", "relay", "--tow3-ip", "192.168.99.30",
        ], image_manager_factory=lambda config: RecordingImageManager(),
           stack_factory=lambda config, root: stack, preflight_fn=_preflight)

    assert stack.calls == [("container_kind", SimulatorRole.TARGET)]


def test_relay_mode_rejects_running_target_with_wrong_kind(config_path):
    stack = RecordingStack({SimulatorRole.TARGET: "validation-sdk-runtime"})

    with pytest.raises(RuntimeError, match="relay.*target simulator"):
        main([
            "--config", str(config_path), "relay", "relay", "--tow3-ip", "192.168.99.30",
        ], image_manager_factory=lambda config: RecordingImageManager(),
           stack_factory=lambda config, root: stack, preflight_fn=_preflight)

    assert stack.calls == [("container_kind", SimulatorRole.TARGET)]
