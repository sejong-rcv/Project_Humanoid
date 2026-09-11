from dataclasses import replace
from pathlib import Path

import pytest

from tow3_relay.config import SimulatorRole
from tow3_relay.docker_stack import DockerStack, ImageManager
from tow3_relay.runtime_files import RuntimeFiles

from conftest import RecordingRunner


def test_pyroki_runtime_install_does_not_uninstall_debian_numpy():
    recipe = (Path(__file__).resolve().parents[2] / "Dockerfile.pyroki-runtime").read_text(
        encoding="utf-8"
    )

    assert "--ignore-installed" in recipe


def _runtime_files(tmp_path: Path) -> RuntimeFiles:
    robot_yaml = tmp_path / "robot_docker.yaml"
    cyclonedds_xml = tmp_path / "cyclonedds_docker.xml"
    robot_yaml.write_text("robot", encoding="utf-8")
    cyclonedds_xml.write_text("xml", encoding="utf-8")
    return RuntimeFiles(robot_yaml, cyclonedds_xml, tmp_path / "resolved.yaml", tmp_path / "logs")


def test_image_manager_returns_when_exact_image_is_already_present(config, tmp_path):
    runner = RecordingRunner(returncodes=[0])

    ImageManager(config.simulation, runner=runner).ensure_loaded()

    assert runner.calls == [["docker", "image", "inspect", "igris-c-vanilla:2.1.0post1"]]


def test_image_manager_loads_missing_archive_then_rechecks_exact_image(config, tmp_path):
    archive = tmp_path / "archive.tar"
    archive.write_text("image", encoding="utf-8")
    config = replace(config, simulation=replace(config.simulation, archive=archive))
    runner = RecordingRunner(returncodes=[1, 0, 0])

    ImageManager(config.simulation, runner=runner).ensure_loaded()

    assert runner.calls == [
        ["docker", "image", "inspect", "igris-c-vanilla:2.1.0post1"],
        ["docker", "load", "--input", str(archive.resolve())],
        ["docker", "image", "inspect", "igris-c-vanilla:2.1.0post1"],
    ]


def test_image_manager_raises_when_image_is_still_missing_after_load(config, tmp_path):
    archive = tmp_path / "archive.tar"
    archive.write_text("image", encoding="utf-8")
    config = replace(config, simulation=replace(config.simulation, archive=archive))
    runner = RecordingRunner(returncodes=[1, 0, 1])

    with pytest.raises(RuntimeError, match="not available after docker load"):
        ImageManager(config.simulation, runner=runner).ensure_loaded()


def test_container_for_role_and_start_use_exact_role_with_official_mount_paths(
    config, tmp_path, monkeypatch,
):
    monkeypatch.setenv("DISPLAY", ":7")
    runner = RecordingRunner()
    stack = DockerStack(config, project_root=tmp_path, runner=runner)
    files = _runtime_files(tmp_path)

    assert stack.container_for_role(SimulatorRole.VALIDATION) == "igris-c-validation-sim"
    assert stack.container_for_role(SimulatorRole.TARGET) == "igris-c-target-sim"
    stack.start(SimulatorRole.TARGET, files)

    assert runner.calls == [
        ["xhost", "+local:root"],
        [
        "docker", "run", "-d", "--name", "igris-c-target-sim",
        "--label", "com.igris-c.sim-local.kind=target-simulator",
        "--network", "host", "--shm-size=2g",
        "--ulimit", "memlock=-1", "--ulimit", "rtprio=99", "--cap-add=SYS_NICE",
        "--gpus", "all",
        "-e", "DISPLAY=:7", "-e", "QT_X11_NO_MITSHM=1",
        "-e", "NVIDIA_DRIVER_CAPABILITIES=graphics,utility,compute",
        "-v", "/tmp/.X11-unix:/tmp/.X11-unix",
        "-v", f"{files.robot_yaml.resolve()}:/robros/robot_docker.yaml:ro",
        "-v", f"{files.robot_yaml.resolve()}:/robros/configs/robot.yaml:ro",
        "-v", f"{files.cyclonedds_xml.resolve()}:/robros/cyclonedds_docker.xml:ro",
        "-v", f"{tmp_path.resolve()}:/workspace/sim_local:ro",
        "-v", f"{(tmp_path / 'igris_c_v2_rcv_hand.xml').resolve()}:/igris/sim_local/igris_c_v2_rcv_hand.xml:ro",
        "-v", f"{(tmp_path.parent / 'igris_c_description_public').resolve()}:/igris/igris_c_description_public:ro",
        "igris-c-vanilla:2.1.0post1",
        ],
    ]


def test_target_start_connects_mujoco_viewer_to_host_x11(config, tmp_path, monkeypatch):
    monkeypatch.setenv("DISPLAY", ":7")
    runner = RecordingRunner()
    stack = DockerStack(config, project_root=tmp_path, runner=runner)
    files = _runtime_files(tmp_path)

    stack.start(SimulatorRole.TARGET, files)

    assert runner.calls[0] == ["xhost", "+local:root"]
    docker_run = runner.calls[1]
    assert "DISPLAY=:7" in [docker_run[i + 1] for i, arg in enumerate(docker_run) if arg == "-e"]
    assert "QT_X11_NO_MITSHM=1" in docker_run
    assert "/tmp/.X11-unix:/tmp/.X11-unix" in docker_run


def test_target_start_requests_nvidia_gpu_for_mujoco_rendering(config, tmp_path):
    runner = RecordingRunner()
    stack = DockerStack(config, project_root=tmp_path, runner=runner)

    stack.start(SimulatorRole.TARGET, _runtime_files(tmp_path))

    docker_run = runner.calls[-1]
    assert docker_run[docker_run.index("--gpus"):docker_run.index("--gpus") + 2] == [
        "--gpus", "all",
    ]
    assert "NVIDIA_DRIVER_CAPABILITIES=graphics,utility,compute" in docker_run


def test_validation_start_does_not_connect_to_host_x11(config, tmp_path):
    runner = RecordingRunner()
    stack = DockerStack(config, project_root=tmp_path, runner=runner)
    files = _runtime_files(tmp_path)

    stack.start(SimulatorRole.VALIDATION, files)

    assert len(runner.calls) == 1
    assert not any("DISPLAY=" in argument for argument in runner.calls[0])
    assert "/tmp/.X11-unix:/tmp/.X11-unix" not in runner.calls[0]


def test_simulator_mounts_rcv_hand_mujoco_and_description_assets(config, tmp_path):
    runner = RecordingRunner()
    stack = DockerStack(config, project_root=tmp_path, runner=runner)

    stack.start(SimulatorRole.TARGET, _runtime_files(tmp_path))

    docker_run = runner.calls[-1]
    assert f"{(tmp_path / 'igris_c_v2_rcv_hand.xml').resolve()}:/igris/sim_local/igris_c_v2_rcv_hand.xml:ro" in docker_run
    assert f"{(tmp_path.parent / 'igris_c_description_public').resolve()}:/igris/igris_c_description_public:ro" in docker_run


@pytest.mark.parametrize("role", [SimulatorRole.VALIDATION, SimulatorRole.TARGET])
def test_start_mounts_role_generated_robot_yaml_at_both_official_config_paths(
    config, tmp_path, role,
):
    runner = RecordingRunner()
    stack = DockerStack(config, project_root=tmp_path, runner=runner)
    files = _runtime_files(tmp_path)

    stack.start(role, files)

    robot_yaml = str(files.robot_yaml.resolve())
    docker_run = runner.calls[-1]
    assert docker_run.count(
        f"{robot_yaml}:/robros/robot_docker.yaml:ro"
    ) == 1
    assert docker_run.count(
        f"{robot_yaml}:/robros/configs/robot.yaml:ro"
    ) == 1


def test_runtime_only_validation_container_mounts_pyroki_checkout_without_tcp_port(config, tmp_path):
    runner = RecordingRunner()
    stack = DockerStack(config, project_root=tmp_path, runner=runner)

    stack.start_validation_runtime()

    command = runner.calls[0]
    assert config.pyroki.socket_path == Path("/tmp/tow3-pyroki.sock")
    assert "-p" not in command
    assert "--publish" not in command
    assert not any("8870" in argument for argument in command)
    assert runner.calls == [[
        "docker", "run", "-d", "--name", "igris-c-validation-sim",
        "--label", "com.igris-c.sim-local.kind=validation-sdk-runtime",
        "--network", "host", "--shm-size=2g",
        "--ulimit", "memlock=-1", "--ulimit", "rtprio=99", "--cap-add=SYS_NICE",
        "-e", "PYTHONPATH=/workspace/sim_local/tow3_relay/src:/opt/igris_pyroki/src:/workspace/sim_local/vendor/python",
        "-v", f"{tmp_path.resolve()}:/workspace/sim_local:ro",
        "-v", "/tmp/igris_pyroki:/opt/igris_pyroki:ro",
        "igris-c-pyroki-dev:0.1", "sleep", "infinity",
    ]]


def test_pyroki_worker_exec_is_detached_with_only_unix_socket_arguments(config, tmp_path):
    runner = RecordingRunner()
    stack = DockerStack(config, project_root=tmp_path, runner=runner)

    stack.start_pyroki_worker()

    assert runner.calls == [
        [
            "docker", "exec", "igris-c-validation-sim", "rm", "-f",
            "/tmp/tow3-pyroki-ready", "/tmp/tow3-pyroki.sock",
        ],
        [
            "docker", "exec", "-d", "-e",
            "PYTHONPATH=/workspace/sim_local/tow3_relay/src:/opt/igris_pyroki/src:/workspace/sim_local/vendor/python",
            "igris-c-validation-sim", "python3", "-m", "tow3_relay.pyroki_worker",
            "--socket-path", "/tmp/tow3-pyroki.sock",
            "--minimum-palm-gap-m", "0.1", "--state-timeout-s", "0.5",
            "--ready-file", "/tmp/tow3-pyroki-ready",
        ],
    ]


def test_relay_worker_exec_uses_the_same_container_pythonpath(config, tmp_path):
    runner = RecordingRunner(returncodes=[0, 7])
    stack = DockerStack(config, project_root=tmp_path, runner=runner)

    result = stack.run_worker(
        "relay",
        "192.168.99.30",
        "/workspace/sim_local/.runtime/validation/relay-worker.yaml",
    )

    assert result.returncode == 7
    assert runner.calls == [
        ["docker", "exec", "igris-c-validation-sim", "rm", "-f", "/tmp/tow3-relay-active"],
        [
            "docker", "exec", "-e",
            "PYTHONPATH=/workspace/sim_local/tow3_relay/src:/opt/igris_pyroki/src:/workspace/sim_local/vendor/python",
            "igris-c-validation-sim", "python3", "-m", "tow3_relay.cli", "--worker",
            "--config", "/workspace/sim_local/.runtime/validation/relay-worker.yaml",
            "--runtime-xml", "/workspace/sim_local/.runtime/validation/cyclonedds_docker.xml",
            "--tow3-ip", "192.168.99.30", "--mode", "relay",
            "--ready-file", "/tmp/tow3-relay-active",
        ],
    ]


def test_wait_pyroki_ready_requires_marker_and_unix_socket(config, tmp_path):
    runner = RecordingRunner(returncodes=[0, 0], stdouts=["ready\n", ""])
    stack = DockerStack(config, project_root=tmp_path, runner=runner)

    stack.wait_pyroki_ready(timeout=0.0)

    assert runner.calls == [
        ["docker", "exec", "igris-c-validation-sim", "cat", "/tmp/tow3-pyroki-ready"],
        ["docker", "exec", "igris-c-validation-sim", "test", "-S", "/tmp/tow3-pyroki.sock"],
    ]


def test_container_kind_requires_running_state_and_returns_explicit_kind(config, tmp_path):
    runner = RecordingRunner(
        returncodes=[0, 0, 1],
        stdouts=["true target-simulator\n", "false validation-simulator\n", ""],
    )
    stack = DockerStack(config, project_root=tmp_path, runner=runner)

    assert stack.container_kind(SimulatorRole.TARGET) == "target-simulator"
    assert stack.container_kind(SimulatorRole.VALIDATION) is None
    assert stack.container_kind(SimulatorRole.VALIDATION) is None

    assert runner.calls == [
        ["docker", "inspect", "--format", "{{.State.Running}} {{index .Config.Labels \"com.igris-c.sim-local.kind\"}}", "igris-c-target-sim"],
        ["docker", "inspect", "--format", "{{.State.Running}} {{index .Config.Labels \"com.igris-c.sim-local.kind\"}}", "igris-c-validation-sim"],
        ["docker", "inspect", "--format", "{{.State.Running}} {{index .Config.Labels \"com.igris-c.sim-local.kind\"}}", "igris-c-validation-sim"],
    ]


def test_container_image_reads_the_running_validation_runtime_image(config, tmp_path):
    runner = RecordingRunner(returncodes=[0], stdouts=["igris-c-pyroki-dev:0.1\n"])
    stack = DockerStack(config, project_root=tmp_path, runner=runner)

    assert stack.container_image(SimulatorRole.VALIDATION) == "igris-c-pyroki-dev:0.1"
    assert runner.calls == [[
        "docker", "inspect", "--format", "{{.Config.Image}}", "igris-c-validation-sim",
    ]]


def test_bringup_detaches_so_next_simulator_can_start(config, tmp_path):
    runner = RecordingRunner()
    stack = DockerStack(config, project_root=tmp_path, runner=runner)

    stack.bringup(SimulatorRole.TARGET)

    assert runner.calls == [[
        "docker", "exec", "-d", "-e", "ROS_DOMAIN_ID=42",
        "igris-c-target-sim", "bash", "-lc",
        "status_file=\"$1\"; shift; rm -f \"$status_file\"; \"$@\"; "
        "code=$?; printf '%s\\n' \"$code\" > \"$status_file\"",
        "igris-bringup-wrapper", "/tmp/igris-bringup.status", "igris-bringup",
        "--domain-id", "42", "--namespace", "igris_c_IG17_sim",
    ]]


def test_bringup_exports_ros_domain_for_vendor_height_probe(config, tmp_path):
    runner = RecordingRunner()
    stack = DockerStack(config, project_root=tmp_path, runner=runner)

    stack.bringup(SimulatorRole.VALIDATION)

    environment_index = runner.calls[0].index("-e")
    assert runner.calls[0][environment_index:environment_index + 2] == [
        "-e", "ROS_DOMAIN_ID=0",
    ]


def test_set_mode_uses_response_checked_low_walk_helper(config, tmp_path):
    runner = RecordingRunner()
    stack = DockerStack(config, project_root=tmp_path, runner=runner)

    stack.set_mode(SimulatorRole.TARGET, "low-walk")

    assert runner.calls == [[
        "docker", "exec", "-e", "ROS_DOMAIN_ID=42",
        "igris-c-target-sim", "python3", "-I",
        "/workspace/sim_local/tow3_relay/src/tow3_relay/mode_control.py",
        "--domain-id", "42", "--namespace", "igris_c_IG17_sim",
        "--mode", "low-walk",
    ]]


def test_wait_bringup_requires_zero_status(config, tmp_path):
    runner = RecordingRunner(
        returncodes=[0, 0],
        stdouts=[
            "0\n",
            "Resolved MuJoCo model path: /igris/sim_local/igris_c_v2_rcv_hand.xml\n",
        ],
    )
    stack = DockerStack(config, project_root=tmp_path, runner=runner)

    stack.wait_bringup(SimulatorRole.TARGET, timeout=0.0)

    assert runner.calls == [
        ["docker", "exec", "igris-c-target-sim", "cat", "/tmp/igris-bringup.status"],
        ["docker", "logs", "igris-c-target-sim"],
    ]


def test_wait_bringup_rejects_failed_status(config, tmp_path):
    runner = RecordingRunner(returncodes=[0], stdouts=["1\n"])
    stack = DockerStack(config, project_root=tmp_path, runner=runner)

    with pytest.raises(RuntimeError, match="bringup failed"):
        stack.wait_bringup(SimulatorRole.TARGET, timeout=0.0)


def test_wait_target_rejects_vanilla_cached_mujoco_model(config, tmp_path):
    runner = RecordingRunner(
        returncodes=[0, 0],
        stdouts=[
            "0\n",
            "Resolved MuJoCo model path: "
            "/robros/ws/igris_c_generated_mujoco/igris_c_v2_deadbeef.xml\n",
        ],
    )
    stack = DockerStack(config, project_root=tmp_path, runner=runner)

    with pytest.raises(RuntimeError, match="RCV-hand model was not loaded"):
        stack.wait_bringup(SimulatorRole.TARGET, timeout=0.0)


def test_wait_relay_active_requires_marker(config, tmp_path):
    runner = RecordingRunner(returncodes=[0], stdouts=["active\n"])
    stack = DockerStack(config, project_root=tmp_path, runner=runner)

    stack.wait_relay_active(timeout=0.0)

    assert runner.calls == [[
        "docker", "exec", "igris-c-validation-sim", "cat", "/tmp/tow3-relay-active",
    ]]


def test_wait_mujoco_gui_exit_returns_when_target_viewer_disappears(config, tmp_path):
    runner = RecordingRunner(returncodes=[0, 0, 1])
    stack = DockerStack(config, project_root=tmp_path, runner=runner)

    stack.wait_mujoco_gui_exit(poll_interval=0.0)

    expected = [
        "docker", "exec", "igris-c-target-sim", "pgrep", "-f",
        "[i]gris_c_mujoco/igris_c_mujoco",
    ]
    assert runner.calls == [expected, expected, expected]


def test_stop_removes_only_selected_role_and_tolerates_explicit_absence(config, tmp_path):
    runner = RecordingRunner(
        returncodes=[1],
        stderrs=["Error response from daemon: No such container: igris-c-validation-sim\n"],
    )
    stack = DockerStack(config, project_root=tmp_path, runner=runner)

    stack.stop(SimulatorRole.VALIDATION)

    assert runner.calls == [["docker", "rm", "-f", "igris-c-validation-sim"]]


def test_stop_raises_docker_error_for_non_absent_removal_failure(config, tmp_path):
    runner = RecordingRunner(
        returncodes=[1],
        stderrs=["permission denied while trying to connect to the Docker daemon socket\n"],
    )
    stack = DockerStack(config, project_root=tmp_path, runner=runner)

    with pytest.raises(RuntimeError, match="permission denied") as error:
        stack.stop(SimulatorRole.TARGET)

    assert error.type.__name__ == "DockerError"
