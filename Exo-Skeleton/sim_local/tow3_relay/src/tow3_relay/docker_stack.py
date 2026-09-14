from __future__ import annotations

import os
from pathlib import Path
import subprocess
import time

from .config import RelayConfig, RelayMode, SimulationConfig, SimulatorRole, endpoint_for_role
from .runtime_files import RuntimeFiles


CONTAINER_KIND_LABEL = "com.igris-c.sim-local.kind"
VALIDATION_SIMULATOR_KIND = "validation-simulator"
TARGET_SIMULATOR_KIND = "target-simulator"
VALIDATION_RUNTIME_KIND = "validation-sdk-runtime"
WORKER_CONFIG_CONTAINER_PATH = "/workspace/sim_local/.runtime/validation/relay-worker.yaml"
BRINGUP_STATUS_CONTAINER_PATH = "/tmp/igris-bringup.status"
RELAY_ACTIVE_CONTAINER_PATH = "/tmp/tow3-relay-active"
PYROKI_READY_CONTAINER_PATH = "/tmp/tow3-pyroki-ready"
CONTAINER_PYTHONPATH = (
    "/workspace/sim_local/tow3_relay/src:"
    "/opt/igris_pyroki/src:"
    "/workspace/sim_local/vendor/python"
)
RCV_HAND_MUJOCO_MODEL_PATH = "/igris/sim_local/igris_c_v2_rcv_hand.xml"
MUJOCO_PROCESS_PATTERN = "[i]gris_c_mujoco/igris_c_mujoco"


class DockerError(RuntimeError):
    pass


def simulator_kind(role: SimulatorRole) -> str:
    if role is SimulatorRole.VALIDATION:
        return VALIDATION_SIMULATOR_KIND
    if role is SimulatorRole.TARGET:
        return TARGET_SIMULATOR_KIND
    raise ValueError(f"unknown simulator role: {role}")


class SubprocessRunner:
    def run(self, argv, **kwargs):
        return subprocess.run(argv, **kwargs)


class ImageManager:
    """Ensure that the supplied official simulator image is available locally."""

    def __init__(self, simulation: SimulationConfig, *, runner=None):
        self.simulation = simulation
        self.runner = runner or SubprocessRunner()

    def _image_present(self) -> bool:
        result = self.runner.run(
            ["docker", "image", "inspect", self.simulation.image],
            check=False,
            capture_output=True,
            text=True,
        )
        return result.returncode == 0

    def ensure_loaded(self) -> None:
        if self._image_present():
            return
        archive = self.simulation.archive.resolve()
        if not archive.is_file():
            raise FileNotFoundError(f"official simulator image archive not found: {archive}")
        self.runner.run(["docker", "load", "--input", str(archive)], check=True)
        if not self._image_present():
            raise RuntimeError(
                f"official simulator image {self.simulation.image} is not available after docker load"
            )


class DockerStack:
    """Run and manage the two official-image simulator instances independently."""

    def __init__(self, config: RelayConfig, *, project_root: Path, runner=None):
        self.config = config
        self.project_root = Path(project_root).resolve()
        self.runner = runner or SubprocessRunner()

    def container_for_role(self, role: SimulatorRole) -> str:
        if role is SimulatorRole.VALIDATION:
            return self.config.simulation.validation_container
        if role is SimulatorRole.TARGET:
            return self.config.simulation.target_container
        raise ValueError(f"unknown simulator role: {role}")

    def _run_prefix(self, container: str, kind: str) -> list[str]:
        return [
            "docker", "run", "-d", "--name", container,
            "--label", f"{CONTAINER_KIND_LABEL}={kind}",
            "--network", "host", "--shm-size=2g",
            "--ulimit", "memlock=-1", "--ulimit", "rtprio=99", "--cap-add=SYS_NICE",
        ]

    def _code_mount(self) -> str:
        return f"{self.project_root}:/workspace/sim_local:ro"

    def _rcv_hand_mounts(self) -> list[str]:
        return [
            f"{(self.project_root / 'igris_c_v2_rcv_hand.xml').resolve()}:/igris/sim_local/igris_c_v2_rcv_hand.xml:ro",
            f"{(self.project_root.parent / 'igris_c_description_public').resolve()}:/igris/igris_c_description_public:ro",
        ]

    def start(self, role: SimulatorRole, runtime_files: RuntimeFiles) -> None:
        container = self.container_for_role(role)
        robot_yaml = runtime_files.robot_yaml.resolve()
        cyclonedds_xml = runtime_files.cyclonedds_xml.resolve()
        gui_args: list[str] = []
        if role is SimulatorRole.TARGET:
            self.runner.run(
                ["xhost", "+local:root"],
                check=False,
                capture_output=True,
                text=True,
            )
            display = os.environ.get("DISPLAY") or ":0"
            gui_args = [
                "--gpus", "all",
                "-e", f"DISPLAY={display}",
                "-e", "QT_X11_NO_MITSHM=1",
                "-e", "NVIDIA_DRIVER_CAPABILITIES=graphics,utility,compute",
                "-v", "/tmp/.X11-unix:/tmp/.X11-unix",
            ]
        self.runner.run(self._run_prefix(container, simulator_kind(role)) + gui_args + [
            "-v", f"{robot_yaml}:/robros/robot_docker.yaml:ro",
            "-v", f"{robot_yaml}:/robros/configs/robot.yaml:ro",
            "-v", f"{cyclonedds_xml}:/robros/cyclonedds_docker.xml:ro",
            "-v", self._code_mount(),
            "-v", self._rcv_hand_mounts()[0],
            "-v", self._rcv_hand_mounts()[1],
            self.config.simulation.image,
        ], check=True)

    def start_validation_runtime(self) -> None:
        container = self.container_for_role(SimulatorRole.VALIDATION)
        self.runner.run(self._run_prefix(container, VALIDATION_RUNTIME_KIND) + [
            "-e", f"PYTHONPATH={CONTAINER_PYTHONPATH}",
            "-v", self._code_mount(),
            "-v", f"{self.config.pyroki.checkout}:/opt/igris_pyroki:ro",
            self.config.pyroki.runtime_image, "sleep", "infinity",
        ], check=True)

    def start_pyroki_worker(self) -> None:
        container = self.container_for_role(SimulatorRole.VALIDATION)
        self.runner.run([
            "docker", "exec", container, "rm", "-f",
            PYROKI_READY_CONTAINER_PATH, str(self.config.pyroki.socket_path),
        ], check=True)
        self.runner.run([
            "docker", "exec", "-d", "-e", f"PYTHONPATH={CONTAINER_PYTHONPATH}",
            container, "python3", "-m", "tow3_relay.pyroki_worker",
            "--socket-path", str(self.config.pyroki.socket_path),
            "--minimum-palm-gap-m", str(self.config.pyroki.minimum_palm_gap_m),
            "--state-timeout-s", str(self.config.pyroki.target_timeout_seconds),
            "--ready-file", PYROKI_READY_CONTAINER_PATH,
        ], check=True)

    def container_kind(self, role: SimulatorRole) -> str | None:
        result = self.runner.run(
            ["docker", "inspect", "--format",
             f'{{{{.State.Running}}}} {{{{index .Config.Labels "{CONTAINER_KIND_LABEL}"}}}}',
             self.container_for_role(role)],
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            return None
        running, _, kind = result.stdout.strip().partition(" ")
        if running != "true" or not kind:
            return None
        return kind

    def container_image(self, role: SimulatorRole) -> str | None:
        result = self.runner.run(
            ["docker", "inspect", "--format", "{{.Config.Image}}", self.container_for_role(role)],
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            return None
        return result.stdout.strip() or None

    def run_worker(self, mode: RelayMode, tow3_ip: str, worker_config: str):
        self.runner.run([
            "docker", "exec", self.container_for_role(SimulatorRole.VALIDATION),
            "rm", "-f", RELAY_ACTIVE_CONTAINER_PATH,
        ], check=False, capture_output=True, text=True)
        return self.runner.run([
            "docker", "exec", "-e",
            f"PYTHONPATH={CONTAINER_PYTHONPATH}",
            self.container_for_role(SimulatorRole.VALIDATION),
            "python3", "-m", "tow3_relay.cli", "--worker",
            "--config", worker_config,
            "--runtime-xml",
            "/workspace/sim_local/.runtime/validation/cyclonedds_docker.xml",
            "--tow3-ip", tow3_ip, "--mode", RelayMode(mode).value,
            "--ready-file", RELAY_ACTIVE_CONTAINER_PATH,
        ])

    def bringup(self, role: SimulatorRole) -> None:
        endpoint = endpoint_for_role(self.config, role)
        self.runner.run([
            "docker", "exec", "-d", "-e", f"ROS_DOMAIN_ID={endpoint.domain_id}",
            self.container_for_role(role), "bash", "-lc",
            "status_file=\"$1\"; shift; rm -f \"$status_file\"; \"$@\"; "
            "code=$?; printf '%s\\n' \"$code\" > \"$status_file\"",
            "igris-bringup-wrapper", BRINGUP_STATUS_CONTAINER_PATH, "igris-bringup",
            "--domain-id", str(endpoint.domain_id), "--namespace", endpoint.namespace,
        ], check=True)

    def _wait_container_file(self, role: SimulatorRole, path: str, timeout: float) -> str:
        deadline = time.monotonic() + timeout
        while True:
            result = self.runner.run([
                "docker", "exec", self.container_for_role(role), "cat", path,
            ], check=False, capture_output=True, text=True)
            if result.returncode == 0:
                return result.stdout.strip()
            if time.monotonic() >= deadline:
                raise TimeoutError(f"timed out waiting for {path} in {role.value} simulator")
            time.sleep(0.2)

    def wait_bringup(self, role: SimulatorRole, timeout: float) -> None:
        status = self._wait_container_file(role, BRINGUP_STATUS_CONTAINER_PATH, timeout)
        if status != "0":
            raise RuntimeError(f"{role.value} bringup failed with exit status {status}")
        if role is SimulatorRole.TARGET:
            result = self.runner.run(
                ["docker", "logs", self.container_for_role(role)],
                check=False,
                capture_output=True,
                text=True,
            )
            logs = f"{result.stdout or ''}\n{result.stderr or ''}"
            expected = f"Resolved MuJoCo model path: {RCV_HAND_MUJOCO_MODEL_PATH}"
            if result.returncode != 0 or expected not in logs:
                resolved = next(
                    (line.strip() for line in logs.splitlines()
                     if "Resolved MuJoCo model path:" in line),
                    "no resolved model path was reported",
                )
                raise RuntimeError(
                    "RCV-hand model was not loaded by Target MuJoCo; " + resolved
                )

    def wait_relay_active(self, timeout: float) -> None:
        marker = self._wait_container_file(
            SimulatorRole.VALIDATION, RELAY_ACTIVE_CONTAINER_PATH, timeout,
        )
        if marker != "active":
            raise RuntimeError(f"invalid relay readiness marker: {marker!r}")

    def wait_pyroki_ready(self, timeout: float) -> None:
        deadline = time.monotonic() + timeout
        container = self.container_for_role(SimulatorRole.VALIDATION)
        while True:
            marker = self.runner.run(
                ["docker", "exec", container, "cat", PYROKI_READY_CONTAINER_PATH],
                check=False, capture_output=True, text=True,
            )
            socket_ready = self.runner.run(
                ["docker", "exec", container, "test", "-S", str(self.config.pyroki.socket_path)],
                check=False, capture_output=True, text=True,
            )
            if marker.returncode == 0 and marker.stdout.strip() == "ready" and socket_ready.returncode == 0:
                return
            if time.monotonic() >= deadline:
                raise TimeoutError("timed out waiting for PyRoki worker readiness")
            time.sleep(0.2)

    def wait_mujoco_gui_exit(self, poll_interval: float = 0.2) -> None:
        container = self.container_for_role(SimulatorRole.TARGET)
        while True:
            result = self.runner.run(
                ["docker", "exec", container, "pgrep", "-f", MUJOCO_PROCESS_PATTERN],
                check=False,
                capture_output=True,
                text=True,
            )
            if result.returncode != 0:
                return
            time.sleep(poll_interval)

    def set_mode(self, role: SimulatorRole, mode: str) -> None:
        endpoint = endpoint_for_role(self.config, role)
        self.runner.run([
            "docker", "exec", "-e", f"ROS_DOMAIN_ID={endpoint.domain_id}",
            self.container_for_role(role), "python3", "-I",
            "/workspace/sim_local/tow3_relay/src/tow3_relay/mode_control.py",
            "--domain-id", str(endpoint.domain_id),
            "--namespace", endpoint.namespace,
            "--mode", mode,
        ], check=True)

    def stop(self, role: SimulatorRole) -> None:
        container = self.container_for_role(role)
        result = self.runner.run(
            ["docker", "rm", "-f", container],
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode == 0:
            return
        detail = (result.stderr or result.stdout or "unknown Docker error").strip()
        if f"No such container: {container}" in detail:
            return
        raise DockerError(f"failed to remove Docker container {container}: {detail}")
