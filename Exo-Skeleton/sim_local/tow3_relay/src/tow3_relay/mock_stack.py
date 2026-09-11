"""Run the single GUI simulator, relay and keyboard controller without TOW3."""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import select
import signal
import subprocess
import sys
import time

import yaml

from .config import SimulatorRole, load_config
from .docker_stack import DockerStack, ImageManager, CONTAINER_PYTHONPATH, MUJOCO_PROCESS_PATTERN
from .runtime_files import prepare_runtime_files

LOCAL_DDS = """<CycloneDDS><Domain id="any">
<General><Interfaces><NetworkInterface name="lo" multicast="false" /></Interfaces>
<AllowMulticast>false</AllowMulticast></General>
<Discovery><ParticipantIndex>auto</ParticipantIndex><MaxAutoParticipantIndex>80</MaxAutoParticipantIndex>
<Peers><Peer Address="127.0.0.1" /></Peers></Discovery>
</Domain></CycloneDDS>
"""


def prepare_mock_config(source: Path):
    config = load_config(source)
    config = replace(config,
        tow3=replace(config.tow3, domain_id=220, namespace="igris_c_mock_tow3"),
        target=replace(config.target, domain_id=221, namespace="igris_c_mock_sim"),
        simulation=replace(config.simulation,
            validation_container="igris-c-mock-runtime", target_container="igris-c-mock-target"))
    root = source.parent / ".runtime" / "mock"
    root.mkdir(parents=True, exist_ok=True)
    data = yaml.safe_load(source.read_text())
    data["tow3"].update(domain_id=220, namespace=config.tow3.namespace)
    data["target"].update(domain_id=221, namespace=config.target.namespace)
    data["simulation"].update(validation_container=config.simulation.validation_container,
                              target_container=config.simulation.target_container,
                              archive=str(config.simulation.archive))
    data["pyroki"]["checkout"] = str(config.pyroki.checkout)
    (root / "relay.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    return config, root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--duration", type=float, help="run for N seconds after activation, then stop")
    args = parser.parse_args()
    if args.duration is not None and args.duration <= 0:
        parser.error("--duration must be positive")
    source = args.config.resolve()
    config, root = prepare_mock_config(source)
    if not (config.pyroki.checkout / "src" / "igris_pyroki").is_dir():
        raise FileNotFoundError(f"PyRoki checkout not found: {config.pyroki.checkout}")
    stack = DockerStack(config, project_root=source.parent)
    # Fail before mutation if an existing mock session owns these names.
    for role in SimulatorRole:
        result = subprocess.run(["docker", "container", "inspect", stack.container_for_role(role)],
                                capture_output=True)
        if result.returncode == 0:
            raise RuntimeError(f"existing mock container: {stack.container_for_role(role)}; close its session first")
    ImageManager(config.simulation).ensure_loaded()
    subprocess.run(["docker", "image", "inspect", config.pyroki.runtime_image],
                   check=True, stdout=subprocess.DEVNULL)
    files = prepare_runtime_files(config, SimulatorRole.TARGET, "lo",
        runtime_root=root / "target", baseline_robot=source.parent / "robot.yaml")
    files.cyclonedds_xml.write_text(LOCAL_DDS)
    (root / "cyclonedds.xml").write_text(LOCAL_DDS)
    container = config.simulation.validation_container
    code_root = "/workspace/sim_local/.runtime/mock"
    worker = None
    created = []
    stopped = False
    log_path = root / "relay.log"

    def stop_handler(_sig, _frame):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGINT, stop_handler)
    signal.signal(signal.SIGTERM, stop_handler)
    try:
        print("[MOCK] TOW3 220/igris_c_mock_tow3 → target 221/igris_c_mock_sim (loopback)", flush=True)
        stack.start(SimulatorRole.TARGET, files)
        created.append(SimulatorRole.TARGET)
        stack.bringup(SimulatorRole.TARGET)
        stack.wait_bringup(SimulatorRole.TARGET, config.simulation.startup_timeout)
        if stopped:
            return 0
        stack.start_validation_runtime()
        created.append(SimulatorRole.VALIDATION)
        stack.start_pyroki_worker()
        stack.wait_pyroki_ready(config.simulation.startup_timeout)
        with log_path.open("w") as log:
            worker = subprocess.Popen([
                "docker", "exec", "-e", f"PYTHONPATH={CONTAINER_PYTHONPATH}", container,
                "python3", "-u", "-m", "tow3_relay.cli", "--worker", "--mock-tow3",
                "--config", f"{code_root}/relay.yaml", "--runtime-xml", f"{code_root}/cyclonedds.xml",
                "--mode", "relay", "--ready-file", "/tmp/tow3-relay-active"],
                stdout=log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + config.simulation.startup_timeout
        while not stopped:
            if worker.poll() is not None:
                raise RuntimeError(f"mock relay exited ({worker.returncode}); see {log_path}")
            ready = subprocess.run(["docker", "exec", container, "test", "-f", "/tmp/tow3-relay-active"],
                                   capture_output=True)
            if ready.returncode == 0:
                break
            if time.monotonic() >= deadline:
                raise TimeoutError(f"mock relay activation timeout; see {log_path}")
            time.sleep(.2)
        if stopped:
            return 0
        stack.set_mode(SimulatorRole.TARGET, "low-walk")
        print("[MOCK ACTIVE] a: facing | aa: double A / approach↔twist | b: TOW3 return | c: waist", flush=True)
        print("left/right: joystick held | center: release | status | quit (type then Enter)", flush=True)
        print(f"Relay log: {log_path}", flush=True)
        deadline = None if args.duration is None else time.monotonic() + args.duration
        next_gui_check = 0.
        stdin_open = True
        while not stopped and worker.poll() is None:
            now = time.monotonic()
            if deadline is not None and now >= deadline:
                break
            if now >= next_gui_check:
                gui = subprocess.run(["docker", "exec", config.simulation.target_container,
                                      "pgrep", "-f", MUJOCO_PROCESS_PATTERN], capture_output=True)
                if gui.returncode != 0:
                    break
                next_gui_check = now + .5
            if stdin_open and select.select([sys.stdin], [], [], .1)[0]:
                text = sys.stdin.readline()
                if not text:
                    stdin_open = False
                    if deadline is None:
                        break
                else:
                    command = text.strip().lower()
                    if not command:
                        continue
                    subprocess.run(["docker", "exec", container, "python3", "-m",
                                    "tow3_relay.mock_tow3", "--send", command], check=True)
                    if command == "quit":
                        break
            elif not stdin_open:
                time.sleep(.1)
        if worker.poll() not in (None, 0):
            raise RuntimeError(f"mock relay exited ({worker.returncode}); see {log_path}")
        return 0
    finally:
        for role in reversed(created):
            try:
                stack.stop(role)
            except Exception as exc:
                print(f"cleanup {role.value}: {exc}", file=sys.stderr)
        if worker is not None:
            worker.wait(timeout=10)
        print("[MOCK] session stopped; logs retained", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
