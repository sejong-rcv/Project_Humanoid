from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable, Sequence

from .cli import run_preflight
from .config import RelayConfig, RelayMode, SimulatorRole, load_config
from .docker_stack import (
    WORKER_CONFIG_CONTAINER_PATH,
    DockerStack,
    ImageManager,
    simulator_kind,
)
from .runtime_files import prepare_runtime_files, prepare_worker_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Manage independent IGRIS-C official-image simulators")
    parser.add_argument("--config", required=True, help="relay.yaml path")
    parser.add_argument("--interface", default="auto", help="CycloneDDS interface name or auto")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("load", help="load the supplied official image if necessary")
    runtime_up = commands.add_parser("runtime-up", help="start the validation PyRoki runtime")
    runtime_up.add_argument("--tow3-ip", required=True,
                            help="pin validation DDS to the interface routed to TOW3")
    commands.add_parser("pyroki-up", help="start the internal PyRoki worker")
    commands.add_parser("watch-gui", help="wait until the Target MuJoCo GUI exits")
    up = commands.add_parser("up")
    up.add_argument("role", choices=[role.value for role in SimulatorRole])
    up.add_argument("--tow3-ip", help="pin Target DDS to the interface routed to TOW3")
    down = commands.add_parser("down")
    down.add_argument("role", choices=[role.value for role in SimulatorRole])
    mode = commands.add_parser("mode", help="select a running simulator control mode")
    mode.add_argument("role", choices=[SimulatorRole.TARGET.value])
    mode.add_argument("mode", choices=["walk", "low", "low-walk"])
    wait = commands.add_parser("wait", help="wait for simulator or relay readiness")
    wait.add_argument("target", choices=[role.value for role in SimulatorRole] + ["relay", "pyroki"])
    relay = commands.add_parser("relay", help="run the TOW3 DDS worker in the validation container")
    relay.add_argument("mode", choices=[mode.value for mode in RelayMode])
    relay.add_argument("--tow3-ip", required=True)
    relay.add_argument("--hardware-target", action="store_true",
                       help="connect to an already-running real robot; do not require target simulator")
    return parser


def _require_pyroki_source(config: RelayConfig) -> Path:
    checkout = config.pyroki.checkout
    source_package = checkout / "src" / "igris_pyroki"
    if not checkout.is_dir() or not source_package.is_dir():
        raise FileNotFoundError(f"Igris_pyroki source package not found: {source_package}")
    return source_package


def main(
    argv: Sequence[str] | None = None,
    *,
    image_manager_factory: Callable[[RelayConfig], ImageManager] | None = None,
    stack_factory: Callable[[RelayConfig, Path], DockerStack] | None = None,
    prepare_runtime_files_fn=prepare_runtime_files,
    preflight_fn=run_preflight,
) -> int:
    args = build_parser().parse_args(argv)
    config_path = Path(args.config).resolve()

    if args.command in ("relay", "runtime-up"):
        config, _detected, route_interface = preflight_fn(config_path, args.tow3_ip)
        stack = (stack_factory or (lambda value, root: DockerStack(value, project_root=root)))(
            config, config_path.parent
        )
        if args.command == "runtime-up":
            _require_pyroki_source(config)
            prepare_runtime_files_fn(
                config,
                SimulatorRole.VALIDATION,
                route_interface,
                runtime_root=config_path.parent / ".runtime" / "validation",
                baseline_robot=config_path.parent / "robot.yaml",
            )
            prepare_worker_config(
                config_path,
                runtime_root=config_path.parent / ".runtime" / "validation",
            )
            stack.stop(SimulatorRole.VALIDATION)
            stack.start_validation_runtime()
            return 0
        mode = RelayMode(args.mode)
        if args.hardware_target and mode is not RelayMode.RELAY:
            raise ValueError("--hardware-target requires relay mode")
        if mode is RelayMode.DUAL_SIM:
            validation_kind = stack.container_kind(SimulatorRole.VALIDATION)
            target_kind = stack.container_kind(SimulatorRole.TARGET)
            if not (
                validation_kind == simulator_kind(SimulatorRole.VALIDATION)
                and target_kind == simulator_kind(SimulatorRole.TARGET)
            ):
                raise RuntimeError(
                    "dual-sim relay requires validation and target simulators already running"
                )
        else:
            if not args.hardware_target and stack.container_kind(SimulatorRole.TARGET) != simulator_kind(SimulatorRole.TARGET):
                raise RuntimeError("relay mode requires target simulator already running")
            if stack.container_kind(SimulatorRole.VALIDATION) != "validation-sdk-runtime":
                raise RuntimeError("relay mode requires validation PyRoki runtime already running")
            stack.wait_pyroki_ready(config.simulation.startup_timeout)
        if mode is RelayMode.DUAL_SIM:
            prepare_worker_config(
                config_path,
                runtime_root=config_path.parent / ".runtime" / "validation",
            )
        result = stack.run_worker(mode, args.tow3_ip, WORKER_CONFIG_CONTAINER_PATH)
        return int(getattr(result, "returncode", 5))

    config = load_config(config_path)
    runtime_interface = args.interface
    if (
        args.command == "up"
        and args.role == SimulatorRole.TARGET.value
        and args.tow3_ip
    ):
        config, _detected, runtime_interface = preflight_fn(config_path, args.tow3_ip)

    image_manager = (image_manager_factory or (lambda value: ImageManager(value.simulation)))(config)

    if args.command == "load":
        image_manager.ensure_loaded()
        return 0

    stack = (stack_factory or (lambda value, root: DockerStack(value, project_root=root)))(
        config, config_path.parent
    )
    if args.command == "pyroki-up":
        if stack.container_kind(SimulatorRole.VALIDATION) != "validation-sdk-runtime":
            raise RuntimeError("pyroki-up requires validation PyRoki runtime already running")
        if stack.container_image(SimulatorRole.VALIDATION) != config.pyroki.runtime_image:
            raise RuntimeError("pyroki-up requires the configured derived runtime image")
        _require_pyroki_source(config)
        stack.start_pyroki_worker()
        return 0
    if args.command == "watch-gui":
        stack.wait_mujoco_gui_exit()
        return 0
    if args.command == "wait":
        if args.target == "pyroki":
            stack.wait_pyroki_ready(config.simulation.startup_timeout)
        elif args.target == "relay":
            stack.wait_relay_active(config.safety.operator_timeout)
        else:
            stack.wait_bringup(SimulatorRole(args.target), config.simulation.startup_timeout)
        return 0

    role = SimulatorRole(args.role)
    if args.command == "down":
        stack.stop(role)
        return 0
    if args.command == "mode":
        stack.set_mode(role, args.mode)
        return 0

    image_manager.ensure_loaded()
    sim_root = config_path.parent
    runtime_files = prepare_runtime_files_fn(
        config,
        role,
        runtime_interface,
        runtime_root=sim_root / ".runtime" / role.value,
        baseline_robot=sim_root / "robot.yaml",
    )
    stack.start(role, runtime_files)
    stack.bringup(role)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
