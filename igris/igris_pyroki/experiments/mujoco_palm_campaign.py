#!/usr/bin/env python3
"""Plan an aggressive, symmetric MuJoCo palm campaign without publishing LowCmd."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import socket
import threading
import time

import numpy as np

from igris_pyroki.mujoco_lowcmd import (
    MujocoPalmSweepResult,
    build_mujoco_palm_cycle_specs,
    build_mujoco_palm_sweep_specs,
    select_aggressive_symmetric_case,
)
from tow3_relay.pyroki_protocol import (
    ControlMessage,
    PalmMode,
    StateMessage,
    parse_worker_response,
)


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--namespace", default="igris_c_IG18_sim")
    parser.add_argument(
        "--cyclonedds-xml",
        default="/workspace/sim_local/.runtime/validation/cyclonedds_docker.xml",
    )
    parser.add_argument("--socket-path", default="/tmp/tow3-pyroki.sock")
    parser.add_argument(
        "--output", type=Path, default=Path("/tmp/mujoco-palm-campaign.json")
    )
    parser.add_argument(
        "--approach-ratios", type=float, nargs="+", default=(0.2, 0.5, 0.8)
    )
    parser.add_argument(
        "--twist-degrees",
        type=float,
        nargs="+",
        default=(15.0, 30.0, 45.0, 60.0, 75.0, 90.0),
    )
    parser.add_argument("--minimum-gap-m", type=float, default=0.10)
    parser.add_argument("--collision-margin-m", type=float, default=0.005)
    parser.add_argument("--cycles", type=int, default=3)
    return parser.parse_args()


def main() -> int:
    args = _arguments()
    sweep_specs = build_mujoco_palm_sweep_specs(
        approach_ratios=args.approach_ratios,
        twist_angles_rad=np.deg2rad(args.twist_degrees),
    )

    import igris_c_sdk as sdk
    from igris_pyroki.solver import BimanualIK

    factory = sdk.ChannelFactory()
    factory.Init(
        0,
        args.namespace,
        Path(args.cyclonedds_xml).read_text(encoding="utf-8"),
    )
    qos = sdk.QosProfile.SensorData()
    received = threading.Event()
    snapshot: dict[str, tuple[float, ...]] = {}

    def on_state(message) -> None:
        snapshot["q"] = tuple(float(joint.q()) for joint in message.joint_state())
        snapshot["imu"] = tuple(float(value) for value in message.imu_state().quaternion())
        received.set()

    subscriber = sdk.LowStateSubscriber(factory, "rt/lowstate", qos)
    if not subscriber.init(on_state):
        raise RuntimeError("LowState subscriber initialization failed")
    if not received.wait(10.0):
        raise TimeoutError("no LowState received from MuJoCo")

    start_q = np.asarray(snapshot["q"], dtype=np.float64)
    sequence = time.time_ns() // 1_000_000
    ik = BimanualIK()

    def receive_line(connection: socket.socket) -> str:
        buffer = b""
        while b"\n" not in buffer:
            buffer += connection.recv(65536)
        return buffer.split(b"\n", 1)[0].decode() + "\n"

    def request(connection: socket.socket, mode: PalmMode, gap: float, angle: float):
        nonlocal sequence
        sequence += 1
        now = time.monotonic()
        state = StateMessage(2, sequence, now, tuple(start_q), snapshot["imu"])
        connection.sendall(state.to_json_line().encode())
        sequence += 1
        control = ControlMessage(2, sequence, now, mode, gap, angle)
        started = time.monotonic()
        connection.sendall(control.to_json_line().encode())
        target = parse_worker_response(receive_line(connection))
        return target, (time.monotonic() - started) * 1000.0

    def path_result(source_q: np.ndarray, arm_q: tuple[float, ...]):
        target_q = np.array(source_q, copy=True)
        target_q[15:29] = np.asarray(arm_q, dtype=np.float64)
        collision = ik.check_self_collision_path(source_q, target_q)
        return target_q, collision

    sweep_payload = []
    sweep_results = []
    execution_stages = []
    selected_payload = None
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(30.0)
        connection.connect(args.socket_path)

        facing, facing_ms = request(
            connection, PalmMode.PALM_FACING, args.minimum_gap_m, 0.0
        )
        if not facing.valid:
            raise RuntimeError(f"facing failed: {facing.reason}")
        facing_q, facing_path = path_result(start_q, facing.arm_q)

        for ratio in args.approach_ratios:
            gap = facing.approach_max_m - ratio * (
                facing.approach_max_m - args.minimum_gap_m
            )
            approach, approach_ms = request(
                connection, PalmMode.PALM_APPROACH, gap, 0.0
            )
            if approach.valid:
                approach_q, approach_path = path_result(facing_q, approach.arm_q)
            else:
                approach_q, approach_path = facing_q, None

            for spec in (item for item in sweep_specs if item.approach_ratio == ratio):
                twist, twist_ms = request(
                    connection,
                    PalmMode.PALM_TWIST,
                    gap,
                    spec.twist_angle_rad,
                )
                twist_path = None
                if approach.valid and twist.valid:
                    _twist_q, twist_path = path_result(approach_q, twist.arm_q)
                paths = [facing_path, approach_path, twist_path]
                collision_free = all(
                    path is not None and path.collision_free for path in paths
                )
                clearance = min(
                    (
                        path.min_collision_distance_m
                        for path in paths
                        if path is not None
                    ),
                    default=float("-inf"),
                )
                valid = facing.valid and approach.valid and twist.valid
                result = MujocoPalmSweepResult(
                    spec, valid, collision_free, float(clearance)
                )
                sweep_results.append(result)
                sweep_payload.append(
                    {
                        "name": spec.name,
                        "approach_ratio": ratio,
                        "twist_degrees": float(np.rad2deg(spec.twist_angle_rad)),
                        "valid": valid,
                        "reason": (
                            facing.reason or approach.reason or twist.reason
                        ),
                        "collision_free": collision_free,
                        "min_collision_distance_m": float(clearance),
                        "solve_ms": {
                            "facing": facing_ms,
                            "approach": approach_ms,
                            "twist": twist_ms,
                        },
                    }
                )

        selected = select_aggressive_symmetric_case(
            sweep_results,
            collision_margin_m=args.collision_margin_m,
        )
        selected_payload = {
            "approach_ratio": selected.approach_ratio,
            "twist_degrees": float(np.rad2deg(selected.twist_angle_rad)),
        }

        cycle_specs = build_mujoco_palm_cycle_specs(
            approach_max_m=facing.approach_max_m,
            approach_ratio=selected.approach_ratio,
            twist_angle_rad=selected.twist_angle_rad,
            minimum_gap_m=args.minimum_gap_m,
            cycles=args.cycles,
        )
        previous_q = np.array(start_q, copy=True)
        for spec in cycle_specs:
            target, solve_ms = request(
                connection,
                PalmMode[spec.mode],
                spec.approach_gap_m,
                spec.twist_angle_rad,
            )
            if target.valid:
                target_q, collision = path_result(previous_q, target.arm_q)
                previous_q = target_q
                collision_free = collision.collision_free
                clearance = collision.min_collision_distance_m
            else:
                collision_free = False
                clearance = float("-inf")
            execution_stages.append(
                {
                    "name": spec.name,
                    "valid": target.valid,
                    "reason": target.reason,
                    "arm_q": list(target.arm_q),
                    "solve_ms": solve_ms,
                    "collision_free": collision_free,
                    "min_collision_distance_m": float(clearance),
                }
            )

    execution_valid = all(
        stage["valid"]
        and stage["collision_free"]
        and stage["min_collision_distance_m"] >= args.collision_margin_m
        for stage in execution_stages
    )
    result = {
        "valid": execution_valid,
        "namespace": args.namespace,
        "captured_q": list(start_q),
        "approach_max_m": facing.approach_max_m,
        "collision_margin_m": args.collision_margin_m,
        "requested": {
            "approach_ratios": list(args.approach_ratios),
            "twist_degrees": list(args.twist_degrees),
            "cycles": args.cycles,
        },
        "selected": selected_payload,
        "sweep": sweep_payload,
        "stages": execution_stages,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    subscriber.stop()
    factory.Release()
    return 0 if execution_valid else 2


if __name__ == "__main__":
    raise SystemExit(main())
