#!/usr/bin/env python3
"""Plan collision-checked palm stages from one captured MuJoCo LowState."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import socket
import threading
import time

import numpy as np

from igris_pyroki.mujoco_lowcmd import build_mujoco_palm_stage_specs
from tow3_relay.pyroki_protocol import (
    ControlMessage,
    PalmMode,
    StateMessage,
    parse_worker_response,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--namespace", default="igris_c_IG18_sim")
    parser.add_argument(
        "--cyclonedds-xml",
        default="/workspace/sim_local/.runtime/validation/cyclonedds_docker.xml",
    )
    parser.add_argument("--socket-path", default="/tmp/tow3-pyroki.sock")
    parser.add_argument("--output", type=Path, default=Path("/tmp/mujoco-facing.json"))
    parser.add_argument("--approach-ratio", type=float, default=0.0)
    parser.add_argument("--twist-degrees", type=float, default=0.0)
    args = parser.parse_args()

    import igris_c_sdk as sdk

    factory = sdk.ChannelFactory()
    factory.Init(
        0,
        args.namespace,
        Path(args.cyclonedds_xml).read_text(encoding="utf-8"),
    )
    qos = sdk.QosProfile.SensorData()
    received = threading.Event()
    snapshot = {}

    def on_state(message) -> None:
        snapshot["q"] = tuple(float(joint.q()) for joint in message.joint_state())
        snapshot["imu"] = tuple(float(value) for value in message.imu_state().quaternion())
        received.set()

    subscriber = sdk.LowStateSubscriber(factory, "rt/lowstate", qos)
    if not subscriber.init(on_state):
        raise RuntimeError("LowState subscriber initialization failed")
    if not received.wait(10.0):
        raise TimeoutError("no LowState received from MuJoCo")

    timestamp = time.monotonic()
    sequence = time.time_ns() // 1_000_000
    state = StateMessage(2, sequence, timestamp, snapshot["q"], snapshot["imu"])
    control = ControlMessage(
        2, sequence + 1, timestamp, PalmMode.PALM_FACING, 0.10, 0.0
    )
    if not 0.0 <= args.approach_ratio <= 1.0:
        raise ValueError("--approach-ratio must be within [0, 1]")

    def receive_line(connection: socket.socket) -> str:
        buffer = b""
        while b"\n" not in buffer:
            buffer += connection.recv(65536)
        return buffer.split(b"\n", 1)[0].decode() + "\n"

    solve_started = time.monotonic()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(30.0)
        connection.connect(args.socket_path)
        connection.sendall(state.to_json_line().encode())
        connection.sendall(control.to_json_line().encode())
        target = parse_worker_response(receive_line(connection))
        facing_solve_s = time.monotonic() - solve_started
        stages = [("facing", target, facing_solve_s)]
        if target.valid:
            stage_specs = build_mujoco_palm_stage_specs(
                approach_max_m=target.approach_max_m,
                approach_ratio=args.approach_ratio,
                twist_angle_rad=np.deg2rad(args.twist_degrees),
                minimum_gap_m=0.10,
            )
            for index, spec in enumerate(stage_specs[1:], start=2):
                request = ControlMessage(
                    2,
                    sequence + index,
                    time.monotonic(),
                    PalmMode[spec.mode],
                    spec.approach_gap_m,
                    spec.twist_angle_rad,
                )
                stage_started = time.monotonic()
                connection.sendall(request.to_json_line().encode())
                stage_target = parse_worker_response(receive_line(connection))
                stages.append(
                    (spec.name, stage_target, time.monotonic() - stage_started)
                )

    final_target = stages[-1][1]

    result = {
        "valid": all(stage.valid for _, stage, _ in stages),
        "reason": next((stage.reason for _, stage, _ in stages if not stage.valid), ""),
        "arm_q": list(final_target.arm_q),
        "approach_max_m": target.approach_max_m,
        "source_state_sequence": target.source_state_sequence,
        "stages": [
            {
                "name": name,
                "valid": stage.valid,
                "reason": stage.reason,
                "arm_q": list(stage.arm_q),
                "solve_ms": solve_s * 1000.0,
            }
            for name, stage, solve_s in stages
        ],
    }
    if result["valid"]:
        from igris_pyroki.solver import BimanualIK

        start_q = np.asarray(snapshot["q"], dtype=np.float64)
        previous_q = np.array(start_q, copy=True)
        ik = BimanualIK()
        collision_results = []
        for name, stage, _solve_s in stages:
            target_q = np.array(previous_q, copy=True)
            target_q[15:29] = np.asarray(stage.arm_q, dtype=np.float64)
            collision = ik.check_self_collision_path(previous_q, target_q)
            collision_results.append(
                {
                    "name": name,
                    "collision_free": collision.collision_free,
                    "min_collision_distance_m": collision.min_collision_distance_m,
                    "checked_samples": collision.checked_samples,
                    "first_blocked_fraction": collision.first_blocked_fraction,
                    "arm_max_delta_rad": float(
                        np.max(np.abs(target_q[15:29] - previous_q[15:29]))
                    ),
                }
            )
            previous_q = target_q
        result.update(
            {
                "collision_free": all(
                    item["collision_free"] for item in collision_results
                ),
                "min_collision_distance_m": min(
                    item["min_collision_distance_m"] for item in collision_results
                ),
                "collision_stages": collision_results,
            }
        )
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    subscriber.stop()
    factory.Release()
    return 0 if result["valid"] and result.get("collision_free") else 2


if __name__ == "__main__":
    raise SystemExit(main())
