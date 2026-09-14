#!/usr/bin/env python3
"""Plan a collision-gated elbow-up 80% palm approach for MuJoCo.

This process is read-only: it subscribes to LowState, solves candidate routes,
and writes arm waypoints consumable by ``mujoco_lowcmd_probe.py``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import threading

import numpy as np

from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.hand_ground_alignment import ELBOW_SDK_INDICES
from igris_pyroki.mujoco_lowcmd import (
    ARM_SLICE,
    MujocoElbowRouteResult,
    select_aggressive_elbow_route,
)
from igris_pyroki.palm_approach import solve_collision_aware_palm_approach
from igris_pyroki.palm_facing import solve_ground_aligned_facing_palms
from igris_pyroki.solver import BimanualIK
from igris_pyroki.wrist_orientation import WristAxisAlignmentIK, WristOrientationIK


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--namespace", default="igris_c_IG18_sim")
    parser.add_argument(
        "--cyclonedds-xml",
        default="/workspace/sim_local/.runtime/validation/cyclonedds_docker.xml",
    )
    parser.add_argument("--approach-ratio", type=float, default=0.8)
    parser.add_argument("--minimum-gap-m", type=float, default=0.10)
    parser.add_argument("--collision-margin-m", type=float, default=0.005)
    parser.add_argument(
        "--ground-source",
        choices=("identity", "lowstate"),
        default="identity",
        help="MuJoCo world-ground reference; lowstate is retained for diagnosis",
    )
    parser.add_argument(
        "--elbow-seed-degrees", type=float, nargs="+", default=(-60.0, -75.0, -90.0)
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/tmp/mujoco-elbow-approach-campaign.json"),
    )
    return parser.parse_args()


def _arm_motion(a: RobotConfiguration, b: RobotConfiguration) -> float:
    return float(np.linalg.norm(b.q_sdk[ARM_SLICE] - a.q_sdk[ARM_SLICE]))


def main() -> int:
    args = _arguments()
    if not 0.0 <= args.approach_ratio <= 1.0:
        raise ValueError("--approach-ratio must be within [0, 1]")

    import igris_c_sdk as sdk

    factory = sdk.ChannelFactory()
    factory.Init(
        0,
        args.namespace,
        Path(args.cyclonedds_xml).read_text(encoding="utf-8"),
    )
    received = threading.Event()
    snapshot: dict[str, tuple[float, ...]] = {}

    def on_state(message) -> None:
        snapshot["q"] = tuple(float(joint.q()) for joint in message.joint_state())
        snapshot["imu"] = tuple(float(v) for v in message.imu_state().quaternion())
        received.set()

    subscriber = sdk.LowStateSubscriber(
        factory, "rt/lowstate", sdk.QosProfile.SensorData()
    )
    if not subscriber.init(on_state):
        raise RuntimeError("LowState subscriber initialization failed")
    if not received.wait(10.0):
        raise TimeoutError("no LowState received from MuJoCo")

    start = RobotConfiguration.from_sdk(snapshot["q"])
    raw_imu = snapshot["imu"]
    imu = (1.0, 0.0, 0.0, 0.0) if args.ground_source == "identity" else raw_imu
    ground_ik = WristAxisAlignmentIK()
    facing_ik = WristOrientationIK()
    approach_ik = BimanualIK()
    payload_candidates = []
    candidates: list[MujocoElbowRouteResult] = []
    solved: dict[float, tuple[object, object]] = {}

    for seed_deg in args.elbow_seed_degrees:
        seed = float(seed_deg)
        facing = solve_ground_aligned_facing_palms(
            ground_ik,
            facing_ik,
            start,
            imu,
            elbow_pitch_rad=np.deg2rad((seed, seed)),
        )
        facing_path = approach_ik.check_self_collision_path(
            start, facing.configuration
        )
        route = solve_collision_aware_palm_approach(
            approach_ik,
            facing,
            approach_ratio=args.approach_ratio,
            minimum_gap_m=args.minimum_gap_m,
        )
        valid = bool(facing.success and route.success)
        collision_free = bool(
            facing_path.collision_free and route.mode != "blocked"
        )
        clearance = float(
            min(
                facing_path.min_collision_distance_m,
                route.min_collision_distance_m,
            )
        )
        motion = _arm_motion(start, facing.configuration) + route.total_arm_motion_rad
        result = MujocoElbowRouteResult(
            seed,
            valid,
            collision_free,
            clearance,
            motion,
        )
        candidates.append(result)
        solved[seed] = (facing, route)
        payload_candidates.append(
            {
                "elbow_seed_deg": seed,
                "facing_success": facing.success,
                "facing_reasons": list(facing.reasons),
                "route_mode": route.mode,
                "route_success": route.success,
                "elbow_outward_offset_m": route.elbow_outward_offset_m,
                "min_collision_distance_m": clearance,
                "total_arm_motion_rad": motion,
                "final_elbow_pitch_deg": np.rad2deg(
                    route.configuration.q_sdk[list(ELBOW_SDK_INDICES)]
                ).tolist(),
                "valid_for_execution": bool(
                    valid
                    and collision_free
                    and clearance >= args.collision_margin_m
                ),
            }
        )

    output = {
        "valid": False,
        "namespace": args.namespace,
        "approach_ratio": args.approach_ratio,
        "collision_margin_m": args.collision_margin_m,
        "captured_q": start.q_sdk.tolist(),
        "ground_source": args.ground_source,
        "imu_wxyz": list(imu),
        "raw_lowstate_imu_wxyz": list(raw_imu),
        "candidates": payload_candidates,
        "selected": None,
        "stages": [],
    }
    try:
        selected = select_aggressive_elbow_route(
            candidates,
            collision_margin_m=args.collision_margin_m,
        )
    except ValueError as exc:
        output["reason"] = str(exc)
    else:
        facing, route = solved[selected.elbow_seed_deg]
        forward = [("facing", facing.configuration)]
        if route.waypoint_configuration is not None:
            forward.append(("elbow_out_waypoint", route.waypoint_configuration))
        forward.append(("approach_80", route.configuration))
        reverse = []
        if route.waypoint_configuration is not None:
            reverse.append(("elbow_out_waypoint_return", route.waypoint_configuration))
        reverse.extend(
            (
                ("facing_return", facing.configuration),
                ("home_return", start),
            )
        )
        output["valid"] = True
        output["selected"] = {
            "elbow_seed_deg": selected.elbow_seed_deg,
            "route_mode": route.mode,
            "elbow_outward_offset_m": route.elbow_outward_offset_m,
            "min_collision_distance_m": selected.min_collision_distance_m,
            "total_arm_motion_rad": selected.total_arm_motion_rad,
        }
        output["stages"] = [
            {"name": name, "arm_q": cfg.q_sdk[ARM_SLICE].tolist()}
            for name, cfg in (*forward, *reverse)
        ]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2), flush=True)
    subscriber.stop()
    factory.Release()
    return 0 if output["valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
