"""Reach a declared virtual box with only the IG17 right arm.

The robot uses a custom hand that is not integrated with this controller, so
this experiment deliberately sends no manufacturer HandCmd messages.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

import jax.numpy as jnp
import numpy as np
from scipy.spatial.transform import Rotation

PYROKI_ROOT = Path(
    "/home/tjkim/workspaces/Project2026.Humanoid/igris/igris_pyroki"
)
sys.path.insert(0, str(PYROKI_ROOT / "src"))

from igris_pyroki import BimanualIK, Pose
from igris_core import Robot
from igris_core.core.joints import RIGHT_ARM_INDICES, URDF_JOINT_NAMES


TCP_OFFSET_HAND_M = np.array([0.040, 0.0, 0.145])
RIGHT_PALM_ROTATION = np.array(
    [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
)


def _wxyz(rotation: np.ndarray) -> np.ndarray:
    xyzw = Rotation.from_matrix(rotation).as_quat()
    return np.r_[xyzw[3], xyzw[:3]]


def _foot_height_in_pelvis(ik: BimanualIK, q_sdk: np.ndarray) -> float:
    q_pyroki = ik.to_pyroki(q_sdk)
    fk = np.asarray(ik.robot.forward_kinematics(jnp.asarray(q_pyroki)))
    indices = [ik.robot.links.names.index(name) for name in ("l_foot_original", "r_foot_original")]
    return float(np.mean(fk[indices, 6]))


def _solve_waypoints(ik: BimanualIK, q_start: np.ndarray) -> tuple[list[dict], dict]:
    feet_z = _foot_height_in_pelvis(ik, q_start)
    # The supplied 30 cm is the gap from the body to the near face. The box
    # depth is 150 mm, so its center is 375 mm forward. Height is interpreted
    # as the box center height above the feet.
    box_center = np.array([0.375, 0.0, feet_z + 0.86])
    half_width = 0.180 / 2.0
    targets = (
        ("ready", np.array([0.300, -0.240, box_center[2]]), 14.0),
        ("pregrasp", np.array([box_center[0], -0.170, box_center[2]]), 8.0),
        ("contact", np.array([box_center[0], -half_width, box_center[2]]), 8.0),
    )
    quaternion = _wxyz(RIGHT_PALM_ROTATION)
    left_target = ik.forward(q_start).left
    waypoints = []
    for name, tcp_target, duration_s in targets:
        # Solve every waypoint from the same measured posture. This selects the
        # collision-free branch at the contact point instead of carrying a
        # branch that folds the forearm into the torso.
        ik._last_q = ik.to_pyroki(q_start)
        root_target = tcp_target - RIGHT_PALM_ROTATION @ TCP_OFFSET_HAND_M
        result = ik.solve(q_start, left_target, Pose(root_target, quaternion))
        if not result.success:
            raise RuntimeError(f"{name} IK rejected: {', '.join(result.reasons)}")
        q_candidate = np.asarray(result.q_sdk, dtype=float).copy()
        q_candidate[:22] = q_start[:22]
        q_candidate[29:] = q_start[29:]
        achieved = ik.forward(q_candidate).right
        tcp_achieved = achieved.position + RIGHT_PALM_ROTATION @ TCP_OFFSET_HAND_M
        error = float(np.linalg.norm(tcp_achieved - tcp_target))
        if error > 0.008:
            raise RuntimeError(f"{name} TCP residual {error:.6f} m exceeds 8 mm")
        waypoints.append(
            {
                "name": name,
                "duration_s": duration_s,
                "tcp_target_m": tcp_target.tolist(),
                "tcp_achieved_m": tcp_achieved.tolist(),
                "tcp_error_m": error,
                "min_self_collision_distance_m": float(
                    result.diagnostics.min_collision_distance_m
                ),
                "q_right": q_candidate[22:29].tolist(),
            }
        )
    return waypoints, {
        "box_center_pelvis_m": box_center.tolist(),
        "box_size_m": [0.150, 0.180, 0.100],
        "feet_z_pelvis_m": feet_z,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="profiles/ig17.shoulder_roll.toml")
    parser.add_argument("--output-dir", default="runs")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    ik = BimanualIK()
    ik.warmup(ik.default_configuration())
    gains = {
        "r_shoulder_pitch": {"kp": 200.0, "kd": 5.0},
        "r_shoulder_roll": {"kp": 200.0, "kd": 5.0},
        "r_shoulder_yaw": {"kp": 200.0, "kd": 5.0},
        "r_elbow_pitch": {"kp": 200.0, "kd": 5.0},
        "r_wrist_yaw": {"kp": 120.0, "kd": 3.0},
        "r_wrist_roll": {"kp": 120.0, "kd": 3.0},
        "r_wrist_pitch": {"kp": 120.0, "kd": 3.0},
    }
    result = {
        "executed": False,
        "hand_control": "custom_not_integrated",
        "commands_sent_to_hand": 0,
    }
    with Robot(
        config=args.config,
        gains=gains,
        kinematic_modes=[0, 0, 0, 0, 1],
        max_velocity_rad_s=0.25,
        max_session_excursion_rad=1.95,
        minimum_motion_duration_s=3.0,
        tracking_error_limit_rad=0.18,
        fixed_axis_drift_limit_rad=0.05,
    ) as robot:
        result["before"] = robot.status()
        if not args.execute:
            waypoints, geometry = _solve_waypoints(
                ik, np.asarray(result["before"]["joint_q"], dtype=float)
            )
            result.update(geometry=geometry, waypoints=waypoints)
        else:
            if not result["before"]["initialized"] or not result["before"]["torque_on"]:
                robot.initialize()
            robot.prepare(mode="low")
            ready = robot.status()
            q_start = np.asarray(ready["joint_q"], dtype=float)
            waypoints, geometry = _solve_waypoints(ik, q_start)
            result.update(ready=ready, geometry=geometry, waypoints=waypoints)

            with robot.motion(safety="none") as motion:
                for waypoint in waypoints:
                    motion.servo(
                        {
                            URDF_JOINT_NAMES[index]: waypoint["q_right"][index - 22]
                            for index in RIGHT_ARM_INDICES
                        },
                        duration=waypoint["duration_s"],
                    )
                motion.wait(2.0)
                result["at_contact"] = robot.status()
                result["trace_samples"] = len(motion.trace)
            result["after_hold"] = robot.status()
            result["executed"] = True

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / ("right_virtual_box_grasp_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".json")
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"output": str(path), **result}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
