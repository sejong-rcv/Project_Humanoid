"""Measure right-arm tracking at three increasing heights; no hand control."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import sys

import jax.numpy as jnp
import numpy as np
from scipy.spatial.transform import Rotation

PYROKI_ROOT = Path("/home/tjkim/workspaces/Project2026.Humanoid/igris/igris_pyroki")
sys.path.insert(0, str(PYROKI_ROOT / "src"))

from igris_pyroki import BimanualIK, Pose
from igris_core import Robot
from igris_core.core.joints import RIGHT_ARM_INDICES, URDF_JOINT_NAMES


HEIGHTS_M = (0.80, 0.95, 1.00)
TCP_XY_M = np.array([0.30, -0.22])
TCP_OFFSET_HAND_M = np.array([0.040, 0.0, 0.145])
RIGHT_PALM_ROTATION = np.array(
    [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
)


def _wxyz(rotation: np.ndarray) -> np.ndarray:
    xyzw = Rotation.from_matrix(rotation).as_quat()
    return np.r_[xyzw[3], xyzw[:3]]


def _solve_poses(ik: BimanualIK, q_start: np.ndarray) -> list[dict]:
    q_pyroki = ik.to_pyroki(q_start)
    fk = np.asarray(ik.robot.forward_kinematics(jnp.asarray(q_pyroki)))
    foot_indices = [
        ik.robot.links.names.index(name)
        for name in ("l_foot_original", "r_foot_original")
    ]
    feet_z = float(np.mean(fk[foot_indices, 6]))
    left_target = ik.forward(q_start).left
    quaternion = _wxyz(RIGHT_PALM_ROTATION)
    poses = []
    seed = q_start.copy()
    for height in HEIGHTS_M:
        tcp_target = np.array([TCP_XY_M[0], TCP_XY_M[1], feet_z + height])
        root_target = tcp_target - RIGHT_PALM_ROTATION @ TCP_OFFSET_HAND_M
        # Seed each higher pose from the previous solution so the solver stays
        # on one continuous elbow branch from HOME to the highest posture.
        ik._last_q = ik.to_pyroki(seed)
        solved = ik.solve(seed, left_target, Pose(root_target, quaternion))
        q_candidate = np.asarray(solved.q_sdk, dtype=float).copy()
        q_candidate[:22] = q_start[:22]
        q_candidate[29:] = q_start[29:]
        seed = q_candidate.copy()
        achieved = ik.forward(q_candidate).right
        tcp_achieved = achieved.position + RIGHT_PALM_ROTATION @ TCP_OFFSET_HAND_M
        residual = float(np.linalg.norm(tcp_achieved - tcp_target))
        hard_reasons = [reason for reason in solved.reasons if reason != "position_residual"]
        if hard_reasons:
            raise RuntimeError(f"IK at {height:.2f} m rejected: {', '.join(hard_reasons)}")
        if residual > 0.008:
            raise RuntimeError(f"IK residual at {height:.2f} m is {residual:.6f} m")
        # This trial identifies the four proximal arm joints.  Preserve the
        # measured HOME wrist coordinates instead of forcing an IK wrist pose
        # that may lie outside the deployed parallel-link safe polygon.
        q_candidate[26:29] = q_start[26:29]
        achieved_fixed_wrist = ik.forward(q_candidate).right
        fixed_xyzw = np.r_[
            achieved_fixed_wrist.wxyz[1:], achieved_fixed_wrist.wxyz[0]
        ]
        tcp_fixed_wrist = (
            achieved_fixed_wrist.position
            + Rotation.from_quat(fixed_xyzw).as_matrix() @ TCP_OFFSET_HAND_M
        )
        poses.append({
            "requested_height_above_feet_m": height,
            "achieved_height_above_feet_m": float(tcp_fixed_wrist[2] - feet_z),
            "tcp_target_pelvis_m": tcp_target.tolist(),
            "full_ik_tcp_error_m": residual,
            "min_self_collision_distance_m": float(
                solved.diagnostics.min_collision_distance_m
            ),
            "q_right": q_candidate[22:29].tolist(),
        })
    return poses


def _metrics(trace: list[dict], poses: list[dict], settle_s: float) -> list[dict]:
    rows = []
    # Every pose consists of one move segment followed by one hold segment.
    for pose_index, pose in enumerate(poses):
        hold_segment = 2 * pose_index + 2
        held = [sample for sample in trace if sample["segment"] == hold_segment]
        cutoff = held[-1]["t"] - settle_s
        settled = [sample for sample in held if sample["t"] >= cutoff]
        joints = []
        for axis in tuple(range(22, 26)):
            feedback_key = "motor_q"
            errors = [x["q_cmd"][axis] - x[feedback_key][axis] for x in settled]
            positions = [x[feedback_key][axis] for x in settled]
            speeds = [abs(x["motor_dq"][axis]) for x in settled]
            full_errors = [x["q_cmd"][axis] - x[feedback_key][axis] for x in held]
            full_speeds = [abs(x["motor_dq"][axis]) for x in held]
            joints.append({
                "axis": axis,
                "joint": URDF_JOINT_NAMES[axis],
                "mean_error_rad": float(np.mean(errors)),
                "max_abs_error_rad": float(np.max(np.abs(errors))),
                "position_peak_to_peak_rad": float(np.ptp(positions)),
                "max_abs_speed_rad_s": float(np.max(speeds)),
                "hold_error_peak_to_peak_rad": float(np.ptp(full_errors)),
                "hold_max_abs_speed_rad_s": float(np.max(full_speeds)),
            })
        rows.append({**pose, "joints": joints})
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="profiles/ig17.shoulder_roll.toml")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--arm-kp", type=float, required=True)
    parser.add_argument("--shoulder-pitch-kp", type=float)
    parser.add_argument("--shoulder-roll-kp", type=float)
    parser.add_argument("--shoulder-yaw-kp", type=float)
    parser.add_argument("--elbow-kp", type=float)
    parser.add_argument("--kd", type=float, default=5.0)
    parser.add_argument("--hold", type=float, default=3.0)
    parser.add_argument("--output-dir", default="runs")
    args = parser.parse_args()
    kp_values = [
        args.arm_kp,
        *[
            value for value in (
                args.shoulder_pitch_kp, args.shoulder_roll_kp,
                args.shoulder_yaw_kp, args.elbow_kp,
            ) if value is not None
        ],
    ]
    if not all(math.isfinite(x) for x in (*kp_values, args.kd)):
        parser.error("gains must be finite")
    if not all(0 < value <= 500 for value in kp_values):
        parser.error("Kp must be within the V4 encoded range (0, 500]")
    if not 0 < args.kd <= 5:
        parser.error("Kd must be within the V4 encoded range (0, 5]")
    if not 2 <= args.hold <= 6:
        parser.error("--hold must be within [2, 6] seconds")

    selected_kp = {
        22: args.shoulder_pitch_kp or args.arm_kp,
        23: args.shoulder_roll_kp or args.arm_kp,
        24: args.shoulder_yaw_kp or args.arm_kp,
        25: args.elbow_kp or args.arm_kp,
    }
    gains = {
        URDF_JOINT_NAMES[axis]: {"kp": selected_kp[axis], "kd": args.kd}
        for axis in range(22, 26)
    }
    result = {
        "kind": "right_arm_increasing_height_gain_trial",
        "executed": False,
        "hand_control": "excluded",
        "commands_sent_to_hand": 0,
        "gains": gains,
        "heights_above_feet_m": list(HEIGHTS_M),
    }
    ik = BimanualIK()
    ik.warmup(ik.default_configuration())
    with Robot(
        config=args.config,
        gains=gains,
        kinematic_modes=[0, 0, 0, 0, 1],
        max_velocity_rad_s=0.25,
        max_session_excursion_rad=2.1,
        minimum_motion_duration_s=3.0,
        tracking_error_limit_rad=0.20,
        fixed_axis_drift_limit_rad=0.05,
    ) as robot:
        result["before"] = robot.status()
        if not args.execute:
            print(json.dumps(result, indent=2, ensure_ascii=False))
            return 0
        # initialize() homes from STOP when the arm is not already confirmed HOME.
        robot.initialize()
        robot.prepare(mode="low")
        ready = robot.status()
        # Use the nominal HOME command as the IK reference.  The measured arm
        # already sags under gravity at HOME; feeding that sag back into IK
        # changes the planned pose and contaminates the tracking experiment.
        poses = _solve_poses(ik, np.asarray(ready["command_q"], dtype=float))
        result.update(ready=ready, poses=poses)
        with robot.motion(safety="none") as motion:
            # Validate every complete 31-axis target before the first motion,
            # so a later joint/polygon limit cannot strand a partial trial.
            for pose in poses:
                planned = list(motion._current_q)
                for axis in range(22, 26):
                    planned[axis] = pose["q_right"][axis - 22]
                motion._validate_target(planned)
            for pose in poses:
                targets = {
                    URDF_JOINT_NAMES[axis]: pose["q_right"][axis - 22]
                    for axis in range(22, 26)
                }
                max_delta = max(
                    abs(targets[URDF_JOINT_NAMES[axis]] - motion._current_q[axis])
                    for axis in range(22, 26)
                )
                duration = max(3.0, 1.875 * max_delta / 0.20)
                motion.servo(targets, duration=duration)
                motion.wait(args.hold)
            result["at_high_pose"] = robot.status()
            motion.return_to_start(duration=18.5)
            motion.wait(1.5)
            trace = list(motion.trace)
        result["after_hold"] = robot.status()
        result["metrics"] = _metrics(trace, poses, min(1.5, args.hold))
        result["trace_samples"] = len(trace)
        result["executed"] = True

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / (
        "right_arm_gain_trial_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".json"
    )
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    summary = {
        "output": str(output),
        "executed": result["executed"],
        "gains": gains,
        "metrics": result.get("metrics"),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
