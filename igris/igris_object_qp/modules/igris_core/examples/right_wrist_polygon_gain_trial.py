"""Test right-wrist PJS tracking across the deployed safe polygon; no hand control."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
from pathlib import Path

import numpy as np

from igris_core import Robot
from igris_core.core.joints import URDF_JOINT_NAMES
from igris_core.safe_set import ManufacturerSafeSet
from right_arm_gain_trial import BimanualIK, _solve_poses


WRIST_AXES = (26, 27, 28)


def _distance_to_edges(point, vertices) -> float:
    point = np.asarray(point, dtype=float)
    distances = []
    for first, second in zip(vertices, vertices[1:] + vertices[:1]):
        a = np.asarray(first, dtype=float)
        b = np.asarray(second, dtype=float)
        edge = b - a
        u = float(np.clip(np.dot(point - a, edge) / np.dot(edge, edge), 0.0, 1.0))
        distances.append(float(np.linalg.norm(point - (a + u * edge))))
    return min(distances)


def _test_points(polygon, radial_fraction: float) -> list[dict]:
    vertices = np.asarray(polygon.vertices, dtype=float)
    center = np.mean(vertices, axis=0)
    points = [{"name": "center", "yaw": 0.0, "roll": center[0], "pitch": center[1]}]
    for index, vertex in enumerate(vertices):
        point = center + radial_fraction * (vertex - center)
        points.append({
            "name": f"radial_{index}", "yaw": 0.0,
            "roll": float(point[0]), "pitch": float(point[1]),
        })
    points.extend([
        {"name": "yaw_negative", "yaw": -0.40, "roll": center[0], "pitch": center[1]},
        {"name": "yaw_positive", "yaw": 0.40, "roll": center[0], "pitch": center[1]},
    ])
    return points


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--config", default="profiles/ig17.shoulder_roll.toml")
    parser.add_argument("--kp", type=float, default=60.0)
    parser.add_argument("--yaw-kp", type=float)
    parser.add_argument("--roll-kp", type=float)
    parser.add_argument("--pitch-kp", type=float)
    parser.add_argument("--kd", type=float, default=3.0)
    parser.add_argument("--radial-fraction", type=float, default=0.70)
    parser.add_argument("--hold", type=float, default=2.5)
    parser.add_argument("--critical-only", action="store_true")
    parser.add_argument("--output-dir", default="runs")
    args = parser.parse_args()
    selected_kp = {
        26: args.yaw_kp if args.yaw_kp is not None else args.kp,
        27: args.roll_kp if args.roll_kp is not None else args.kp,
        28: args.pitch_kp if args.pitch_kp is not None else args.kp,
    }
    if not all(0 < value <= 500 for value in selected_kp.values()) or not 0 < args.kd <= 5:
        parser.error("V4 gains require 0 < Kp <= 500 and 0 < Kd <= 5")
    if not 0.2 <= args.radial_fraction <= 0.85:
        parser.error("--radial-fraction must be within [0.2, 0.85]")
    if not 2.0 <= args.hold <= 5.0:
        parser.error("--hold must be within [2, 5] seconds")

    safe_set = ManufacturerSafeSet()
    polygon = safe_set.polygons[(4, "joint")].scaled(safe_set.coefficient)
    points = _test_points(polygon, args.radial_fraction)
    if args.critical_only:
        critical = {"center", "radial_0", "radial_1", "radial_5"}
        points = [point for point in points if point["name"] in critical]
    gains = {
        "r_shoulder_pitch": {"kp": 200.0, "kd": 5.0},
        "r_shoulder_roll": {"kp": 150.0, "kd": 5.0},
        "r_shoulder_yaw": {"kp": 150.0, "kd": 5.0},
        "r_elbow_pitch": {"kp": 250.0, "kd": 5.0},
        **{
            URDF_JOINT_NAMES[axis]: {"kp": selected_kp[axis], "kd": args.kd}
            for axis in WRIST_AXES
        },
    }
    result = {
        "kind": "right_wrist_pjs_polygon_gain_trial",
        "executed": False,
        "hand_control": "excluded",
        "commands_sent_to_hand": 0,
        "wrist_kp": {
            URDF_JOINT_NAMES[axis]: selected_kp[axis] for axis in WRIST_AXES
        },
        "wrist_kd": args.kd,
        "radial_fraction": args.radial_fraction,
        "hard_polygon_vertices": [list(vertex) for vertex in polygon.vertices],
        "test_points": points,
    }
    ik = BimanualIK()
    ik.warmup(ik.default_configuration())
    with Robot(
        config=args.config,
        gains=gains,
        kinematic_modes=[0, 0, 0, 0, 1],
        max_velocity_rad_s=0.20,
        max_session_excursion_rad=2.1,
        minimum_motion_duration_s=3.0,
        tracking_error_limit_rad=0.20,
        fixed_axis_drift_limit_rad=0.05,
    ) as robot:
        result["before"] = robot.status()
        if not args.execute:
            print(json.dumps(result, indent=2, ensure_ascii=False))
            return 0
        robot.initialize()
        robot.prepare(mode="low")
        ready = robot.status()
        middle_arm = _solve_poses(
            ik, np.asarray(ready["command_q"], dtype=float)
        )[1]
        result.update(ready=ready, arm_pose=middle_arm)
        with robot.motion(safety="none") as motion:
            # Preflight the complete arm pose and every wrist target before moving.
            planned = list(motion._current_q)
            for axis in range(22, 26):
                planned[axis] = middle_arm["q_right"][axis - 22]
            motion._validate_target(planned)
            for point in points:
                candidate = list(planned)
                candidate[26:29] = [point["yaw"], point["roll"], point["pitch"]]
                motion._validate_target(candidate)

            arm_targets = {
                URDF_JOINT_NAMES[axis]: middle_arm["q_right"][axis - 22]
                for axis in range(22, 26)
            }
            arm_delta = max(
                abs(arm_targets[URDF_JOINT_NAMES[axis]] - motion._current_q[axis])
                for axis in range(22, 26)
            )
            motion.servo(arm_targets, duration=max(3.0, 1.875 * arm_delta / 0.18))
            motion.wait(2.0)
            hold_segments = []
            for point in points:
                targets = {
                    "r_wrist_yaw": point["yaw"],
                    "r_wrist_roll": point["roll"],
                    "r_wrist_pitch": point["pitch"],
                }
                wrist_delta = max(
                    abs(targets[URDF_JOINT_NAMES[axis]] - motion._current_q[axis])
                    for axis in WRIST_AXES
                )
                motion.servo(targets, duration=max(3.0, 1.875 * wrist_delta / 0.15))
                motion.wait(args.hold)
                hold_segments.append((point, motion._segment_index))
            motion.return_to_start(duration=18.5)
            motion.wait(1.5)
            trace = list(motion.trace)
        result["after_hold"] = robot.status()

    measurements = []
    for point, segment in hold_segments:
        held = [sample for sample in trace if sample["segment"] == segment]
        settled = [sample for sample in held if sample["t"] >= held[-1]["t"] - 1.0]
        joints = []
        for axis in WRIST_AXES:
            errors = [x["q_cmd"][axis] - x["joint_q"][axis] for x in settled]
            all_errors = [x["q_cmd"][axis] - x["joint_q"][axis] for x in held]
            joints.append({
                "joint": URDF_JOINT_NAMES[axis],
                "mean_error_rad": float(np.mean(errors)),
                "max_abs_error_rad": float(np.max(np.abs(errors))),
                "hold_error_peak_to_peak_rad": float(np.ptp(all_errors)),
                "hold_max_abs_motor_speed_rad_s": float(
                    np.max([abs(x["motor_dq"][axis]) for x in held])
                ),
            })
        feedback_points = [(x["joint_q"][27], x["joint_q"][28]) for x in settled]
        measurements.append({
            **point,
            "command_polygon_margin_rad": _distance_to_edges(
                (point["roll"], point["pitch"]), polygon.vertices
            ),
            "minimum_feedback_polygon_margin_rad": min(
                _distance_to_edges(value, polygon.vertices) for value in feedback_points
            ),
            "feedback_inside_hard_polygon": all(polygon.contains(value) for value in feedback_points),
            "joints": joints,
        })
    result["measurements"] = measurements
    result["trace_samples"] = len(trace)
    result["executed"] = True
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / ("right_wrist_polygon_gain_trial_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".json")
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"output": str(path), "executed": True, "measurements": measurements}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
