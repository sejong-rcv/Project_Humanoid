#!/usr/bin/env python3
"""Offline elbow-out replanning for the quarantined left calibration pose.

No Robot object, DDS writer, service call, or hardware command is created.
The old wrist pose is retained as the IK objective, while several outward
left-elbow branches and two-segment joint-space routes are screened with the
same PyRoki collision model used by igris-core's optional safety layer.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import jax.numpy as jnp
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PYROKI_ROOT = Path("/home/tjkim/workspaces/Project2026.Humanoid/igris/igris_pyroki")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(PYROKI_ROOT / "src"))

from expand_left_near import Geometry, URDF_NAMES, detect_board
from igris_pyroki import BimanualIK, SolverConfig


DEFAULT_BANK = ROOT / "artifacts/left_calibration_pose_bank_20260912/pose_bank.json"
DEFAULT_REFERENCE = ROOT / "artifacts/left_near_expansion_20260910/reference.json"
DEFAULT_POOL = ROOT / "artifacts/left_calibration_information_20260910/search_pool.json"
DEFAULT_OUTPUT = ROOT / "artifacts/left_calibration_elbow_out_20260913"
TARGET_POSE_ID = "fit_primary_02"
LEFT_ARM = tuple(range(15, 22))
NECK = (29, 30)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collision_distance(ik: BimanualIK, q_sdk: np.ndarray) -> float:
    q_pyroki = ik.to_pyroki(q_sdk)
    distances = np.asarray(
        ik.collision.compute_self_collision_distance(ik.robot, jnp.asarray(q_pyroki)),
        dtype=float,
    )
    return float(np.min(distances)) if distances.size else float("inf")


def screen_segment(ik: BimanualIK, start: np.ndarray, goal: np.ndarray, samples: int) -> dict:
    distances = []
    for progress in np.linspace(0.0, 1.0, samples):
        q = start + progress * (goal - start)
        distances.append(collision_distance(ik, q))
    index = int(np.argmin(distances))
    return {
        "samples": samples,
        "minimum_self_collision_distance_m": distances[index],
        "minimum_at_progress": float(np.linspace(0.0, 1.0, samples)[index]),
        "start_distance_m": distances[0],
        "end_distance_m": distances[-1],
    }


def mujoco_board_segment(g: Geometry, start: np.ndarray, goal: np.ndarray, samples: int) -> dict:
    minimum = float("inf")
    worst = None
    for progress in np.linspace(0.0, 1.0, samples):
        g.fk(start + progress * (goal - start))
        for mounted in g.plan["mounted_cad_ids"]:
            for obstacle in g.plan["obstacle_geom_ids"]:
                distance = float(mujoco.mj_geomDistance(g.m, g.d, mounted, obstacle, 0.2, None))
                if distance < minimum:
                    minimum = distance
                    worst = {
                        "progress": float(progress),
                        "mounted_geom": g.m.geom(mounted).name,
                        "obstacle_geom": g.m.geom(obstacle).name,
                        "obstacle_body": g.m.body(g.m.geom_bodyid[obstacle]).name,
                    }
    return {
        "samples": samples,
        "minimum_mounted_board_distance_m": minimum,
        "worst": worst,
    }


def render_endpoint(g: Geometry, q: np.ndarray, output: Path) -> dict:
    renderer = mujoco.Renderer(g.m, 480, 640)
    options = mujoco.MjvOption()
    options.sitegroup[:] = 0
    try:
        g.fk(q)
        renderer.update_scene(g.d, camera="d435_rgb", scene_option=options)
        rgb = renderer.render().copy()
    finally:
        renderer.close()
    encoded = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))[1].tobytes()
    detection, annotated = detect_board(encoded)
    output.write_bytes(annotated)
    return {
        "render": str(output),
        "detected_charuco_corners": detection["corner_count"],
        "frame_metric": g.metric(q),
    }


def render_external(g: Geometry, q: np.ndarray, output: Path) -> str:
    renderer = mujoco.Renderer(g.m, 480, 640)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = [0.08, 0.0, 0.78]
    camera.distance = 2.05
    camera.azimuth = 150.0
    camera.elevation = -8.0
    try:
        g.fk(q)
        renderer.update_scene(g.d, camera=camera)
        rgb = renderer.render().copy()
    finally:
        renderer.close()
    cv2.imwrite(str(output), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return str(output)


def elbow_point(ik: BimanualIK, q: np.ndarray) -> np.ndarray:
    names = ik.robot.links.names
    index = names.index("l_forearm")
    fk = np.asarray(ik.robot.forward_kinematics(jnp.asarray(ik.to_pyroki(q))))
    return np.asarray(fk[index, 4:], dtype=float)


def load_problem(bank_path: Path, reference_path: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    bank = json.loads(bank_path.read_text())
    reference = json.loads(reference_path.read_text())
    source = next(
        row
        for role in bank["roles"].values()
        for row in role
        if row["id"] == TARGET_POSE_ID
    )
    home = np.asarray(reference["home_low_start_q"], dtype=float)
    old = home.copy()
    for name, value in source["joints_rad"].items():
        old[URDF_NAMES.index(name)] = float(value)
    return home, old, source


def joint_record(q: np.ndarray) -> dict:
    return {URDF_NAMES[index]: float(q[index]) for index in (*LEFT_ARM, *NECK)}


def nominal_duration_s(start: np.ndarray, goal: np.ndarray) -> float:
    # Same conservative peak-velocity relation used by the calibration runner.
    moving = np.asarray((*LEFT_ARM, *NECK), dtype=int)
    return max(6.0, float(1.875 * np.max(np.abs(goal[moving] - start[moving])) / 0.15))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, default=DEFAULT_BANK)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--pool", type=Path, default=DEFAULT_POOL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--samples-per-segment", type=int, default=401)
    parser.add_argument("--required-self-margin-mm", type=float, default=15.0)
    parser.add_argument("--required-board-margin-mm", type=float, default=10.0)
    args = parser.parse_args()
    if args.samples_per_segment < 101:
        parser.error("--samples-per-segment must be at least 101")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    required_self = args.required_self_margin_mm / 1000.0
    required_board = args.required_board_margin_mm / 1000.0

    home, old, source = load_problem(args.bank.resolve(), args.reference.resolve())
    config = SolverConfig(
        arm_rest_weight=0.35,
        collision_margin_m=required_self,
        collision_weight=12.0,
        max_position_error_m=0.008,
        max_orientation_error_rad=0.08,
    )
    ik = BimanualIK(config=config)
    geometry = Geometry()
    old_hands = ik.forward(old)
    home_hands = ik.forward(home)
    old_endpoint_distance = collision_distance(ik, old)
    old_direct = screen_segment(ik, home, old, args.samples_per_segment)

    # Positive left shoulder roll moves the upper arm away from the torso in
    # this model.  The elbow seed is also opened relative to the old -1.885 rad
    # target before solving the same wrist pose.
    shoulder_roll_seeds = np.deg2rad([20.0, 28.0, 36.0, 44.0])
    elbow_pitch_seeds = np.deg2rad([-55.0, -70.0, -85.0])
    shoulder_yaw_seeds = np.deg2rad([-15.0, -30.0, -45.0])
    raw = []
    unique = []
    for roll in shoulder_roll_seeds:
        for elbow in elbow_pitch_seeds:
            for yaw in shoulder_yaw_seeds:
                seed = old.copy()
                seed[16] = roll
                seed[17] = yaw
                seed[18] = elbow
                # The solve reads its arm rest pose from _last_q.
                ik._last_q = ik.to_pyroki(seed)
                solved = ik.solve(seed, old_hands.left, home_hands.right)
                q = np.array(solved.q_sdk, dtype=float, copy=True)
                q[22:29] = home[22:29]
                q[:15] = home[:15]
                q[29:31] = old[29:31]
                endpoint_distance = collision_distance(ik, q)
                achieved = ik.forward(q)
                position_error = float(np.linalg.norm(achieved.left.position - old_hands.left.position))
                orientation_error = float(BimanualIK._orientation_error(achieved.left.wxyz, old_hands.left.wxyz))
                entry = {
                    "source": "same_wrist_pose_ik",
                    "source_id": TARGET_POSE_ID,
                    "seed_deg": {
                        "l_shoulder_roll": float(np.rad2deg(roll)),
                        "l_shoulder_yaw": float(np.rad2deg(yaw)),
                        "l_elbow_pitch": float(np.rad2deg(elbow)),
                    },
                    "solver_success": solved.success,
                    "solver_reasons": list(solved.reasons),
                    "endpoint_self_collision_distance_m": endpoint_distance,
                    "wrist_position_delta_from_quarantined_m": position_error,
                    "wrist_orientation_delta_from_quarantined_deg": float(np.rad2deg(orientation_error)),
                    "q": q,
                }
                raw.append(entry)
                eligible = (
                    endpoint_distance >= required_self
                    and position_error <= 0.008
                    and orientation_error <= 0.08
                )
                if not eligible:
                    continue
                if any(np.linalg.norm(q[list(LEFT_ARM)] - item["q"][list(LEFT_ARM)]) < 0.03 for item in unique):
                    continue
                unique.append(entry)

    # The quarantined Cartesian wrist pose has no collision-free elbow-out IK
    # branch in this model.  Replace the endpoint with already rendered pool
    # poses whose upper arm is abducted and whose full endpoint clears PyRoki.
    same_wrist_count = len(unique)
    if not unique:
        pool = json.loads(args.pool.resolve().read_text())
        for row in pool:
            q = np.asarray(row["q"], dtype=float)
            shoulder_roll = float(q[16])
            if shoulder_roll < np.deg2rad(26.0):
                continue
            endpoint_distance = collision_distance(ik, q)
            if endpoint_distance < required_self:
                continue
            hands = ik.forward(q)
            position_delta = float(np.linalg.norm(hands.left.position - old_hands.left.position))
            orientation_delta = float(BimanualIK._orientation_error(hands.left.wxyz, old_hands.left.wxyz))
            unique.append({
                "source": "existing_rendered_pose_pool",
                "source_id": row["source_id"],
                "seed_deg": None,
                "solver_success": None,
                "solver_reasons": [],
                "endpoint_self_collision_distance_m": endpoint_distance,
                "wrist_position_delta_from_quarantined_m": position_delta,
                "wrist_orientation_delta_from_quarantined_deg": float(np.rad2deg(orientation_delta)),
                "source_visibility": row["visibility"],
                "q": q,
            })
        unique.sort(key=lambda item: item["endpoint_self_collision_distance_m"], reverse=True)

    trajectories = []
    # For each collision-free endpoint, search a distinct outward staging pose.
    for candidate_index, entry in enumerate(unique):
        endpoint = entry["q"]
        for staging_roll in np.deg2rad([28.0, 36.0, 44.0, 52.0]):
            for staging_elbow in np.deg2rad([-40.0, -55.0, -70.0]):
                staging = home.copy()
                staging[16] = staging_roll
                staging[17] = 0.5 * endpoint[17]
                staging[18] = staging_elbow
                staging[19:22] = 0.5 * endpoint[19:22]
                first = screen_segment(ik, home, staging, args.samples_per_segment)
                second = screen_segment(ik, staging, endpoint, args.samples_per_segment)
                minimum_self = min(
                    first["minimum_self_collision_distance_m"],
                    second["minimum_self_collision_distance_m"],
                )
                if minimum_self < required_self:
                    continue
                board_first = mujoco_board_segment(geometry, home, staging, args.samples_per_segment)
                board_second = mujoco_board_segment(geometry, staging, endpoint, args.samples_per_segment)
                minimum_board = min(
                    board_first["minimum_mounted_board_distance_m"],
                    board_second["minimum_mounted_board_distance_m"],
                )
                if minimum_self < required_self or minimum_board < required_board:
                    continue
                trajectories.append({
                    "id": f"elbow_out_{len(trajectories) + 1:02d}",
                    "source": entry["source"],
                    "source_id": entry["source_id"],
                    "source_seed_deg": entry["seed_deg"],
                    "wrist_position_delta_from_quarantined_m": entry["wrist_position_delta_from_quarantined_m"],
                    "wrist_orientation_delta_from_quarantined_deg": entry["wrist_orientation_delta_from_quarantined_deg"],
                    "endpoint_self_collision_distance_m": entry["endpoint_self_collision_distance_m"],
                    "endpoint_elbow_point_pelvis_m": elbow_point(ik, endpoint).tolist(),
                    "waypoints": [
                        {"name": "home", "joints_rad": joint_record(home)},
                        {"name": "elbow_out_staging", "joints_rad": joint_record(staging)},
                        {"name": "capture_pose", "joints_rad": joint_record(endpoint)},
                    ],
                    "segments": [
                        {"start": "home", "end": "elbow_out_staging", "nominal_duration_s": nominal_duration_s(home, staging), "pyroki": first, "mounted_board": board_first},
                        {"start": "elbow_out_staging", "end": "capture_pose", "nominal_duration_s": nominal_duration_s(staging, endpoint), "pyroki": second, "mounted_board": board_second},
                    ],
                    "return_route": [
                        {"start": "capture_pose", "end": "elbow_out_staging", "nominal_duration_s": nominal_duration_s(endpoint, staging)},
                        {"start": "elbow_out_staging", "end": "home", "nominal_duration_s": nominal_duration_s(staging, home)},
                    ],
                    "minimum_self_collision_distance_m": minimum_self,
                    "minimum_mounted_board_distance_m": minimum_board,
                    "q_endpoint": endpoint,
                })
                break
            if trajectories and trajectories[-1].get("q_endpoint") is endpoint:
                break

    # Greedy diversity after taking the route with the largest collision
    # margin.  Three nearly identical elbow branches add little calibration
    # information even if all are clear.
    selected = []
    remaining = list(trajectories)
    while remaining and len(selected) < 3:
        if not selected:
            chosen = max(remaining, key=lambda row: row["minimum_self_collision_distance_m"])
        else:
            def diversity(row):
                q = row["q_endpoint"]
                nearest = min(
                    np.linalg.norm(q[list((*LEFT_ARM, *NECK))] - prior["q_endpoint"][list((*LEFT_ARM, *NECK))])
                    for prior in selected
                )
                return nearest + 0.25 * row["minimum_self_collision_distance_m"]
            chosen = max(remaining, key=diversity)
        selected.append(chosen)
        remaining.remove(chosen)
    for index, row in enumerate(selected, 1):
        row["id"] = f"elbow_out_{index:02d}"
        endpoint = row.pop("q_endpoint")
        row["preview"] = render_endpoint(geometry, endpoint, output / f"{row['id']}_camera.jpg")
        row["external_view"] = render_external(geometry, endpoint, output / f"{row['id']}_external.jpg")
        row["accepted_offline"] = (
            row["minimum_self_collision_distance_m"] >= required_self
            and row["minimum_mounted_board_distance_m"] >= required_board
            and row["preview"]["detected_charuco_corners"] >= 8
        )

    report = {
        "kind": "OFFLINE_ELBOW_OUT_CALIBRATION_TRAJECTORY_CANDIDATES",
        "source_pose_id": TARGET_POSE_ID,
        "source_pose": source,
        "source_bank": {"path": str(args.bank.resolve()), "sha256": sha256(args.bank.resolve())},
        "source_reference": {"path": str(args.reference.resolve()), "sha256": sha256(args.reference.resolve())},
        "source_pool": {"path": str(args.pool.resolve()), "sha256": sha256(args.pool.resolve())},
        "old_endpoint_self_collision_distance_m": old_endpoint_distance,
        "old_endpoint_elbow_point_pelvis_m": elbow_point(ik, old).tolist(),
        "old_direct_route": old_direct,
        "required_self_collision_margin_m": required_self,
        "required_mounted_board_margin_m": required_board,
        "samples_per_segment": args.samples_per_segment,
        "seed_trials": len(raw),
        "same_wrist_pose_eligible_endpoints": same_wrist_count,
        "replacement_pool_eligible_endpoints": len(unique) if same_wrist_count == 0 else 0,
        "eligible_unique_endpoints": len(unique),
        "candidate_count": len(selected),
        "candidates": selected,
        "commands_sent": 0,
        "hardware_executed": False,
        "valid_for_live_execution": False,
        "limitations": [
            "PyRoki uses a seven-sphere self-collision approximation; it is not physical clearance proof.",
            "The mounted-board MuJoCo screen and PyRoki robot screen use different geometry models.",
            "Joint interpolation is discretely sampled, not continuous collision detection.",
            "The previous physical contact must be identified and the new route visually reviewed before any live command.",
            "A fresh measured start state is required before converting a candidate to an executable route.",
        ],
    }
    path = output / "trajectory_candidates.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=lambda value: value.tolist()) + "\n")
    print(json.dumps({
        "output": str(path),
        "old_endpoint_self_collision_distance_m": old_endpoint_distance,
        "eligible_unique_endpoints": len(unique),
        "candidate_count": len(selected),
        "candidates": [
            {
                "id": row["id"],
                "accepted_offline": row["accepted_offline"],
                "minimum_self_collision_distance_m": row["minimum_self_collision_distance_m"],
                "minimum_mounted_board_distance_m": row["minimum_mounted_board_distance_m"],
                "wrist_position_delta_from_quarantined_m": row["wrist_position_delta_from_quarantined_m"],
                "wrist_orientation_delta_from_quarantined_deg": row["wrist_orientation_delta_from_quarantined_deg"],
                "corners": row["preview"]["detected_charuco_corners"],
            }
            for row in selected
        ],
        "commands_sent": 0,
    }, indent=2))
    if not selected or not all(row["accepted_offline"] for row in selected):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
