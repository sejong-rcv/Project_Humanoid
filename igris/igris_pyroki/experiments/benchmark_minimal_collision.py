"""Matched-reset offline native-primitive approach probe. No SDK/DDS imports."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import jax
import numpy as np

from igris_pyroki.collision_editor import CollisionEnvelope
from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.hybrid_approach import HybridPalmApproach
from igris_pyroki.palm_facing import solve_ground_aligned_facing_palms
from igris_pyroki.solver import BimanualIK
from igris_pyroki.wrist_orientation import WristAxisAlignmentIK, WristOrientationIK


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primitives", type=Path, default=Path(
        "artifacts/collision_refit_2026-09-10/minimal_primitives.json"))
    parser.add_argument("--output", type=Path, default=Path(
        "artifacts/collision_refit_2026-09-10/minimal_benchmark.json"))
    parser.add_argument("--spheres", type=Path, default=Path(
        "artifacts/collision_refit_2026-09-10/baseline.json"))
    parser.add_argument("--start-pose", choices=("old_approach_start", "facing"),
                        default="old_approach_start")
    args = parser.parse_args()
    raw = args.primitives.read_bytes()
    payload = json.loads(raw)
    if payload["format"] not in ("igris_minimal_collision_preview_v1", "igris_minimal_collision_preview_v2"):
        raise ValueError("unexpected primitive file format")
    primitive_specs = payload["links"]
    sphere_raw = args.spheres.read_bytes()
    user_sphere_raw = Path("igris_collision_spheres.json").read_bytes()
    spheres = CollisionEnvelope.load_json(args.spheres).to_pyroki()
    folder = Path("artifacts/shoulder_probe_2026-09-10")
    source = json.loads((folder / "lowstate.json").read_text())
    old = json.loads((folder / "iterations.json").read_text())
    poses = json.loads(Path("artifacts/collision_refit_2026-09-10/report.json").read_text())["poses"]
    gpu = jax.devices("gpu")[0]
    jax.config.update("jax_default_device", jax.devices("cpu")[0])
    report = dict(hardware_commands=False, gpu=str(gpu),
        primitive_source=str(args.primitives),
        primitive_sha256=hashlib.sha256(raw).hexdigest(), primitives=primitive_specs,
        sphere_source=str(args.spheres),
        sphere_sha256=hashlib.sha256(sphere_raw).hexdigest(), spheres=spheres,
        source=str(folder / "lowstate.json"), start_q_sdk=poses[args.start_pose],
        start_pose=args.start_pose, transition_to_start_tested=False,
        source_imu_wxyz=source["imu_wxyz"], approach_ratio=old["failed_ratio"],
        candidates=16, detour_iterations=16, deadline_s=2., models={})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    def save():
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    # Identical captured hand reference for both models. Its generation is not
    # being evaluated here: all approach endpoints and paths are checked anew.
    ground, wrist = WristAxisAlignmentIK(), WristOrientationIK()
    for solver in (ground, wrist):
        solver.replace_collision_spheres(spheres)
    facing = solve_ground_aligned_facing_palms(
        ground, wrist, RobotConfiguration(source["captured_q"]), source["imu_wxyz"],
        elbow_pitch_rad=np.radians(old["elbows_deg"]))
    if not facing.success:
        raise RuntimeError(f"baseline facing reference unavailable: {facing.reasons}")
    start = RobotConfiguration(poses[args.start_pose])
    for label in ("baseline_spheres", "edited_native"):
        ik = BimanualIK()
        ik.replace_collision_spheres(spheres)
        if label == "edited_native":
            ik.replace_collision_primitives(primitive_specs)
        print(f"BEGIN {label}: preparing geometry and JIT", flush=True)
        preparation = time.perf_counter()
        ik.warmup(start)
        model = ik.collision
        count = model.geometry_count if label == "edited_native" else len(model._geom_to_link_idx)
        pairs = len(model.pair_links) if label == "edited_native" else len(model.active_idx_i)
        item = dict(geometry_count=count, active_pairs=pairs,
            pose_clearance_m={name: ik.minimum_self_collision_distance(RobotConfiguration(q))
                              for name, q in poses.items()}, runs=[])
        report["models"][label] = item
        if label == "edited_native":
            distances = np.asarray(model.compute_self_collision_distance(
                ik.robot, ik.to_pyroki(start)))
            item["start_nearest_pairs"] = [
                dict(links=model.pair_links[i], clearance_m=float(distances[i]))
                for i in np.argsort(distances)[:5]]
        print(f"GEOMETRY {label}: {item}", flush=True)
        planner = HybridPalmApproach(ik, candidate_count=16, max_iterations=16,
                                    deadline_s=300., device=gpu)
        planner.warmup()
        # One cold route covers target-dependent kernels too. Deadline remains
        # finite, but only the following warm requests use the 2-second gate.
        ik.reset(start)
        planner.solve(facing, approach_ratio=old["failed_ratio"], start_configuration=start)
        item["preparation_s"] = time.perf_counter() - preparation
        planner.deadline_s = 2.
        for repeat in range(2):
            ik.reset(start)
            t = time.perf_counter()
            try:
                route = planner.solve(facing, approach_ratio=old["failed_ratio"], start_configuration=start)
                row = dict(repeat=repeat, elapsed_s=time.perf_counter()-t,
                    success=route.success, mode=route.mode,
                    reasons=list(route.approach_solution.reasons),
                    clearance_m=route.min_collision_distance_m,
                    motion_rad=route.total_arm_motion_rad,
                    offset_m=route.elbow_outward_offset_m,
                    q_sdk=route.configuration.q_sdk.tolist(),
                    waypoint_q_sdk=None if route.waypoint_configuration is None
                        else route.waypoint_configuration.q_sdk.tolist(),
                    timing=asdict(route.timing))
                # Independent explicit path result for the accepted route.
                if route.success:
                    mid = route.waypoint_configuration or start
                    checks = [ik.check_self_collision_path(a, b) for a, b in
                              ((start, mid), (mid, route.configuration))]
                    row["rechecked_paths_free"] = all(c.collision_free for c in checks)
                    row["rechecked_clearance_m"] = min(c.min_collision_distance_m for c in checks)
                    assert row["rechecked_paths_free"]
            except TimeoutError as exc:
                row = dict(repeat=repeat, elapsed_s=time.perf_counter()-t,
                           success=False, mode="timeout", reasons=[str(exc)])
            item["runs"].append(row)
            save()
            print(label, {k: v for k, v in row.items()
                          if k not in ("q_sdk", "waypoint_q_sdk")}, flush=True)
    report["inputs_unchanged"] = (
        args.primitives.read_bytes() == raw
        and args.spheres.read_bytes() == sphere_raw
        and Path("igris_collision_spheres.json").read_bytes() == user_sphere_raw)
    save()
    print(f"COMPLETE {args.output}; inputs_unchanged={report['inputs_unchanged']}", flush=True)


if __name__ == "__main__":
    main()
