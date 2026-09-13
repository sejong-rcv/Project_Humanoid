#!/usr/bin/env python3
"""Build a redundant offline calibration pose bank from saved noise trials."""
import argparse
import itertools
import json
import math
import os
from pathlib import Path
import sys

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import mujoco
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from expand_left_near import Geometry, MOVING, URDF_NAMES
from optimize_calibration_poses import MeasurementModel
from optimize_calibration_poses_noise import (
    configure_camera,
    load_color_camera,
    render_bgr,
    subset_information,
)
from igris_capture_control.capture_session import detect_board
from igris_capture_control.noise_aware_pose import (
    NoiseProfile,
    degrade_render,
    robust_set_metrics,
    select_robust_pose_set,
)

NOISE_ROOT = ROOT / "artifacts/left_calibration_noise_aware_20260912"
DEFAULT_PLAN = NOISE_ROOT / "optimized_plan_v2.json"
DEFAULT_STATS = NOISE_ROOT / "candidate_statistics.json"
DEFAULT_PROFILE = NOISE_ROOT / "noise_profile.json"
DEFAULT_REFERENCE = ROOT / "artifacts/left_near_expansion_20260910/reference.json"
DEFAULT_OBSERVATIONS = ROOT / "artifacts/igris_core_calibration/trial_left_info_05_20260912_1920_stable/post_hold_observation"
DEFAULT_OUTPUT = ROOT / "artifacts/left_calibration_pose_bank_20260912"


def reconstruct_information(plan, stats, pool, model, camera):
    count, scenarios = len(pool), plan["scenario_count"]
    infos = np.zeros((count, scenarios, 12, 12), dtype=float)
    valid = np.zeros((count, scenarios), dtype=bool)
    for candidate_index, row in enumerate(pool):
        q = np.asarray(row["q"], dtype=float)
        for scenario, trial in enumerate(stats[candidate_index]["scenario_results"]):
            if not trial["valid"]:
                continue
            rng = np.random.default_rng(np.random.SeedSequence([
                plan["seed"], candidate_index, scenario,
            ]))
            noisy_q = q.copy()
            noisy_q[MOVING] += rng.normal(0, np.deg2rad(0.1), len(MOVING))
            infos[candidate_index, scenario] = subset_information(
                model, noisy_q, trial["corner_ids"], camera,
            )
            valid[candidate_index, scenario] = True
    return infos, valid


def choose_validation(pool, valid, excluded, count=3, min_valid_rate=0.9):
    eligible = [i for i in range(len(pool))
                if i not in excluded and valid[i].mean() >= min_valid_rate]
    g = Geometry()
    rotations = []
    for row in pool:
        _, rotation = g.fk(np.asarray(row["q"]))
        rotations.append(rotation.copy())
    best = None
    for chosen in itertools.combinations(eligible, count):
        counts = valid[list(chosen)].sum(axis=0)
        angles = [float(np.rad2deg(np.linalg.norm(
            Rotation.from_matrix(rotations[a].T @ rotations[b]).as_rotvec()
        ))) for a, b in itertools.combinations(chosen, 2)]
        key = (int(counts.min()), float(np.mean(counts >= 2)),
               float(np.mean(counts)), min(angles), sum(angles))
        if best is None or key > best[0]:
            best = (key, list(chosen), angles, counts)
    if best is None:
        raise ValueError("No held-out validation set satisfies visibility gate")
    return best[1], {
        "valid_pose_count_min": int(best[3].min()),
        "probability_at_least_2": float(np.mean(best[3] >= 2)),
        "pairwise_board_angles_deg": best[2],
    }


def make_pose(role, order, index, row, stat):
    return {
        "id": f"{role}_{order:02d}",
        "role": role,
        "source_id": row["source_id"],
        "joints_rad": dict(zip(URDF_NAMES, row["q"], strict=True)),
        "noise_valid_rate": stat["valid_rate"],
        "corner_median": stat["corner_median"],
        "corner_p10": stat["corner_p10"],
        "anchor_to_target": row["anchor_to_target"],
        "home_to_target": row["home_to_target"],
        "hardware_approved": False,
        "valid_for_calibration": False,
        "pool_index": index,
    }


def save_contact_sheet(output, role_indices, pool, profile, plan, camera, g):
    renderer = mujoco.Renderer(g.m, camera["image_height"], camera["image_width"])
    options = mujoco.MjvOption()
    options.sitegroup[:] = 0
    tiles = []
    colors = {"fit_primary": (24, 94, 63), "fit_fallback": (151, 92, 10),
              "heldout_validation": (53, 79, 140)}
    try:
        for role, indices in role_indices:
            for order, index in enumerate(indices, 1):
                q = np.asarray(pool[index]["q"], dtype=float)
                rng = np.random.default_rng(np.random.SeedSequence([plan["seed"], index, 0]))
                q[MOVING] += rng.normal(0, np.deg2rad(0.1), len(MOVING))
                jpeg = degrade_render(render_bgr(g, renderer, options, q), rng, profile)
                _, annotated = detect_board(jpeg)
                image = cv2.imdecode(np.frombuffer(annotated, np.uint8), cv2.IMREAD_COLOR)
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                tile = Image.new("RGB", (320, 266), "white")
                tile.paste(Image.fromarray(image).resize((320, 240)), (0, 26))
                ImageDraw.Draw(tile).text(
                    (6, 7), f"{role} {order:02d} | {pool[index]['source_id']}",
                    fill=colors[role],
                )
                tiles.append(tile)
    finally:
        renderer.close()
    sheet = Image.new("RGB", (1280, math.ceil(len(tiles) / 4) * 266), (230, 232, 235))
    for i, tile in enumerate(tiles):
        sheet.paste(tile, ((i % 4) * 320, (i // 4) * 266))
    sheet.save(output / "pose_bank_views.jpg", quality=95)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--stats", type=Path, default=DEFAULT_STATS)
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--observations", type=Path, default=DEFAULT_OBSERVATIONS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")

    plan = json.loads(args.plan.read_text())
    stats = json.loads(args.stats.read_text())
    profile_record = json.loads(args.profile.read_text())
    profile = NoiseProfile(**profile_record["noise"])
    pool = json.loads(Path(plan["pool"]).read_text())
    camera = load_color_camera(next(args.observations.glob("sample_*/calibration.json")))
    g = Geometry()
    configure_camera(g, camera)
    reference = json.loads(args.reference.read_text())
    anchor = np.asarray(reference["anchor_command_q"], dtype=float)
    model = MeasurementModel(g, anchor)
    infos, valid = reconstruct_information(plan, stats, pool, model, camera)

    bank = select_robust_pose_set(infos, valid, budget=12, min_valid_rate=0.90)
    local_primary = select_robust_pose_set(
        infos[bank], valid[bank], budget=8, min_valid_rate=0.0,
    )
    primary = [bank[i] for i in local_primary]
    fallback = [i for i in bank if i not in primary]
    validation, validation_metrics = choose_validation(pool, valid, set(bank))

    primary_metrics = robust_set_metrics(infos, valid, primary, min_required=6)
    full_fit_metrics = robust_set_metrics(infos, valid, bank, min_required=6)
    if primary_metrics["valid_pose_count_min"] < 6:
        raise RuntimeError("Primary set does not preserve six valid poses in every scenario")
    if full_fit_metrics["valid_pose_count_min"] < 10:
        raise RuntimeError("Redundant fit bank does not preserve ten valid poses in every scenario")
    if validation_metrics["valid_pose_count_min"] < 2:
        raise RuntimeError("Validation set does not preserve two valid poses in every scenario")

    role_indices = [
        ("fit_primary", primary),
        ("fit_fallback", fallback),
        ("heldout_validation", validation),
    ]
    poses = {
        role: [make_pose(role, order, index, pool[index], stats[index])
               for order, index in enumerate(indices, 1)]
        for role, indices in role_indices
    }
    result = {
        "kind": "REDUNDANT_NOISE_AWARE_CALIBRATION_POSE_BANK",
        "roles": poses,
        "policy": {
            "collect_primary_until": "all 8 attempted or 6 admissible poses obtained",
            "use_fallback_when": "fewer than 6 primary poses are admissible",
            "fit_minimum_unique_poses": 6,
            "validation_minimum_unique_poses": 2,
            "do_not_tune_from_validation_residuals": True,
            "per_pose_gate": "3 frames, median corners >=12, PnP RMS <=1.5 px",
        },
        "simulated_guarantee": {
            "scenario_count": plan["scenario_count"],
            "individual_pose_min_valid_rate": 0.90,
            "primary_8": primary_metrics,
            "fit_bank_12": full_fit_metrics,
            "validation_3": validation_metrics,
            "meaning": "All saved noise scenarios satisfy the listed counts; not a physical guarantee",
        },
        "source_noise_plan": str(args.plan),
        "source_noise_profile": str(args.profile),
        "commands_sent": 0,
        "automatic_execution": False,
        "hardware_approved": False,
        "valid_for_calibration": False,
        "limitations": [
            "The noise profile is seeded by three post-Hold frames at one pose",
            "Simulation cannot guarantee physical calibration success",
            "Fresh robot state and newly screened paths are required before any future live execution",
        ],
    }
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "pose_bank.json").write_text(json.dumps(result, indent=2) + "\n")
    save_contact_sheet(args.output, role_indices, pool, profile, plan, camera, g)
    readme = f"""# Prebuilt calibration pose bank

No robot command was sent.

- fit primary: 8 poses; every one of {plan['scenario_count']} noise scenarios kept at least {primary_metrics['valid_pose_count_min']} valid poses
- fit fallback: 4 additional poses; the full fit bank kept at least {full_fit_metrics['valid_pose_count_min']} valid poses
- held-out validation: 3 poses; every scenario kept all {validation_metrics['valid_pose_count_min']} poses
- each pose has simulated valid rate at least 90%

Use six or more admissible primary/fallback poses for fitting. Keep validation
poses separate and do not change them after looking at their residuals.

This is a simulation guarantee only, not a physical guarantee. The plan remains
`hardware_approved=false` and `valid_for_calibration=false`.
"""
    (args.output / "README.md").write_text(readme)
    print(json.dumps({
        "output": str(args.output),
        "fit_primary": [pool[i]["source_id"] for i in primary],
        "fit_fallback": [pool[i]["source_id"] for i in fallback],
        "heldout_validation": [pool[i]["source_id"] for i in validation],
        "primary_min_valid": primary_metrics["valid_pose_count_min"],
        "full_fit_min_valid": full_fit_metrics["valid_pose_count_min"],
        "validation_min_valid": validation_metrics["valid_pose_count_min"],
        "commands_sent": 0,
    }, indent=2))


if __name__ == "__main__":
    main()
