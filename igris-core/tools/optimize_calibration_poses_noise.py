#!/usr/bin/env python3
"""Offline noise-aware selection for the existing left calibration pose pool.

No DDS publisher, robot service, camera device, or existing plan is mutated.
Rendered images are passed through the production ChArUco detector and only
then contribute information to the robust set objective.
"""
import argparse
from dataclasses import replace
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
from optimize_calibration_poses import MeasurementModel, POINTS, inv, jacobian, perturb
from igris_capture_control.camera_calibration import board_pose
from igris_capture_control.capture_session import detect_board
from igris_capture_control.noise_aware_pose import (
    NoiseProfile,
    degrade_render,
    grayscale_metrics,
    robust_set_metrics,
    select_robust_pose_set,
)

DEFAULT_POOL = ROOT / "artifacts/left_calibration_information_20260910/search_pool.json"
DEFAULT_PLAN = ROOT / "artifacts/left_calibration_information_20260910/optimized_plan.json"
DEFAULT_OBSERVATIONS = ROOT / "artifacts/igris_core_calibration/trial_left_info_05_20260912_1920_stable/post_hold_observation"
DEFAULT_OUTPUT = ROOT / "artifacts/left_calibration_noise_aware_20260912"


def load_color_camera(calibration_path):
    data = json.loads(Path(calibration_path).read_text())
    profile = next(p for p in data["profiles"] if p["format_name"] == "RGB8")
    if profile["width"] != 640 or profile["height"] != 480:
        raise ValueError("Noise-aware experiment currently requires 640x480 RGB")
    if profile["model"] in (0, 2) and any(profile["coeffs"]):
        raise ValueError("Nonzero inverse Brown distortion needs explicit conversion")
    values = [profile[k] for k in ("fx", "fy", "cx", "cy")] + profile["coeffs"]
    if not np.isfinite(values).all() or min(profile["fx"], profile["fy"]) <= 0:
        raise ValueError("Invalid saved RGB intrinsics")
    return {
        "K": [[profile["fx"], 0, profile["cx"]], [0, profile["fy"], profile["cy"]], [0, 0, 1]],
        "D": list(profile["coeffs"]),
        "image_width": profile["width"],
        "image_height": profile["height"],
        "distortion_model_rs2": profile["model"],
        "model": "opencv_pinhole",
    }


def image_points(f, x, y, camera, points):
    z = inv(x) @ f @ y
    p = np.einsum("nij,kj->nki", z[:, :3, :3], points) + z[:, None, :3, 3]
    k = np.asarray(camera["K"], dtype=float)
    uv = np.empty(p.shape[:-1] + (2,), dtype=float)
    uv[..., 0] = p[..., 0] / p[..., 2] * k[0, 0] + k[0, 2]
    uv[..., 1] = p[..., 1] / p[..., 2] * k[1, 1] + k[1, 2]
    return uv


def subset_information(model, q, corner_ids, camera, sigma_joint_deg=0.1):
    ids = np.asarray(sorted(set(corner_ids)), dtype=int)
    if len(ids) < 8 or ids.min() < 0 or ids.max() >= len(POINTS):
        raise ValueError("At least 8 valid ChArUco corner ids are required")
    points = POINTS[ids]
    f = model.fk(q)[None]

    def mount_image(v):
        return image_points(f, perturb(model.x, v[:6]), perturb(model.y, v[6:]), camera, points)

    j = jacobian(mount_image, 12)

    def joint_image(v):
        qq = q.copy()
        qq[MOVING] += v
        return image_points(model.fk(qq)[None], model.x, model.y, camera, points)

    jq = jacobian(joint_image, len(MOVING), 1e-5)
    covariance = np.eye(2 * len(points)) + jq @ jq.T * np.deg2rad(sigma_joint_deg) ** 2
    return j.T @ np.linalg.solve(covariance, j)


def configure_camera(g, camera):
    k = np.asarray(camera["K"], dtype=float)
    h = camera["image_height"]
    g.m.cam_fovy[g.cam] = np.rad2deg(2 * np.arctan(h / (2 * k[1, 1])))
    g.fy = float(k[1, 1])


def render_bgr(g, renderer, options, q):
    g.fk(q)
    renderer.update_scene(g.d, camera="d435_rgb", scene_option=options)
    return cv2.cvtColor(renderer.render().copy(), cv2.COLOR_RGB2BGR)


def projected_center(g, q, camera):
    pos, _ = g.fk(q)
    k = np.asarray(camera["K"], dtype=float)
    depth = -pos[2]
    return np.array([k[0, 2] + k[0, 0] * pos[0] / depth,
                     k[1, 2] - k[1, 1] * pos[1] / depth])


def measured_center(metadata, camera):
    transform = np.asarray(metadata["board_pose"]["T_camera_board"], dtype=float)
    center = transform[:3, :3] @ np.array([0.0625, 0.0875, 0.0]) + transform[:3, 3]
    k = np.asarray(camera["K"], dtype=float)
    return np.array([k[0, 2] + k[0, 0] * center[0] / center[2],
                     k[1, 2] + k[1, 1] * center[1] / center[2]])


def observation_seed(observation_root, g, camera):
    records = []
    for path in sorted(Path(observation_root).glob("sample_*/metadata.json")):
        metadata = json.loads(path.read_text())
        if not metadata.get("board_pose"):
            continue
        q = np.array([metadata["joints_rad"][name] for name in URDF_NAMES])
        actual = measured_center(metadata, camera)
        predicted = projected_center(g, q, camera)
        _, nominal_rotation = g.fk(q)
        predicted_cv = np.diag([1, -1, -1]) @ nominal_rotation
        observed_rotation = np.asarray(metadata["board_pose"]["T_camera_board"], dtype=float)[:3, :3]
        rotation_delta = Rotation.from_matrix(predicted_cv.T @ observed_rotation).as_rotvec()
        image = cv2.imread(str(path.parent / "color.jpg"))
        if image is None:
            raise ValueError(f"Cannot read observation image {path.parent / 'color.jpg'}")
        records.append({
            "metadata": str(path),
            "model_center_px": predicted.tolist(),
            "measured_center_px": actual.tolist(),
            "center_residual_px": (actual - predicted).tolist(),
            "rotation_residual_deg": np.rad2deg(rotation_delta).tolist(),
            "corner_count": metadata["detection"]["corner_count"],
            "detector_preprocess": metadata["detection"]["detector_preprocess"],
            "pnp_rms_px": metadata["board_pose"]["reprojection_rms_px"],
            "image_metrics": grayscale_metrics(image),
            "q": q,
        })
    if not records:
        raise ValueError("No observation with board PnP was found")
    residuals = np.asarray([record["center_residual_px"] for record in records])
    rotation = np.asarray([record["rotation_residual_deg"] for record in records])
    return records, {
        "sample_count": len(records),
        "center_residual_mean_px": residuals.mean(axis=0).tolist(),
        "center_residual_std_px": residuals.std(axis=0).tolist(),
        "rotation_residual_mean_deg": rotation.mean(axis=0).tolist(),
        "observed_corner_counts": [record["corner_count"] for record in records],
        "observation_valid_for_calibration": False,
        "use": "single-pose pilot profile only; not a fitted 6-DoF mount transform",
    }


def summarize_candidate(trials):
    corners = np.asarray([trial["corners"] for trial in trials], dtype=float)
    valid = np.asarray([trial["valid"] for trial in trials], dtype=bool)
    rms = [trial["pnp_rms_px"] for trial in trials if trial["pnp_rms_px"] is not None]
    return {
        "trials": len(trials),
        "valid_rate": float(valid.mean()),
        "raw_detection_rate": float(np.mean([trial["preprocess"] == "raw" for trial in trials])),
        "corner_median": float(np.median(corners)),
        "corner_p10": float(np.quantile(corners, 0.1)),
        "corner_min": int(corners.min()),
        "pnp_rms_median_px": None if not rms else float(np.median(rms)),
        "pnp_rms_p95_px": None if not rms else float(np.quantile(rms, 0.95)),
    }


def calibrate_profile(reference_render, base_profile, observed_corner_counts, seed, trials):
    """Choose one of three bounded degradation levels against the real seed pose."""
    variants = [
        ("mild", base_profile),
        ("moderate", replace(base_profile, blur_sigma_min=0.6, blur_sigma_max=1.4,
                             contrast_min=0.72, contrast_max=0.98,
                             exposure_jitter_ev=0.18)),
        ("strong", replace(base_profile, blur_sigma_min=0.7, blur_sigma_max=1.6,
                           contrast_min=0.60, contrast_max=0.88,
                           exposure_jitter_ev=0.18, read_noise_std_max=5.0,
                           jpeg_quality_min=60, jpeg_quality_max=90)),
    ]
    target = float(np.median(observed_corner_counts))
    evidence = []
    for name, profile in variants:
        counts = []
        for scenario in range(trials):
            rng = np.random.default_rng(np.random.SeedSequence([seed, 999_999, scenario]))
            detection, _ = detect_board(degrade_render(reference_render, rng, profile))
            counts.append(detection["corner_count"])
        evidence.append({
            "name": name,
            "profile": profile,
            "corner_counts": counts,
            "corner_median": float(np.median(counts)),
            "corner_p10": float(np.quantile(counts, 0.1)),
            "distance_to_observed_median": abs(float(np.median(counts)) - target),
        })
    chosen = min(evidence, key=lambda item: (item["distance_to_observed_median"], variants.index((item["name"], item["profile"]))))
    serializable = [{**item, "profile": item["profile"].to_dict()} for item in evidence]
    return chosen["profile"], {
        "target_corner_median": target,
        "trial_count": trials,
        "chosen": chosen["name"],
        "variants": serializable,
    }


def find_route(g, rows, selected, anchor):
    paths = {}
    for start in [-1] + selected:
        for end in selected:
            if start == end:
                continue
            paths[start, end] = g.segment(anchor if start == -1 else np.asarray(rows[start]["q"]),
                                          np.asarray(rows[end]["q"]))

    def visit(start, remaining):
        if not remaining:
            return []
        current = anchor if start == -1 else np.asarray(rows[start]["q"])
        choices = sorted(remaining, key=lambda i: np.linalg.norm(np.asarray(rows[i]["q"])[MOVING] - current[MOVING]))
        for end in choices:
            if not paths[start, end]["passes"]:
                continue
            tail = visit(end, [i for i in remaining if i != end])
            if tail is not None:
                return [end] + tail
        return None

    ordered = visit(-1, list(selected))
    if ordered is None:
        raise ValueError("No screened direct route for robust pose set")
    transitions = [{"start": "anchor" if a == -1 else rows[a]["source_id"],
                    "end": rows[b]["source_id"], "direct": paths[a, b]}
                   for a, b in zip([-1] + ordered, ordered)]
    return ordered, transitions


def save_contact_sheet(output, selected, previews, statistics):
    tiles = []
    for rank, index in enumerate(selected, 1):
        source = statistics[index]["source_id"]
        decoded = cv2.imdecode(np.frombuffer(previews[index], np.uint8), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
        tile = Image.new("RGB", (320, 266), "white")
        tile.paste(Image.fromarray(rgb).resize((320, 240)), (0, 26))
        stat = statistics[index]
        ImageDraw.Draw(tile).text((6, 7), f"{rank:02d} {source} | valid {stat['valid_rate']:.0%}", fill="black")
        tiles.append(tile)
    sheet = Image.new("RGB", (1280, math.ceil(len(tiles) / 4) * 266), (230, 232, 235))
    for i, tile in enumerate(tiles):
        sheet.paste(tile, ((i % 4) * 320, (i // 4) * 266))
    sheet.save(output / "selected_noise_views.jpg", quality=94)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", type=Path, default=DEFAULT_POOL)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--observations", type=Path, default=DEFAULT_OBSERVATIONS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seeds", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20260912)
    parser.add_argument("--budget", type=int, default=11)
    parser.add_argument("--min-corners", type=int, default=12)
    parser.add_argument("--min-valid-rate", type=float, default=0.75)
    parser.add_argument("--candidate-limit", type=int)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    if args.seeds < 4 or args.budget < 1 or not 0 <= args.min_valid_rate <= 1:
        raise ValueError("Require >=4 seeds, positive budget, and valid rate in [0,1]")

    rows = json.loads(args.pool.read_text())
    if args.candidate_limit:
        rows = rows[:args.candidate_limit]
    old_plan = json.loads(args.plan.read_text())
    if args.budget > len(rows):
        raise ValueError("Budget exceeds candidate count")
    calibration_path = next(args.observations.glob("sample_*/calibration.json"))
    camera = load_color_camera(calibration_path)
    g = Geometry()
    configure_camera(g, camera)
    reference = json.loads((ROOT / "artifacts/left_near_expansion_20260910/reference.json").read_text())
    anchor = np.asarray(reference["anchor_command_q"], dtype=float)
    model = MeasurementModel(g, anchor)
    records, seed_summary = observation_seed(args.observations, g, camera)

    renderer = mujoco.Renderer(g.m, camera["image_height"], camera["image_width"])
    options = mujoco.MjvOption()
    options.sitegroup[:] = 0
    try:
        reference_render = render_bgr(g, renderer, options, records[0]["q"])
        simulated_metrics = grayscale_metrics(reference_render)
        observed_mean = float(np.median([r["image_metrics"]["mean"] for r in records]))
        exposure = float(np.clip(np.log2(observed_mean / simulated_metrics["mean"]), -1.3, -0.2))
        center_bias = np.asarray(seed_summary["center_residual_mean_px"])
        rotation_bias = float(seed_summary["rotation_residual_mean_deg"][2])
        k = np.asarray(camera["K"])
        profile = replace(
            NoiseProfile(),
            pixel_shift_x=float(k[0, 2] - camera["image_width"] / 2 + center_bias[0]),
            pixel_shift_y=float(k[1, 2] - camera["image_height"] / 2 + center_bias[1]),
            rotation_bias_deg=rotation_bias,
            exposure_bias_ev=exposure,
        )
        profile, profile_calibration = calibrate_profile(
            reference_render, profile, seed_summary["observed_corner_counts"],
            args.seed, max(16, args.seeds),
        )
        count, scenario_count = len(rows), args.seeds
        information = np.zeros((count, scenario_count, 12, 12), dtype=float)
        valid = np.zeros((count, scenario_count), dtype=bool)
        all_trials = []
        previews = {}
        joint_sigma = np.deg2rad(0.1)
        for candidate_index, row in enumerate(rows):
            q = np.asarray(row["q"], dtype=float)
            trials = []
            for scenario in range(scenario_count):
                rng = np.random.default_rng(np.random.SeedSequence([args.seed, candidate_index, scenario]))
                noisy_q = q.copy()
                noisy_q[MOVING] += rng.normal(0, joint_sigma, len(MOVING))
                render = render_bgr(g, renderer, options, noisy_q)
                jpeg = degrade_render(render, rng, profile)
                detection, annotated = detect_board(jpeg)
                pose = None
                error = ""
                try:
                    pose = board_pose(detection, camera)
                except (ValueError, cv2.error) as exc:
                    error = str(exc)
                accepted = detection["corner_count"] >= args.min_corners and pose is not None
                if accepted:
                    information[candidate_index, scenario] = subset_information(
                        model, noisy_q, detection["corner_ids"], camera,
                    )
                    valid[candidate_index, scenario] = True
                trials.append({
                    "scenario": scenario,
                    "corners": detection["corner_count"],
                    "corner_ids": detection["corner_ids"],
                    "preprocess": detection["detector_preprocess"],
                    "pnp_rms_px": None if pose is None else pose["reprojection_rms_px"],
                    "valid": bool(accepted),
                    "rejection": error if pose is None else ("corners below fit gate" if not accepted else ""),
                })
                if scenario == 0:
                    previews[candidate_index] = annotated
            summary = {"candidate_index": candidate_index, "source_id": row["source_id"], **summarize_candidate(trials), "scenario_results": trials}
            all_trials.append(summary)
            print(f"{candidate_index + 1:02d}/{count} {row['source_id']} valid={summary['valid_rate']:.0%} corners={summary['corner_median']:.1f}", flush=True)
    finally:
        renderer.close()

    selected = select_robust_pose_set(information, valid, args.budget, args.min_valid_rate)
    ordered, transitions = find_route(g, rows, selected, anchor)
    old_sources = [preset["source_id"] for preset in old_plan["presets"]]
    source_to_index = {row["source_id"]: i for i, row in enumerate(rows)}
    old_indices = [source_to_index[source] for source in old_sources if source in source_to_index]
    comparison = {
        "previous_11": None if len(old_indices) != len(old_sources) else robust_set_metrics(
            information, valid, old_indices, min_required=min(6, args.budget)),
        "noise_aware": robust_set_metrics(
            information, valid, selected, min_required=min(6, args.budget)),
    }

    args.output.mkdir(parents=True, exist_ok=False)
    serializable_records = [{k: v for k, v in record.items() if k != "q"} for record in records]
    profile_record = {
        "kind": "PILOT_OBSERVATION_AND_MODEL_UNCERTAINTY_PROFILE",
        "camera": camera,
        "noise": profile.to_dict(),
        "observation_seed": seed_summary,
        "profile_calibration": profile_calibration,
        "observation_records": serializable_records,
        "reference_render_metrics": simulated_metrics,
        "commands_sent": 0,
        "limitations": [
            "Three post-Hold frames from one pose do not identify a 6-DoF mount-error distribution",
            "Image-space geometry warp approximates unresolved camera/board mounting residual",
            "Photometric ranges are a pilot, not a fitted D435 sensor-noise model",
        ],
    }
    (args.output / "noise_profile.json").write_text(json.dumps(profile_record, indent=2) + "\n")
    (args.output / "candidate_statistics.json").write_text(json.dumps(all_trials, indent=2) + "\n")
    save_contact_sheet(args.output, ordered, previews, all_trials)

    presets = []
    for order, index in enumerate(ordered, 1):
        row = rows[index]
        presets.append({
            "id": f"left_noise_{order:02d}",
            "source_id": row["source_id"],
            "joints_rad": dict(zip(URDF_NAMES, row["q"], strict=True)),
            "visibility_nominal": row["visibility"],
            "noise_qualification": {k: v for k, v in all_trials[index].items() if k != "scenario_results"},
            "anchor_to_target": row["anchor_to_target"],
            "home_to_target": row["home_to_target"],
            "hardware_approved": False,
        })
    report = {
        "kind": "NOISE_AWARE_CAMERA_MARGINAL_INFORMATION_DESIGN",
        "objective": "maximize scenario p10 regularized logdet during selection; report unregularized Schur-complement information",
        "pool": str(args.pool),
        "source_plan": str(args.plan),
        "observation_profile": str(args.output / "noise_profile.json"),
        "candidate_count": len(rows),
        "scenario_count": args.seeds,
        "seed": args.seed,
        "budget": args.budget,
        "min_corners": args.min_corners,
        "min_valid_rate": args.min_valid_rate,
        "presets": presets,
        "transitions": transitions,
        "comparison": comparison,
        "commands_sent": 0,
        "automatic_execution": False,
        "valid_for_calibration": False,
        "limitations": profile_record["limitations"] + [
            "Selection is finite-pool and not a global optimum",
            "Qualification remains synthetic until separately approved physical pose observations exist",
            "Depth, rolling shutter, exposure timing, whole-body dynamics, and physical contact are not simulated",
        ],
    }
    (args.output / "optimized_plan_v2.json").write_text(json.dumps(report, indent=2) + "\n")
    previous = comparison["previous_11"]
    current = comparison["noise_aware"]
    readme = f"""# Noise-aware left calibration pose design

Status: `CPU_OFFLINE_NO_ROBOT_COMMANDS`

The production ChArUco detector and PnP gate were run on MuJoCo images after
applying the saved D435 RGB intrinsics, a single-pose observation-space mount
residual, joint measurement perturbation, blur, exposure/contrast, vignetting,
read noise, perspective jitter, and JPEG compression. The degradation level was
selected from three bounded profiles by matching the observed post-Hold
`left_info_05` median corner count.

## Result

- candidates: {len(rows)}
- scenarios per candidate: {args.seeds}
- selected poses: {args.budget}
- selected minimum valid rate: {min(all_trials[i]['valid_rate'] for i in selected):.4f}
- route minimum nominal clearance: {min(t['direct']['minimum_gap_m'] for t in transitions) * 1000:.3f} mm
- previous set worst valid-pose count: {None if previous is None else previous['valid_pose_count_min']}
- noise-aware set worst valid-pose count: {current['valid_pose_count_min']}
- previous set logdet p10: {None if previous is None else previous['logdet_p10']}
- noise-aware set logdet p10: {current['logdet_p10']}

The objective deliberately improves lower-tail information. Median logdet may
be lower than the previous set.

## Reproduce

```bash
MUJOCO_GL=egl /home/tjkim/miniforge3/bin/python tools/optimize_calibration_poses_noise.py \\
  --seeds {args.seeds} \\
  --output <new-output-directory>
```

The command refuses to overwrite its output directory and sends no DDS,
camera-device, or robot command.

## Evidence boundary

This is a pilot synthetic qualification, not physical calibration evidence.
Only three post-Hold frames at one pose seed the profile. The image-space warp
does not identify a physical 6-DoF mount transform, and the simulator still
omits rolling shutter, exposure timing, depth, full-body dynamics, and contact.
The generated plan remains `valid_for_calibration=false` and
`hardware_approved=false`.
"""
    (args.output / "README.md").write_text(readme)
    print(json.dumps({"output": str(args.output), "selected": [rows[i]["source_id"] for i in ordered], "comparison": comparison}, indent=2), flush=True)


if __name__ == "__main__":
    main()
