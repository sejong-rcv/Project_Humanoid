#!/usr/bin/env python3
"""Build a new offline-only elbow-out left-camera calibration pose bank.

The tool never constructs a Robot/DDS object.  It searches around the existing
rendered pool, screens endpoints and two-leg HOME routes with PyRoki and the
mounted-board MuJoCo geometry, qualifies ChArUco visibility with the saved
pilot camera-noise profile, and selects 12 fit plus 3 predeclared held-out
poses.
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
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
PYROKI_ROOT = Path("/home/tjkim/workspaces/Project2026.Humanoid/igris/igris_pyroki")
sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(PYROKI_ROOT / "src")]

from expand_left_near import Geometry, MOVING, URDF_NAMES, detect_board
from igris_capture_control.camera_calibration import board_pose
from igris_capture_control.noise_aware_pose import NoiseProfile, degrade_render, select_robust_pose_set
from igris_core.manufacturer import (
    JOINT_POSITION_MAX,
    JOINT_POSITION_MIN,
    MOTOR_POSITION_MAX,
    MOTOR_POSITION_MIN,
)
from igris_core.safe_set import ManufacturerSafeSet
from igris_pyroki import BimanualIK
from optimize_calibration_poses import MeasurementModel
from optimize_calibration_poses_noise import configure_camera, render_bgr
from replan_calibration_elbow_out import (
    collision_distance,
    elbow_point,
    mujoco_board_segment,
    nominal_duration_s,
    screen_segment,
)


DEFAULT_POOL = ROOT / "artifacts/left_calibration_information_20260910/search_pool.json"
DEFAULT_REFERENCE = ROOT / "artifacts/left_near_expansion_20260910/reference.json"
DEFAULT_NOISE = ROOT / "artifacts/left_calibration_noise_aware_20260912/noise_profile.json"
DEFAULT_OLD_BANK = ROOT / "artifacts/left_calibration_pose_bank_20260912/pose_bank.json"
DEFAULT_OUTPUT = ROOT / "artifacts/left_calibration_elbow_out_bank_20260913"
LEFT_ARM = tuple(range(15, 22))
NECK = (29, 30)
ACTIVE = np.asarray((*LEFT_ARM, *NECK), dtype=int)
KINEMATIC_MODES = (0, 0, 0, 1, 0)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scalar_limits_ok(q: np.ndarray) -> bool:
    lo = np.asarray(MOTOR_POSITION_MIN, dtype=float)
    hi = np.asarray(MOTOR_POSITION_MAX, dtype=float)
    # Calibration uses PJS for the left parallel wrist group only.
    lo[20:22] = np.asarray(JOINT_POSITION_MIN, dtype=float)[20:22]
    hi[20:22] = np.asarray(JOINT_POSITION_MAX, dtype=float)[20:22]
    # This planner only owns the left arm and neck.  The frozen HOME knee
    # values sit close to their controller lower bounds and must be preserved,
    # not reclassified as a planner-generated limit violation.
    return bool(np.all(q[ACTIVE] >= lo[ACTIVE] + 0.01) and
                np.all(q[ACTIVE] <= hi[ACTIVE] - 0.01))


def candidate_static_ok(g: Geometry, ik: BimanualIK, safe_set: ManufacturerSafeSet,
                        q: np.ndarray, self_margin: float, elbow_y: float) -> tuple[bool, dict]:
    metric = g.metric(q)
    distance = collision_distance(ik, q)
    elbow = elbow_point(ik, q)
    reasons = safe_set.check(q, KINEMATIC_MODES)
    ok = (
        scalar_limits_ok(q)
        and not reasons
        and distance >= self_margin
        and elbow[1] >= elbow_y
        and 0.345 <= metric["distance_m"] <= 0.420
        and metric["frame_margin_px"] >= 18.0
        and metric["front_cosine"] >= 0.74
        and metric["depth_min_m"] > 0.0
    )
    return ok, {
        "endpoint_self_collision_distance_m": distance,
        "endpoint_elbow_point_pelvis_m": elbow.tolist(),
        "visibility_nominal": metric,
        "manufacturer_safe_set_reasons": list(reasons),
        "scalar_limits_ok": scalar_limits_ok(q),
    }


def route_for(g: Geometry, ik: BimanualIK, safe_set: ManufacturerSafeSet,
              home: np.ndarray, endpoint: np.ndarray, samples: int,
              self_margin: float, board_margin: float) -> dict | None:
    for roll_deg in (28.0, 36.0, 44.0, 52.0):
        for elbow_deg in (-40.0, -55.0, -70.0):
            stage = home.copy()
            stage[16] = np.deg2rad(roll_deg)
            stage[17] = 0.5 * endpoint[17]
            stage[18] = np.deg2rad(elbow_deg)
            stage[19:22] = 0.5 * endpoint[19:22]
            if not scalar_limits_ok(stage) or safe_set.check(stage, KINEMATIC_MODES):
                continue
            first = screen_segment(ik, home, stage, samples)
            second = screen_segment(ik, stage, endpoint, samples)
            min_self = min(first["minimum_self_collision_distance_m"],
                           second["minimum_self_collision_distance_m"])
            if min_self < self_margin:
                continue
            board_first = mujoco_board_segment(g, home, stage, samples)
            board_second = mujoco_board_segment(g, stage, endpoint, samples)
            min_board = min(board_first["minimum_mounted_board_distance_m"],
                            board_second["minimum_mounted_board_distance_m"])
            if min_board < board_margin:
                continue
            return {
                "stage_q": stage,
                "minimum_self_collision_distance_m": min_self,
                "minimum_mounted_board_distance_m": min_board,
                "segments": [
                    {"start": "home", "end": "elbow_out_staging",
                     "nominal_duration_s": nominal_duration_s(home, stage),
                     "pyroki": first, "mounted_board": board_first},
                    {"start": "elbow_out_staging", "end": "capture_pose",
                     "nominal_duration_s": nominal_duration_s(stage, endpoint),
                     "pyroki": second, "mounted_board": board_second},
                ],
                "return_route": [
                    {"start": "capture_pose", "end": "elbow_out_staging",
                     "nominal_duration_s": nominal_duration_s(endpoint, stage)},
                    {"start": "elbow_out_staging", "end": "home",
                     "nominal_duration_s": nominal_duration_s(stage, home)},
                ],
            }
    return None


def render_external(g: Geometry, q: np.ndarray) -> np.ndarray:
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
        return renderer.render().copy()
    finally:
        renderer.close()


def dedupe_append(rows: list[dict], row: dict, minimum_joint_distance: float = 0.035) -> bool:
    q = row["q"]
    if rows and min(np.linalg.norm(q[ACTIVE] - prior["q"][ACTIVE]) for prior in rows) < minimum_joint_distance:
        return False
    rows.append(row)
    return True


def select_diverse_subset(rows: list[dict], count: int) -> list[dict]:
    """Fast maximin preselection before expensive route/noise screens."""
    if len(rows) <= count:
        return rows
    selected = [max(rows, key=lambda r: r["static"]["endpoint_self_collision_distance_m"])]
    remaining = [r for r in rows if r is not selected[0]]
    scale = np.asarray([0.35, 0.35, 0.45, 0.45, 0.4, 0.4, 0.4, 0.18, 0.18])
    while remaining and len(selected) < count:
        chosen = max(
            remaining,
            key=lambda r: min(np.linalg.norm((r["q"][ACTIVE] - s["q"][ACTIVE]) / scale)
                              for s in selected),
        )
        selected.append(chosen)
        remaining.remove(chosen)
    return selected


def role_split(rows: list[dict], infos: np.ndarray) -> tuple[list[int], list[int]]:
    """Predeclare three diverse hold-outs while retaining a strong 12-view fit."""
    n = len(rows)
    normalized = np.asarray([r["q"][ACTIVE] for r in rows])
    normalized = (normalized - normalized.mean(axis=0)) / np.maximum(normalized.std(axis=0), 0.05)
    best = None
    for a in range(n):
        for b in range(a + 1, n):
            for c in range(b + 1, n):
                held = [a, b, c]
                fit = [i for i in range(n) if i not in held]
                held_div = min(np.linalg.norm(normalized[x] - normalized[y])
                               for x, y in ((a, b), (a, c), (b, c)))
                # Prefer hold-outs that span the selected set, then preserve fit information.
                fit_sign, fit_logdet = np.linalg.slogdet(np.sum(infos[fit], axis=0) + 1e-8 * np.eye(12))
                objective = held_div + (0.002 * fit_logdet if fit_sign > 0 else -1e6)
                if best is None or objective > best[0]:
                    best = (objective, fit, held)
    assert best is not None
    return best[1], best[2]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, default=DEFAULT_POOL)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--noise-profile", type=Path, default=DEFAULT_NOISE)
    parser.add_argument("--old-bank", type=Path, default=DEFAULT_OLD_BANK)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=20260913)
    parser.add_argument("--search-trials", type=int, default=4500)
    parser.add_argument("--noise-trials", type=int, default=32)
    parser.add_argument("--route-samples", type=int, default=401)
    parser.add_argument("--self-margin-mm", type=float, default=15.0)
    # Keep a 2 mm planning reserve over the earlier 10 mm acceptance floor;
    # a route that numerically lands on 10.0 mm is too brittle to publish.
    parser.add_argument("--board-margin-mm", type=float, default=12.0)
    parser.add_argument("--elbow-y-mm", type=float, default=220.0)
    parser.add_argument("--min-valid-rate", type=float, default=0.75)
    args = parser.parse_args()
    if args.route_samples < 101 or args.noise_trials < 16:
        parser.error("route samples must be >=101 and noise trials >=16")
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")

    pool_payload = json.loads(args.pool.resolve().read_text())
    reference = json.loads(args.reference.resolve().read_text())
    noise_payload = json.loads(args.noise_profile.resolve().read_text())
    camera = noise_payload["camera"]
    profile = NoiseProfile(**noise_payload["noise"])
    home = np.asarray(reference["home_low_start_q"], dtype=float)
    anchor = np.asarray(reference["anchor_command_q"], dtype=float)
    self_margin = args.self_margin_mm / 1000.0
    board_margin = args.board_margin_mm / 1000.0
    elbow_y = args.elbow_y_mm / 1000.0

    g = Geometry()
    configure_camera(g, camera)
    ik = BimanualIK()
    safe_set = ManufacturerSafeSet()
    model = MeasurementModel(g, anchor)

    base = []
    for source in pool_payload:
        q = np.asarray(source["q"], dtype=float)
        ok, static = candidate_static_ok(g, ik, safe_set, q, self_margin, elbow_y)
        if ok:
            dedupe_append(base, {"source_id": source["source_id"], "source": "existing_pool", "q": q, "static": static})
    if len(base) < 4:
        raise RuntimeError(f"Only {len(base)} safe elbow-out seeds exist")
    print(f"safe elbow-out seeds: {len(base)}", flush=True)

    # Local joint search around safe elbow-out seeds.  Frozen axes remain HOME.
    rng = np.random.default_rng(args.seed)
    generated = list(base)
    sigma = np.asarray([0.13, 0.10, 0.15, 0.12, 0.14, 0.14, 0.11, 0.07, 0.07])
    for trial in range(args.search_trials):
        seed = base[trial % len(base)]
        q = seed["q"].copy()
        q[ACTIVE] += rng.normal(0.0, sigma)
        q[:15] = home[:15]
        q[22:29] = home[22:29]
        ok, static = candidate_static_ok(g, ik, safe_set, q, self_margin + 0.003, elbow_y)
        if not ok:
            continue
        dedupe_append(generated, {
            "source_id": f"elbow_search_{trial:04d}",
            "source": "deterministic_joint_perturbation",
            "parent_source_id": seed["source_id"],
            "q": q,
            "static": static,
        })
        if len(generated) >= 120:
            break
    print(f"static candidates: {len(generated)}", flush=True)
    if len(generated) < 24:
        raise RuntimeError(f"Search produced only {len(generated)} static candidates")

    # Nominal render gate before route screening.
    renderer = mujoco.Renderer(g.m, camera["image_height"], camera["image_width"])
    options = mujoco.MjvOption()
    options.sitegroup[:] = 0
    nominal = []
    nominal_images = {}
    try:
        for row in generated:
            image = render_bgr(g, renderer, options, row["q"])
            ok, jpeg = cv2.imencode(".jpg", image)
            if not ok:
                continue
            detection, annotated = detect_board(jpeg.tobytes())
            if detection["corner_count"] != 24:
                continue
            row["nominal_detection"] = detection
            nominal_images[row["source_id"]] = (image, annotated)
            nominal.append(row)
    finally:
        renderer.close()
    print(f"nominal 24-corner candidates: {len(nominal)}", flush=True)
    if len(nominal) < 20:
        raise RuntimeError(f"Only {len(nominal)} candidates passed nominal camera detection")

    # Use a 101-point route prefilter before the more expensive image-noise
    # qualification.  The selected 15 are re-screened at the requested final
    # resolution below; only that final result is published.
    route_candidates = select_diverse_subset(nominal, min(55, len(nominal)))
    routed = []
    for index, row in enumerate(route_candidates, 1):
        route = route_for(g, ik, safe_set, home, row["q"], 101,
                          self_margin, board_margin)
        if route is not None:
            row["route"] = route
            routed.append(row)
        print(f"route {index:02d}/{len(route_candidates)} pass={len(routed)}", flush=True)
        if len(routed) >= 28:
            break
    if len(routed) < 15:
        raise RuntimeError(f"Only {len(routed)} candidates passed full route screens")

    # Conservative pilot-noise qualification.  A scenario contributes nominal
    # information only if the production detector and PnP both succeed.
    renderer = mujoco.Renderer(g.m, camera["image_height"], camera["image_width"])
    options = mujoco.MjvOption()
    options.sitegroup[:] = 0
    infos = np.zeros((len(routed), args.noise_trials, 12, 12), dtype=float)
    valid = np.zeros((len(routed), args.noise_trials), dtype=bool)
    summaries = []
    nominal_info = []
    joint_sigma = np.deg2rad(0.1)
    try:
        for i, row in enumerate(routed):
            base_info, _ = model.information(row["q"])
            nominal_info.append(base_info)
            counts = []
            rms = []
            for scenario in range(args.noise_trials):
                srng = np.random.default_rng(np.random.SeedSequence([args.seed, i, scenario]))
                q = row["q"].copy()
                q[ACTIVE] += srng.normal(0.0, joint_sigma, len(ACTIVE))
                image = render_bgr(g, renderer, options, q)
                jpeg = degrade_render(image, srng, profile)
                detection, _ = detect_board(jpeg)
                counts.append(detection["corner_count"])
                pose = None
                try:
                    pose = board_pose(detection, camera)
                except (ValueError, cv2.error):
                    pass
                accepted = detection["corner_count"] >= 8 and pose is not None
                valid[i, scenario] = accepted
                if accepted:
                    infos[i, scenario] = base_info
                    rms.append(float(pose["reprojection_rms_px"]))
            summary = {
                "trials": args.noise_trials,
                "valid_rate": float(valid[i].mean()),
                "corner_median": float(np.median(counts)),
                "corner_p10": float(np.quantile(counts, 0.1)),
                "corner_min": int(min(counts)),
                "pnp_rms_median_px": None if not rms else float(np.median(rms)),
            }
            row["noise_qualification"] = summary
            summaries.append(summary)
            print(f"noise {i+1:02d}/{len(routed)} {row['source_id']} valid={summary['valid_rate']:.0%}", flush=True)
    finally:
        renderer.close()
    eligible_indices = np.flatnonzero(valid.mean(axis=1) >= args.min_valid_rate).tolist()
    print(f"noise-qualified candidates: {len(eligible_indices)}", flush=True)
    if len(eligible_indices) < 15:
        raise RuntimeError(f"Only {len(eligible_indices)} candidates meet noise valid-rate gate")

    # Select 15 robust views, then designate 3 maximally separated hold-outs.
    chosen = select_robust_pose_set(infos, valid, 15, args.min_valid_rate)
    selected = [routed[i] for i in chosen]
    selected_infos = np.asarray([nominal_info[i] for i in chosen])
    for index, row in enumerate(selected, 1):
        final_route = route_for(g, ik, safe_set, home, row["q"], args.route_samples,
                                self_margin, board_margin)
        if final_route is None:
            raise RuntimeError(
                f"Selected candidate {row['source_id']} failed the {args.route_samples}-sample final route screen"
            )
        row["route"] = final_route
        print(f"final route {index:02d}/15 passed", flush=True)
    fit_local, held_local = role_split(selected, selected_infos)
    ordered_local = fit_local + held_local
    role_by_local = {i: "fit" for i in fit_local} | {i: "held_out" for i in held_local}

    output.mkdir(parents=True)
    records = {"fit": [], "held_out": []}
    contact_tiles = []
    counters = {"fit": 0, "held_out": 0}
    for local_index in ordered_local:
        row = selected[local_index]
        role = role_by_local[local_index]
        counters[role] += 1
        ident = f"elbow_{'fit' if role == 'fit' else 'heldout'}_{counters[role]:02d}"
        camera_file = output / f"{ident}_camera.jpg"
        camera_file.write_bytes(nominal_images[row["source_id"]][1])
        external_rgb = render_external(g, row["q"])
        external_file = output / f"{ident}_external.jpg"
        cv2.imwrite(str(external_file), cv2.cvtColor(external_rgb, cv2.COLOR_RGB2BGR))
        route = row["route"]
        record = {
            "id": ident,
            "role": role,
            "source": row["source"],
            "source_id": row["source_id"],
            "parent_source_id": row.get("parent_source_id"),
            "joints_rad": dict(zip(URDF_NAMES, row["q"].tolist(), strict=True)),
            "elbow_out_staging_joints_rad": dict(zip(URDF_NAMES, route["stage_q"].tolist(), strict=True)),
            **row["static"],
            "nominal_detected_charuco_corners": row["nominal_detection"]["corner_count"],
            "noise_qualification": row["noise_qualification"],
            "minimum_self_collision_distance_m": route["minimum_self_collision_distance_m"],
            "minimum_mounted_board_distance_m": route["minimum_mounted_board_distance_m"],
            "segments": route["segments"],
            "return_route": route["return_route"],
            "camera_preview": str(camera_file),
            "external_preview": str(external_file),
            "hardware_approved": False,
        }
        records[role].append(record)
        cam = Image.open(camera_file).convert("RGB").resize((320, 240))
        ext = Image.open(external_file).convert("RGB").resize((320, 240))
        tile = Image.new("RGB", (640, 278), "white")
        tile.paste(cam, (0, 38)); tile.paste(ext, (320, 38))
        draw = ImageDraw.Draw(tile)
        draw.text((8, 8), f"{ident}  self={route['minimum_self_collision_distance_m']*1000:.1f}mm  board={route['minimum_mounted_board_distance_m']*1000:.1f}mm  noise={row['noise_qualification']['valid_rate']:.0%}", fill="black")
        contact_tiles.append(tile)

    sheet = Image.new("RGB", (1280, ((len(contact_tiles) + 1) // 2) * 278), (230, 233, 230))
    for i, tile in enumerate(contact_tiles):
        sheet.paste(tile, ((i % 2) * 640, (i // 2) * 278))
    sheet.save(output / "contact_sheet.jpg", quality=94)

    all_records = records["fit"] + records["held_out"]
    report = {
        "kind": "OFFLINE_ELBOW_OUT_LEFT_CAMERA_CALIBRATION_BANK",
        "selection_policy": "15-view robust noise-aware information set; three maximally separated views predeclared held-out",
        "roles": records,
        "plan_order": [r["id"] for r in all_records],
        "counts": {"fit": 12, "held_out": 3, "total": 15},
        "thresholds": {
            "minimum_self_collision_distance_m": self_margin,
            "minimum_mounted_board_distance_m": board_margin,
            "minimum_left_elbow_lateral_y_m": elbow_y,
            "nominal_charuco_corners": 24,
            "noise_min_charuco_corners": 8,
            "minimum_noise_valid_rate": args.min_valid_rate,
            "manufacturer_safe_set_coefficient": safe_set.coefficient,
            "kinematic_modes": list(KINEMATIC_MODES),
            "route_samples_per_segment": args.route_samples,
        },
        "observed_minima": {
            "route_self_collision_distance_m": min(r["minimum_self_collision_distance_m"] for r in all_records),
            "route_mounted_board_distance_m": min(r["minimum_mounted_board_distance_m"] for r in all_records),
            "endpoint_left_elbow_lateral_y_m": min(r["endpoint_elbow_point_pelvis_m"][1] for r in all_records),
            "noise_valid_rate": min(r["noise_qualification"]["valid_rate"] for r in all_records),
        },
        "search": {
            "seed": args.seed,
            "trials_requested": args.search_trials,
            "static_candidates": len(generated),
            "nominal_detection_candidates": len(nominal),
            "full_route_candidates": len(routed),
            "noise_qualified_candidates": len(eligible_indices),
            "noise_trials_per_candidate": args.noise_trials,
        },
        "sources": {
            "pool": {"path": str(args.pool.resolve()), "sha256": digest(args.pool.resolve())},
            "reference": {"path": str(args.reference.resolve()), "sha256": digest(args.reference.resolve())},
            "noise_profile": {"path": str(args.noise_profile.resolve()), "sha256": digest(args.noise_profile.resolve())},
            "quarantined_old_bank": {"path": str(args.old_bank.resolve()), "sha256": digest(args.old_bank.resolve()), "reused": False},
        },
        "commands_sent": 0,
        "hardware_executed": False,
        "automatic_execution": False,
        "valid_for_live_execution": False,
        "limitations": [
            "PyRoki uses a seven-sphere self-collision approximation; this is not physical clearance proof.",
            "The mounted-board MuJoCo screen and PyRoki self-collision screen use different geometry models.",
            "Each joint-space segment is sampled discretely rather than by continuous collision detection.",
            "The strong image-noise profile comes from three frames at one physical pose and is a conservative pilot, not an identified sensor model.",
            "Dynamics, cable routing, compliance, controller tracking, and hoist interaction are not simulated.",
            "A fresh measured robot state, operator confirmation, and a separate live preflight are required before any execution.",
        ],
    }
    (output / "pose_bank.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    readme = f"""# Offline elbow-out left calibration bank\n\n+New bank: **12 fit + 3 predeclared held-out** poses.  The prior bank is referenced only as quarantined provenance and none of its role assignments are reused.\n\n+Offline acceptance gates:\n+- PyRoki self-collision distance >= {args.self_margin_mm:.1f} mm over {args.route_samples} samples per segment.\n+- Mounted-board MuJoCo clearance >= {args.board_margin_mm:.1f} mm over the same route samples.\n+- Left elbow lateral coordinate >= {args.elbow_y_mm:.1f} mm at every endpoint.\n+- Manufacturer scalar limits and HARD safe-set polygons for modes `{list(KINEMATIC_MODES)}`.\n+- 24/24 nominal ChArUco corners and >=8 corners plus valid PnP in at least {args.min_valid_rate:.0%} of {args.noise_trials} pilot-noise trials.\n\n+This artifact sent **zero robot commands** and is deliberately marked `valid_for_live_execution=false`.  It is a candidate bank for visual review and staged physical preflight, not a safety guarantee.\n+"""
    (output / "README.md").write_text(readme)
    print(json.dumps({
        "output": str(output / "pose_bank.json"),
        "counts": report["counts"],
        "observed_minima": report["observed_minima"],
        "commands_sent": 0,
        "valid_for_live_execution": False,
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
