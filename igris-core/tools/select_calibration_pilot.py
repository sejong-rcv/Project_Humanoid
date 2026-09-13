#!/usr/bin/env python3
"""Select a two-pose, offline-only qualification pilot from the robust plan."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from expand_left_near import Geometry, MOVING, URDF_NAMES

DEFAULT_PLAN = ROOT / "artifacts/left_calibration_noise_aware_20260912/optimized_plan_v2.json"
DEFAULT_POOL = ROOT / "artifacts/left_calibration_information_20260910/search_pool.json"
DEFAULT_REFERENCE = ROOT / "artifacts/left_near_expansion_20260910/reference.json"
DEFAULT_OUTPUT = ROOT / "artifacts/left_calibration_two_pose_pilot_20260912"


def duration_s(start, goal):
    return max(6.0, float(1.875 * np.max(np.abs(goal - start)) / 0.15))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--pool", type=Path, default=DEFAULT_POOL)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")

    plan = json.loads(args.plan.read_text())
    pool = json.loads(args.pool.read_text())
    rows = {row["source_id"]: row for row in pool}
    reference = json.loads(args.reference.read_text())
    anchor = np.asarray(reference["anchor_command_q"], dtype=float)
    g = Geometry()

    candidates = []
    for preset in plan["presets"]:
        source = preset["source_id"]
        q = np.asarray(rows[source]["q"], dtype=float)
        _, rotation = g.fk(q)
        candidates.append({
            "source_id": source,
            "q": q,
            "rotation": rotation.copy(),
            "valid_rate": preset["noise_qualification"]["valid_rate"],
            "corner_median": preset["noise_qualification"]["corner_median"],
            "corner_p10": preset["noise_qualification"]["corner_p10"],
            "plan_rank": plan["presets"].index(preset),
        })

    pairs = []
    for i, first in enumerate(candidates):
        for second in candidates[i + 1:]:
            angle = float(np.rad2deg(np.linalg.norm(
                Rotation.from_matrix(first["rotation"].T @ second["rotation"]).as_rotvec()
            )))
            if not 25 <= angle <= 55:
                continue
            for a, b in ((first, second), (second, first)):
                anchor_path = g.segment(anchor, a["q"])
                between_path = g.segment(a["q"], b["q"])
                if not anchor_path["passes"] or not between_path["passes"]:
                    continue
                motion = (np.linalg.norm(a["q"][MOVING] - anchor[MOVING]) +
                          np.linalg.norm(b["q"][MOVING] - a["q"][MOVING]))
                pairs.append({
                    "first": a,
                    "second": b,
                    "relative_board_angle_deg": angle,
                    "minimum_gap_m": min(anchor_path["minimum_gap_m"], between_path["minimum_gap_m"]),
                    "motion_norm_rad": float(motion),
                    "anchor_path": anchor_path,
                    "between_path": between_path,
                })
    if not pairs:
        raise ValueError("No safe, orientation-diverse pilot pair")
    pair = max(pairs, key=lambda p: (
        min(p["first"]["valid_rate"], p["second"]["valid_rate"]),
        p["first"]["valid_rate"] * p["second"]["valid_rate"],
        p["relative_board_angle_deg"],
        -p["motion_norm_rad"],
    ))

    poses = []
    previous = anchor
    for index, candidate in enumerate((pair["first"], pair["second"]), 1):
        q = candidate["q"]
        poses.append({
            "id": f"pilot_noise_{index:02d}",
            "source_id": candidate["source_id"],
            "joints_rad": dict(zip(URDF_NAMES, q.tolist(), strict=True)),
            "noise_valid_rate": candidate["valid_rate"],
            "corner_median": candidate["corner_median"],
            "corner_p10": candidate["corner_p10"],
            "duration_from_previous_s": duration_s(previous, q),
            "hardware_approved": False,
            "calibration_fit_eligible": False,
        })
        previous = q

    output = {
        "kind": "TWO_POSE_VISIBILITY_QUALIFICATION_PILOT",
        "purpose": "Verify real image visibility of two noise-aware poses; do not fit calibration",
        "source_plan": str(args.plan),
        "poses": poses,
        "relative_board_angle_deg": pair["relative_board_angle_deg"],
        "minimum_nominal_clearance_m": pair["minimum_gap_m"],
        "motion_norm_rad": pair["motion_norm_rad"],
        "paths": [pair["anchor_path"], pair["between_path"]],
        "capture_policy": {
            "frames_per_pose": 3,
            "minimum_frame_spacing_s": 0.2,
            "required_corner_median": 12,
            "maximum_pnp_rms_px": 1.5,
            "on_first_pose_failure": "Hold and end pilot; do not move to pose 2",
            "on_any_control_or_camera_fault": "Hold and end pilot",
        },
        "commands_sent": 0,
        "automatic_execution": False,
        "hardware_approved": False,
        "valid_for_calibration": False,
    }
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "pilot_plan.json").write_text(json.dumps(output, indent=2) + "\n")

    source_sheet = args.plan.parent / "selected_noise_views.jpg"
    sheet = Image.open(source_sheet)
    tiles = []
    for candidate in (pair["first"], pair["second"]):
        rank = candidate["plan_rank"]
        x, y = (rank % 4) * 320, (rank // 4) * 266
        tile = sheet.crop((x, y, x + 320, y + 266))
        ImageDraw.Draw(tile).text((6, 246), candidate["source_id"], fill="black")
        tiles.append(tile)
    contact = Image.new("RGB", (640, 266), "white")
    contact.paste(tiles[0], (0, 0))
    contact.paste(tiles[1], (320, 0))
    contact.save(args.output / "pilot_views.jpg", quality=95)

    readme = f"""# Two-pose calibration visibility pilot

No robot command has been sent. This file only freezes the next proposed test.

1. `{poses[0]['id']}` / `{poses[0]['source_id']}`: noise-valid {poses[0]['noise_valid_rate']:.1%}
2. `{poses[1]['id']}` / `{poses[1]['source_id']}`: noise-valid {poses[1]['noise_valid_rate']:.1%}

The board orientation differs by {pair['relative_board_angle_deg']:.2f} degrees.
The two screened paths have at least {pair['minimum_gap_m'] * 1000:.2f} mm nominal clearance.

The future live pilot needs a fresh explicit approval. At each pose, collect
three distinct frames. If pose 1 has median corners below 12, or any control or
camera fault occurs, Hold and end without moving to pose 2. Passing this pilot
only qualifies image visibility; it is not calibration-fit evidence.
"""
    (args.output / "README.md").write_text(readme)
    print(json.dumps({
        "output": str(args.output),
        "poses": [pose["source_id"] for pose in poses],
        "relative_board_angle_deg": pair["relative_board_angle_deg"],
        "minimum_clearance_mm": pair["minimum_gap_m"] * 1000,
        "commands_sent": 0,
    }, indent=2))


if __name__ == "__main__":
    main()
