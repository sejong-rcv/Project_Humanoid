#!/usr/bin/env python3
"""Convert an IGRIS-C GMR teleop pickle into Unity trajectory JSON."""

from __future__ import annotations

import argparse
import io
import json
import pickle
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


JOINT_ORDER = (
    "waist_yaw", "waist_roll", "waist_pitch",
    "l_hip_pitch", "l_hip_roll", "l_hip_yaw", "l_knee_pitch", "l_ankle_pitch", "l_ankle_roll",
    "r_hip_pitch", "r_hip_roll", "r_hip_yaw", "r_knee_pitch", "r_ankle_pitch", "r_ankle_roll",
    "l_shoulder_pitch", "l_shoulder_roll", "l_shoulder_yaw", "l_elbow_pitch",
    "l_wrist_yaw", "l_wrist_roll", "l_wrist_pitch",
    "r_shoulder_pitch", "r_shoulder_roll", "r_shoulder_yaw", "r_elbow_pitch",
    "r_wrist_yaw", "r_wrist_roll", "r_wrist_pitch", "neck_yaw", "neck_pitch",
)


class RestrictedNumpyUnpickler(pickle.Unpickler):
    _ALLOWED_GLOBALS = {
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy", "ndarray"),
        ("numpy", "dtype"),
    }

    def find_class(self, module: str, name: str):
        if (module, name) not in self._ALLOWED_GLOBALS:
            raise pickle.UnpicklingError(f"blocked pickle global: {module}.{name}")
        return super().find_class(module, name)


def load_pickle(path: Path) -> dict:
    payload = RestrictedNumpyUnpickler(io.BytesIO(path.read_bytes())).load()
    if not isinstance(payload, dict):
        raise ValueError("pickle root must be a dict")
    return payload


def derive_fps(payload: dict, frame_count: int) -> float:
    meta = payload.get("record_meta") or {}
    start = float(meta.get("record_start_unix", 0.0))
    end = float(meta.get("record_end_unix", 0.0))
    if frame_count > 1 and end > start:
        return (frame_count - 1) / (end - start)

    fps = float(meta.get("measured_fps", payload.get("fps", 0.0)))
    if not np.isfinite(fps) or fps <= 0.0:
        raise ValueError("could not derive a positive playback FPS")
    return fps


def load_limits(urdf_path: Path) -> tuple[np.ndarray, np.ndarray]:
    joints = {joint.get("name"): joint for joint in ET.parse(urdf_path).getroot().findall("joint")}
    lower = []
    upper = []
    for name in JOINT_ORDER:
        joint = joints.get(name)
        limit = joint.find("limit") if joint is not None else None
        if limit is None:
            raise ValueError(f"URDF limit missing for joint: {name}")
        lower.append(float(limit.get("lower")))
        upper.append(float(limit.get("upper")))
    return np.asarray(lower), np.asarray(upper)


def convert(input_path: Path, urdf_path: Path, output_path: Path) -> None:
    payload = load_pickle(input_path)
    meta = payload.get("record_meta") or {}
    if meta.get("source") != "xrobot_teleop_to_robot_w_hand":
        raise ValueError(f"unsupported record source: {meta.get('source')!r}")
    if meta.get("robot") != "robros_igris_c_v2":
        raise ValueError(f"unsupported robot: {meta.get('robot')!r}")

    qpos = np.asarray(payload.get("dof_pos"), dtype=np.float64)
    if qpos.ndim != 2 or qpos.shape[1] != len(JOINT_ORDER) or qpos.shape[0] == 0:
        raise ValueError(f"dof_pos must have shape [T, {len(JOINT_ORDER)}], got {qpos.shape}")
    if not np.isfinite(qpos).all():
        raise ValueError("dof_pos contains NaN or infinity")

    lower, upper = load_limits(urdf_path)
    outside_limits = (qpos < lower) | (qpos > upper)
    clamped_samples = int(np.count_nonzero(outside_limits))
    qpos = np.clip(qpos, lower, upper)

    fps = derive_fps(payload, qpos.shape[0])
    points = [
        {
            "time_s": round(frame_index / fps, 7),
            "positions": [round(float(value), 7) for value in positions],
        }
        for frame_index, positions in enumerate(qpos)
    ]
    trajectory = {
        "schema": "igris_joint_trajectory_v1",
        "robot": "igris_c",
        "joint_order": list(JOINT_ORDER),
        "points": points,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(trajectory, ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    duration = points[-1]["time_s"]
    print(
        f"wrote {output_path}: frames={len(points)}, joints={len(JOINT_ORDER)}, "
        f"fps={fps:.6f}, duration={duration:.6f}s, clamped_samples={clamped_samples}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--urdf", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    convert(args.input, args.urdf, args.output)


if __name__ == "__main__":
    main()
