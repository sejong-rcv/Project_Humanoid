"""Compare frozen real-robot stationary IMU data with Isaac torso observations.

This is an offline diagnostic.  It reads existing CSVs and a frozen exported
TorchScript policy; it does not contact or command the robot or start Isaac.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch


EXPECTED_SHA256 = {
    "before_csv": "db50ab4319fa8f6df4669881f3abb7bb32edbcddc72bca622dd512aae33594c2",
    "after_csv": "2d7feddf0e4173b8d0d65d0110e4e6acef794938605890ead6b0f8e8bb061f97",
    "comparison": "57c33264caed98f7a1cfc17b7ce64e17275bbf79bc44335d8aa09bce47aeb705",
    "isaac_input": "5436f7c9a9e04ade4803e03adf41084bdca91cefa299c86378adae47fdc9201e",
    "jit_policy": "2243bcb8b33a990be444f21cf714a968fdbb1053f84ab450af069844bb66d940",
    "isaac_audit": "d879eb3e1ca260dafb91bdc1dd945b61a78dfdf0f2df77018d0f2f5051a98893",
}
R_TORSO_FROM_IMU = np.array(
    [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]],
    dtype=np.float64,
)
R_IMU_FROM_TORSO = R_TORSO_FROM_IMU.T
GRAVITY_WORLD = np.array([0.0, 0.0, -1.0], dtype=np.float64)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> dict[str, np.ndarray]:
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise RuntimeError(f"no rows in {path}")
    keys = ("elapsed_s", "qw", "qx", "qy", "qz", "yaw_deg", "wx", "wy", "wz")
    return {
        key: np.asarray([float(row[key]) for row in rows], dtype=np.float64)
        for key in keys
    }


def quaternion_matrices_wxyz(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    return np.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ),
        axis=-1,
    ).reshape((-1, 3, 3))


def vector_metrics(values: np.ndarray) -> dict[str, object]:
    mean = values.mean(axis=0)
    centered = values - mean
    return {
        "mean": mean.tolist(),
        "mean_norm": float(np.linalg.norm(mean)),
        "rms_norm": float(np.sqrt(np.mean(np.sum(values * values, axis=1)))),
        "centered_rms_norm": float(np.sqrt(np.mean(np.sum(centered * centered, axis=1)))),
        "axis_std": values.std(axis=0).tolist(),
    }


def stationary_metrics(data: dict[str, np.ndarray]) -> dict[str, object]:
    gyro_imu = np.column_stack((data["wx"], data["wy"], data["wz"]))
    gyro_torso = np.einsum("ij,nj->ni", R_TORSO_FROM_IMU, gyro_imu)
    quaternion = np.column_stack((data["qw"], data["qx"], data["qy"], data["qz"]))
    world_from_imu = quaternion_matrices_wxyz(quaternion)
    world_from_torso = np.einsum("nij,jk->nik", world_from_imu, R_IMU_FROM_TORSO)
    gravity_torso = np.einsum("nji,j->ni", world_from_torso, GRAVITY_WORLD)
    gravity_mean = gravity_torso.mean(axis=0)
    gravity_residual = gravity_torso - gravity_mean

    time = data["elapsed_s"] - data["elapsed_s"][0]
    yaw = np.unwrap(np.radians(data["yaw_deg"]))
    slope_rad_s = float(np.polyfit(time, yaw, 1)[0])
    torso_mean = gyro_torso.mean(axis=0)
    return {
        "samples": int(time.size),
        "duration_s": float(time[-1]),
        "sample_period_s_median": float(np.median(np.diff(time))),
        "yaw_linear_slope_deg_min": math.degrees(slope_rad_s) * 60.0,
        "yaw_change_deg": math.degrees(float(yaw[-1] - yaw[0])),
        "gyro_sensor": vector_metrics(gyro_imu),
        "gyro_torso_assuming_vendor_mount": vector_metrics(gyro_torso),
        "torso_mean_bias_per_20ms_rad": (torso_mean * 0.02).tolist(),
        "torso_mean_bias_two_frame_history_l2": float(
            math.sqrt(2.0) * np.linalg.norm(torso_mean)
        ),
        "projected_gravity_torso": {
            "mean": gravity_mean.tolist(),
            "start_end_vector_difference": float(
                np.linalg.norm(gravity_torso[-1] - gravity_torso[0])
            ),
            "centered_vector_rmse": float(
                np.sqrt(np.mean(np.sum(gravity_residual * gravity_residual, axis=1)))
            ),
            "max_deviation_from_mean": float(
                np.max(np.linalg.norm(gravity_residual, axis=1))
            ),
        },
    }


def output_delta(reference: torch.Tensor, changed: torch.Tensor) -> dict[str, float]:
    difference = (changed - reference).detach().cpu().numpy().astype(np.float64)
    vector_norm = np.linalg.norm(difference, axis=1)
    return {
        "samples": int(difference.shape[0]),
        "max_abs_raw_action": float(np.max(np.abs(difference))),
        "raw_action_element_rmse": float(np.sqrt(np.mean(difference * difference))),
        "raw_action_vector_rmse": float(np.sqrt(np.mean(vector_norm * vector_norm))),
        "max_abs_position_target_delta_at_scale_0_25_rad": float(
            0.25 * np.max(np.abs(difference))
        ),
    }


def policy_sensitivity(
    model_path: Path,
    input_path: Path,
    before_bias: np.ndarray,
    after_bias: np.ndarray,
) -> dict[str, object]:
    inputs_np = np.load(input_path).astype(np.float32)
    if inputs_np.shape != (48, 116):
        raise RuntimeError(f"unexpected frozen input shape: {inputs_np.shape}")
    model = torch.jit.load(str(model_path), map_location="cpu").eval()
    baseline_input = torch.from_numpy(inputs_np)
    with torch.no_grad():
        baseline_output = model(baseline_input)

    conditions = {}
    for label, bias in (("real_before_bias", before_bias), ("real_after_bias", after_bias)):
        for history_mode, indices in (
            ("current_frame_only", (58,)),
            ("steady_two_frame_history", (0, 58)),
        ):
            changed_input = baseline_input.clone()
            for start in indices:
                changed_input[:, start : start + 3] += torch.tensor(
                    bias, dtype=changed_input.dtype
                )
            with torch.no_grad():
                changed_output = model(changed_input)
            conditions[f"{label}__{history_mode}"] = {
                "torso_bias_rad_s": bias.tolist(),
                "input_l2_per_sample": float(
                    math.sqrt(len(indices)) * np.linalg.norm(bias)
                ),
                "output_delta_from_baseline": output_delta(
                    baseline_output, changed_output
                ),
            }
    return {
        "model": "one-update torso smoke export, sensitivity probe only",
        "input_shape": list(inputs_np.shape),
        "output_shape": list(baseline_output.shape),
        "conditions": conditions,
        "limit": "This is local open-loop policy sensitivity, not a rollout or evidence that a final trained policy will respond identically.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--before-csv", type=Path, required=True)
    parser.add_argument("--after-csv", type=Path, required=True)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--isaac-input", type=Path, required=True)
    parser.add_argument("--jit-policy", type=Path, required=True)
    parser.add_argument("--isaac-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    paths = {
        "before_csv": args.before_csv,
        "after_csv": args.after_csv,
        "comparison": args.comparison,
        "isaac_input": args.isaac_input,
        "jit_policy": args.jit_policy,
        "isaac_audit": args.isaac_audit,
    }
    hashes = {name: sha256(path) for name, path in paths.items()}
    if hashes != EXPECTED_SHA256:
        raise RuntimeError(f"input hash mismatch: {hashes}")

    before = stationary_metrics(read_csv(args.before_csv))
    after = stationary_metrics(read_csv(args.after_csv))
    recorded = json.loads(args.comparison.read_text())
    for measured, expected in (
        (before["yaw_linear_slope_deg_min"], recorded["before"]["yaw_linear_slope_deg_min"]),
        (after["yaw_linear_slope_deg_min"], recorded["after"]["yaw_linear_slope_deg_min"]),
    ):
        if abs(measured - expected) > 1e-9:
            raise RuntimeError("yaw slope reproduction mismatch")

    before_bias = np.asarray(before["gyro_torso_assuming_vendor_mount"]["mean"])
    after_bias = np.asarray(after["gyro_torso_assuming_vendor_mount"]["mean"])
    sensitivity = policy_sensitivity(
        args.jit_policy, args.isaac_input, before_bias, after_bias
    )
    isaac_audit = json.loads(args.isaac_audit.read_text())

    result = {
        "schema": "igris-c.real-imu-vs-isaac-torso.v1",
        "status": "PASS_OFFLINE_COMPARISON",
        "inputs": {
            name: {"path": str(path), "sha256": hashes[name]}
            for name, path in paths.items()
        },
        "real_robot": {
            "before_ram_bias_capture": before,
            "after_ram_bias_capture": after,
            "absolute_yaw_slope_reduction_percent": recorded[
                "absolute_slope_reduction_percent"
            ],
        },
        "isaac": {
            "observation_source": "named torso body_link state",
            "runtime_body_name": isaac_audit["body_name"],
            "runtime_body_index": isaac_audit["body_index"],
            "observation_noise_in_smoke": "disabled in the frozen runtime environment",
            "hook_vs_independent_oracle_max_abs": isaac_audit[
                "max_hook_vs_independent_isaac_oracle_abs"
            ],
        },
        "offline_policy_sensitivity": sensitivity,
        "interpretation": [
            "The real pre-capture mean gyro appears as a persistent torso-frame observation bias; the post-capture mean is much smaller but sample noise remains.",
            "Pure heading drift does not materially require a projected-gravity perturbation; recorded quaternion-derived gravity is reported separately.",
            "The manufacturer Ry(+90 deg) real mount is assumed, not independently calibrated on the physical robot.",
        ],
        "excluded": [
            "new robot read or command",
            "sensor write or bias capture",
            "Isaac launch, GPU use, training, or closed-loop rollout",
            "claim that the one-update smoke policy is a deployable controller",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
