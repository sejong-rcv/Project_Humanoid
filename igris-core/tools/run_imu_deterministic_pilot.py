"""Run a deterministic offline IMU perturbation pilot on the torso policy.

The experiment reuses the manufacturer WalkV5 bias delta and the frozen real
post-bias stationary residual.  It only evaluates a frozen TorchScript policy;
it does not launch Isaac, contact the robot, or modify a training configuration.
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
    "post_csv": "2d7feddf0e4173b8d0d65d0110e4e6acef794938605890ead6b0f8e8bb061f97",
    "vendor_injection_model": "2991b7e55ac5d9a2cba27f6d1681695df6d5847b294b5c8be25763aed456c932",
    "vendor_input_summary": "b4b615152a71b68450ac0741891bed473b5c41ca73cb55db13c31d70240bbf09",
    "vendor_rollout_summary": "d3408359f6bf819caca7ad413e6e340ce30eb6350cf668c40e3c3c260c2b24d7",
    "student_manifest": "0c1095da4aa6c7eb1662eed8599a477a4af495119105a249b5fe1919b42e5706",
}

POLICY_PROFILES = {
    (
        "5436f7c9a9e04ade4803e03adf41084bdca91cefa299c86378adae47fdc9201e",
        "2243bcb8b33a990be444f21cf714a968fdbb1053f84ab450af069844bb66d940",
    ): "one_update_smoke",
    (
        "6e801c574e580d2a5becf4d4efe03bae2d9799d5b26921a7ca67efbd2945d7bf",
        "49479460579aa8ab1f6547857c6a2e1a4ab86ded23e42a107db2b09dc1a18f08",
    ): "torso_pilot_200_updates",
}

R_TORSO_FROM_IMU = np.array(
    [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]],
    dtype=np.float64,
)
PREVIOUS_GYRO_SLICE = slice(0, 3)
CURRENT_GYRO_SLICE = slice(58, 61)
POLICY_PERIOD_S = 0.02
ACTION_SCALE_RAD = 0.25


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_post_residual(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    time = np.asarray([float(row["elapsed_s"]) for row in rows], dtype=np.float64)
    gyro_imu = np.asarray(
        [[float(row["wx"]), float(row["wy"]), float(row["wz"])] for row in rows],
        dtype=np.float64,
    )
    if time.size < 100 or not np.all(np.diff(time) > 0):
        raise RuntimeError(f"invalid stationary series: {path}")
    time -= time[0]
    gyro_torso = np.einsum("ij,nj->ni", R_TORSO_FROM_IMU, gyro_imu)
    mean = gyro_torso.mean(axis=0)
    return time, gyro_torso - mean, mean


def zoh_at(query_time: np.ndarray, source_time: np.ndarray, values: np.ndarray) -> np.ndarray:
    indices = np.searchsorted(source_time, query_time, side="right") - 1
    indices = np.clip(indices, 0, source_time.size - 1)
    return values[indices]


def tiled_baseline(frozen: np.ndarray, sample_count: int) -> np.ndarray:
    indices = np.arange(sample_count, dtype=np.int64) % frozen.shape[0]
    return frozen[indices].copy()


def perturbation_metrics(perturbation: np.ndarray) -> dict[str, object]:
    flat = perturbation.reshape(perturbation.shape[0], -1).astype(np.float64)
    vector_norm = np.linalg.norm(flat, axis=1)
    return {
        "samples": int(flat.shape[0]),
        "element_rms_rad_s": float(np.sqrt(np.mean(flat * flat))),
        "max_abs_rad_s": float(np.max(np.abs(flat))),
        "vector_l2_rad_s": {
            "mean": float(vector_norm.mean()),
            "p50": float(np.quantile(vector_norm, 0.50)),
            "p95": float(np.quantile(vector_norm, 0.95)),
            "p99": float(np.quantile(vector_norm, 0.99)),
            "max": float(vector_norm.max()),
        },
    }


def output_metrics(
    reference: torch.Tensor, changed: torch.Tensor, joint_names: list[str]
) -> dict[str, object]:
    delta = (changed - reference).detach().cpu().numpy().astype(np.float64)
    vector_norm = np.linalg.norm(delta, axis=1)
    max_per_sample = np.max(np.abs(delta), axis=1)
    mean_abs_by_action = np.mean(np.abs(delta), axis=0)
    top_indices = np.argsort(mean_abs_by_action)[::-1][:5]
    return {
        "samples": int(delta.shape[0]),
        "max_abs_raw_action": float(np.max(np.abs(delta))),
        "raw_action_element_rmse": float(np.sqrt(np.mean(delta * delta))),
        "raw_action_vector_l2": {
            "mean": float(vector_norm.mean()),
            "p50": float(np.quantile(vector_norm, 0.50)),
            "p95": float(np.quantile(vector_norm, 0.95)),
            "p99": float(np.quantile(vector_norm, 0.99)),
            "max": float(vector_norm.max()),
        },
        "max_abs_target_delta_rad": float(ACTION_SCALE_RAD * max_per_sample.max()),
        "max_abs_target_delta_p95_rad": float(
            ACTION_SCALE_RAD * np.quantile(max_per_sample, 0.95)
        ),
        "top_action_indices_by_mean_abs_delta": [
            {
                "index": int(index),
                "joint_name": joint_names[index],
                "mean_abs_raw_action_delta": float(mean_abs_by_action[index]),
            }
            for index in top_indices
        ],
    }


def evaluate(
    model: torch.jit.ScriptModule,
    baseline: np.ndarray,
    previous_delta: np.ndarray,
    current_delta: np.ndarray,
    joint_names: list[str],
) -> tuple[dict[str, object], np.ndarray]:
    changed = baseline.copy()
    changed[:, PREVIOUS_GYRO_SLICE] += previous_delta.astype(np.float32)
    changed[:, CURRENT_GYRO_SLICE] += current_delta.astype(np.float32)
    baseline_tensor = torch.from_numpy(baseline)
    changed_tensor = torch.from_numpy(changed)
    with torch.no_grad():
        baseline_output = model(baseline_tensor)
        changed_output = model(changed_tensor)
    observation_delta = np.concatenate((previous_delta, current_delta), axis=1)
    return {
        "observation_delta": perturbation_metrics(observation_delta),
        "policy_output_delta": output_metrics(
            baseline_output, changed_output, joint_names
        ),
    }, (changed_output - baseline_output).detach().cpu().numpy().astype(np.float64)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--post-csv", type=Path, required=True)
    parser.add_argument("--vendor-injection-model", type=Path, required=True)
    parser.add_argument("--vendor-input-summary", type=Path, required=True)
    parser.add_argument("--vendor-rollout-summary", type=Path, required=True)
    parser.add_argument("--isaac-input", type=Path, required=True)
    parser.add_argument("--jit-policy", type=Path, required=True)
    parser.add_argument("--student-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    paths = {
        "post_csv": args.post_csv,
        "vendor_injection_model": args.vendor_injection_model,
        "vendor_input_summary": args.vendor_input_summary,
        "vendor_rollout_summary": args.vendor_rollout_summary,
        "isaac_input": args.isaac_input,
        "jit_policy": args.jit_policy,
        "student_manifest": args.student_manifest,
    }
    hashes = {name: sha256(path) for name, path in paths.items()}
    common_hashes = {name: hashes[name] for name in EXPECTED_SHA256}
    if common_hashes != EXPECTED_SHA256:
        raise RuntimeError(f"common input hash mismatch: {common_hashes}")
    policy_profile = POLICY_PROFILES.get((hashes["isaac_input"], hashes["jit_policy"]))
    if policy_profile is None:
        raise RuntimeError("unrecognized frozen input / policy pair")

    injection_model = json.loads(args.vendor_injection_model.read_text())
    vendor_input_summary = json.loads(args.vendor_input_summary.read_text())
    vendor_rollout_summary = json.loads(args.vendor_rollout_summary.read_text())
    student_manifest = json.loads(args.student_manifest.read_text())
    joint_names = student_manifest["policy_joint_names"]
    if len(joint_names) != 15 or student_manifest["history_length"] != 2:
        raise RuntimeError("unexpected student manifest interface")
    if student_manifest["observation_terms"][0] != {
        "frame": "torso",
        "name": "torso_ang_vel",
        "scale": 1.0,
        "size": 3,
    }:
        raise RuntimeError("manifest does not begin with torso angular velocity")
    sensor_bias = np.asarray(injection_model["gyro_bias_sensor_rad_s"], dtype=np.float64)
    torso_bias = R_TORSO_FROM_IMU @ sensor_bias
    recorded_torso_bias = np.asarray(
        vendor_input_summary["measured"]["steady_bias_contribution_base_rad_s"],
        dtype=np.float64,
    )
    if not np.allclose(torso_bias, recorded_torso_bias, atol=1e-15, rtol=0.0):
        raise RuntimeError("vendor torso bias transform mismatch")

    time, residual, post_mean = read_post_residual(args.post_csv)
    policy_time = np.arange(POLICY_PERIOD_S, time[-1], POLICY_PERIOD_S)
    previous_residual = zoh_at(policy_time - POLICY_PERIOD_S, time, residual)
    current_residual = zoh_at(policy_time, time, residual)

    frozen = np.load(args.isaac_input).astype(np.float32)
    if frozen.ndim != 2 or frozen.shape[1] != 116 or frozen.shape[0] < 1:
        raise RuntimeError(f"unexpected frozen input shape: {frozen.shape}")
    baseline = tiled_baseline(frozen, policy_time.size)
    model = torch.jit.load(str(args.jit_policy), map_location="cpu").eval()

    zeros = np.zeros_like(current_residual)
    plus_bias = np.broadcast_to(torso_bias, current_residual.shape)
    minus_bias = -plus_bias
    conditions = {}
    raw_deltas = {}
    definitions = {
        "plus_vendor_delta_bias": (plus_bias, plus_bias),
        "minus_vendor_delta_bias": (minus_bias, minus_bias),
        "post_centered_residual_zoh": (previous_residual, current_residual),
        "plus_vendor_delta_bias_and_post_residual_zoh": (
            plus_bias + previous_residual,
            plus_bias + current_residual,
        ),
    }
    for name, (previous_delta, current_delta) in definitions.items():
        conditions[name], raw_deltas[name] = evaluate(
            model, baseline, previous_delta, current_delta, joint_names
        )

    conditions["ideal"] = {
        "observation_delta": perturbation_metrics(np.concatenate((zeros, zeros), axis=1)),
        "policy_output_delta": {
            "samples": int(policy_time.size),
            "max_abs_raw_action": 0.0,
            "raw_action_element_rmse": 0.0,
            "raw_action_vector_l2": {
                "mean": 0.0,
                "p50": 0.0,
                "p95": 0.0,
                "p99": 0.0,
                "max": 0.0,
            },
            "max_abs_target_delta_rad": 0.0,
            "max_abs_target_delta_p95_rad": 0.0,
            "top_action_indices_by_mean_abs_delta": [],
        },
    }

    plus = raw_deltas["plus_vendor_delta_bias"]
    minus = raw_deltas["minus_vendor_delta_bias"]
    antisymmetry_error = plus + minus
    bias_response_rms = math.sqrt(0.5 * (np.mean(plus * plus) + np.mean(minus * minus)))
    local_linearity = {
        "plus_minus_output_antisymmetry_rmse": float(
            np.sqrt(np.mean(antisymmetry_error * antisymmetry_error))
        ),
        "bias_response_reference_rmse": float(bias_response_rms),
        "antisymmetry_error_fraction": float(
            np.sqrt(np.mean(antisymmetry_error * antisymmetry_error))
            / bias_response_rms
        ),
    }

    yaw = {
        name: float(values["yaw_change_deg"])
        for name, values in vendor_rollout_summary.items()
    }
    result = {
        "schema": "igris-c.imu-deterministic-offline-pilot.v1",
        "status": "PASS_OFFLINE_POLICY_SENSITIVITY_ONLY",
        "inputs": {
            name: {"path": str(path), "sha256": hashes[name]}
            for name, path in paths.items()
        },
        "experiment": {
            "policy_profile": policy_profile,
            "policy_period_s": POLICY_PERIOD_S,
            "samples": int(policy_time.size),
            "duration_s": float(policy_time[-1]),
            "frozen_baseline_rows": int(frozen.shape[0]),
            "baseline_tiling": f"row index = policy sample index modulo {frozen.shape[0]}; all comparisons are paired",
            "gyro_history_slices": {
                "previous": [PREVIOUS_GYRO_SLICE.start, PREVIOUS_GYRO_SLICE.stop],
                "current": [CURRENT_GYRO_SLICE.start, CURRENT_GYRO_SLICE.stop],
            },
            "residual_resampling": "timestamp-aware zero-order hold from recorded ~20 Hz to policy 50 Hz",
            "action_scale_rad": ACTION_SCALE_RAD,
            "policy_joint_names": joint_names,
        },
        "perturbation_sources": {
            "vendor_before_minus_after_bias_torso_rad_s": torso_bias.tolist(),
            "post_capture_absolute_mean_torso_rad_s": post_mean.tolist(),
            "post_centered_residual_axis_std_rad_s": residual.std(axis=0).tolist(),
            "note": "The vendor bias is a before-minus-after calibration delta, not an episode-bias distribution mean.",
        },
        "conditions": conditions,
        "local_linearity_check": local_linearity,
        "legacy_walkv5_closed_loop_reference": {
            "yaw_change_deg": yaw,
            "measured_minus_zero_deg": yaw["measured"] - yaw["zero"],
            "opposite_minus_zero_deg": yaw["opposite"] - yaw["zero"],
            "interpretation": "The old 700-input WalkV5 rollout did not materially change yaw under the injected bias; this is not evidence for the new 116-input torso policy.",
        },
        "interpretation_boundary": [
            "This run measures local open-loop action sensitivity of a one-update smoke policy.",
            "It does not establish closed-loop walking, yaw robustness, or a training randomization distribution.",
            "Zero-order hold preserves recorded wall-time but cannot recover real-IMU content above the ~20 Hz capture Nyquist limit.",
        ],
        "excluded": [
            "Isaac launch, GPU simulation, training, or configuration mutation",
            "new robot read, sensor write, or robot command",
            "claim that the smoke policy is deployable",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
