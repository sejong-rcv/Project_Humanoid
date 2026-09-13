"""Evaluate Isaac virtual-IMU orientation against the vendor torso mount.

The comparison uses the torso link pose and world angular velocity captured by
the existing Isaac smoke.  It does not start Isaac, run a policy, or modify a
USD.  ``R_TI`` maps IMU-frame vector components into torso components.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


EXPECTED_AUDIT_SHA256 = (
    "d879eb3e1ca260dafb91bdc1dd945b61a78dfdf0f2df77018d0f2f5051a98893"
)
GRAVITY_WORLD = np.array([0.0, 0.0, -1.0], dtype=np.float64)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def axis_rotation(axis: str, angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)
    if axis == "z":
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)
    raise ValueError(f"unknown axis: {axis}")


def quat_wxyz_to_matrix(value: list[float] | np.ndarray) -> np.ndarray:
    q = np.asarray(value, dtype=np.float64)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def first6_error(
    world_from_torso: np.ndarray,
    omega_world: np.ndarray,
    actual_torso_from_imu: np.ndarray,
    assumed_torso_from_imu: np.ndarray,
) -> np.ndarray:
    """Return reconstructed-minus-true torso gyro/gravity.

    The virtual Isaac sensor is mounted with ``actual_torso_from_imu`` while
    the downstream observation converter retains the vendor nominal mount.
    """

    torso_from_world = world_from_torso.T
    omega_torso = torso_from_world @ omega_world
    gravity_torso = torso_from_world @ GRAVITY_WORLD

    omega_imu = actual_torso_from_imu.T @ omega_torso
    world_from_imu = world_from_torso @ actual_torso_from_imu

    reconstructed_omega_torso = assumed_torso_from_imu @ omega_imu
    reconstructed_world_from_torso = (
        world_from_imu @ assumed_torso_from_imu.T
    )
    reconstructed_gravity_torso = reconstructed_world_from_torso.T @ GRAVITY_WORLD
    return np.concatenate(
        (
            reconstructed_omega_torso - omega_torso,
            reconstructed_gravity_torso - gravity_torso,
        )
    )


def metrics(errors: np.ndarray) -> dict[str, float]:
    gyro_norm = np.linalg.norm(errors[:, :3], axis=1)
    gravity_norm = np.linalg.norm(errors[:, 3:], axis=1)
    combined_norm = np.linalg.norm(errors, axis=1)
    return {
        "samples": int(errors.shape[0]),
        "max_abs_component": float(np.max(np.abs(errors))),
        "gyro_vector_rmse_rad_s": float(np.sqrt(np.mean(gyro_norm**2))),
        "gravity_vector_rmse": float(np.sqrt(np.mean(gravity_norm**2))),
        "combined_vector_rmse": float(np.sqrt(np.mean(combined_norm**2))),
    }


def random_rotations(count: int, rng: np.random.Generator) -> np.ndarray:
    q = rng.normal(size=(count, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return np.asarray([quat_wxyz_to_matrix(value) for value in q])


def candidate_mounts(nominal: np.ndarray) -> dict[str, np.ndarray]:
    candidates = {
        "vendor_nominal_y_plus_90": nominal,
        "identity": np.eye(3),
        "wrong_inverse_y_minus_90": axis_rotation("y", -math.pi / 2),
    }
    for degrees in (1, 3, 5):
        for axis in "xyz":
            for sign, label in ((1, "plus"), (-1, "minus")):
                delta = axis_rotation(axis, sign * math.radians(degrees))
                candidates[f"nominal_{axis}_{label}_{degrees}deg"] = delta @ nominal
    return candidates


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--synthetic-samples", type=int, default=20_000)
    args = parser.parse_args()

    audit_hash = sha256(args.audit)
    if audit_hash != EXPECTED_AUDIT_SHA256:
        raise RuntimeError(f"unexpected Isaac audit hash: {audit_hash}")
    audit = json.loads(args.audit.read_text())
    samples = audit["samples"]
    if not samples:
        raise RuntimeError("Isaac audit has no torso samples")

    # MuJoCo site quaternion wxyz=[cos(pi/4), 0, sin(pi/4), 0].
    nominal = axis_rotation("y", math.pi / 2)
    candidates = candidate_mounts(nominal)

    actual_rotations = np.asarray(
        [quat_wxyz_to_matrix(row["torso_quaternion_world_wxyz_env0"]) for row in samples]
    )
    actual_omegas = np.asarray(
        [row["torso_angular_velocity_world_env0"] for row in samples], dtype=np.float64
    )

    rng = np.random.default_rng(20260912)
    synthetic_rotations = random_rotations(args.synthetic_samples, rng)
    synthetic_omegas = rng.normal(size=(args.synthetic_samples, 3))
    synthetic_omegas /= np.linalg.norm(synthetic_omegas, axis=1, keepdims=True)

    actual_results = {}
    synthetic_results = {}
    for name, mount in candidates.items():
        actual_errors = np.asarray(
            [
                first6_error(rotation, omega, mount, nominal)
                for rotation, omega in zip(actual_rotations, actual_omegas)
            ]
        )
        synthetic_errors = np.asarray(
            [
                first6_error(rotation, omega, mount, nominal)
                for rotation, omega in zip(synthetic_rotations, synthetic_omegas)
            ]
        )
        actual_results[name] = metrics(actual_errors)
        synthetic_results[name] = metrics(synthetic_errors)

    nominal_error = actual_results["vendor_nominal_y_plus_90"]["max_abs_component"]
    if nominal_error > 1e-12:
        raise RuntimeError(f"nominal placement failed exact reconstruction: {nominal_error}")

    result = {
        "schema": "igris-c.isaac-imu-placement-audit.v1",
        "status": "PASS",
        "input": {"path": str(args.audit), "sha256": audit_hash},
        "isaac_runtime_evidence": {
            "body_name": audit["body_name"],
            "body_index": audit["body_index"],
            "recorded_samples_used": len(samples),
            "runtime_checks": audit["checks"],
            "runtime_environment_samples": audit["torso_vs_pelvis_nonzero_env_checks"],
            "hook_vs_independent_oracle_max_abs": audit[
                "max_hook_vs_independent_isaac_oracle_abs"
            ],
        },
        "recommended_virtual_imu": {
            "parent_body": "torso",
            "local_position_m": [0.05, 0.0, 0.047],
            "local_quaternion_wxyz": [math.sqrt(0.5), 0.0, math.sqrt(0.5), 0.0],
            "torso_from_imu_rotation": nominal.tolist(),
        },
        "actual_isaac_smoke_samples": actual_results,
        "normalized_synthetic_sensitivity": {
            "description": "random torso attitudes and unit-magnitude angular velocity; gyro RMSE therefore scales linearly with rad/s magnitude",
            "samples": args.synthetic_samples,
            "candidates": synthetic_results,
        },
        "position_invariance": {
            "first6_depends_on_position": False,
            "reason": "rigid-body angular velocity and projected gravity do not contain a lever-arm term",
            "accelerometer_boundary": "linear acceleration would require alpha cross r and omega cross (omega cross r)",
        },
        "limits": [
            "Offline placement sensitivity over an existing Isaac smoke; no new Isaac or policy run.",
            "The audit stores eight representative env0 states although the runtime hook was checked 25 times over 16 environments.",
            "Noise, filtering, bias, sensor update rate, and real-hardware mount calibration are not modeled.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
