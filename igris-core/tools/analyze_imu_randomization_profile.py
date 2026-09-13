"""Build a provisional gyro-randomization profile from frozen stationary logs.

The profile separates session mean (episode bias candidate) from centered,
temporally correlated residuals.  It is diagnostic-only and deliberately does
not edit an Isaac configuration.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np


EXPECTED = {
    "before": "db50ab4319fa8f6df4669881f3abb7bb32edbcddc72bca622dd512aae33594c2",
    "after": "2d7feddf0e4173b8d0d65d0110e4e6acef794938605890ead6b0f8e8bb061f97",
}
AXES = ("x", "y", "z")
R_TORSO_FROM_IMU = np.array(
    [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]],
    dtype=np.float64,
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_log(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    time = np.asarray([float(row["elapsed_s"]) for row in rows], dtype=np.float64)
    gyro_imu = np.asarray(
        [[float(row["wx"]), float(row["wy"]), float(row["wz"])] for row in rows],
        dtype=np.float64,
    )
    if time.size < 100 or not np.all(np.diff(time) > 0):
        raise RuntimeError(f"invalid time series: {path}")
    gyro_torso = np.einsum("ij,nj->ni", R_TORSO_FROM_IMU, gyro_imu)
    return time - time[0], gyro_torso


def axis_dict(values: np.ndarray) -> dict[str, float]:
    return {axis: float(value) for axis, value in zip(AXES, values)}


def autocorrelation(values: np.ndarray, lag: int) -> np.ndarray:
    if lag <= 0 or lag >= values.shape[0]:
        raise ValueError("invalid lag")
    left, right = values[:-lag], values[lag:]
    denominator = np.sqrt(np.sum(left * left, axis=0) * np.sum(right * right, axis=0))
    return np.divide(
        np.sum(left * right, axis=0),
        denominator,
        out=np.zeros(3, dtype=np.float64),
        where=denominator > 0,
    )


def block_means(
    time: np.ndarray, values: np.ndarray, duration_s: float
) -> np.ndarray:
    block = np.floor(time / duration_s).astype(np.int64)
    result = []
    for index in range(int(block.max()) + 1):
        mask = block == index
        if mask.sum() >= 2:
            result.append(values[mask].mean(axis=0))
    return np.asarray(result)


def analyze(time: np.ndarray, gyro: np.ndarray) -> dict[str, object]:
    dt = float(np.median(np.diff(time)))
    mean = gyro.mean(axis=0)
    centered = gyro - mean
    std = centered.std(axis=0)
    slopes = np.asarray([np.polyfit(time, gyro[:, axis], 1)[0] for axis in range(3)])
    lag_seconds = (0.05, 0.1, 0.25, 0.5, 1.0)
    autocorr = {}
    for seconds in lag_seconds:
        lag = max(1, int(round(seconds / dt)))
        autocorr[f"{lag * dt:.6f}s"] = axis_dict(autocorrelation(centered, lag))

    left, right = centered[:-1], centered[1:]
    denominator = np.sum(left * left, axis=0)
    phi = np.divide(
        np.sum(left * right, axis=0),
        denominator,
        out=np.zeros(3, dtype=np.float64),
        where=denominator > 0,
    )
    innovation = right - phi * left
    innovation_std = innovation.std(axis=0)

    blocks = {}
    for duration in (1.0, 5.0, 10.0, 30.0):
        means = block_means(time, gyro, duration)
        blocks[f"{duration:g}s"] = {
            "blocks": int(means.shape[0]),
            "axis_mean_std_rad_s": axis_dict(means.std(axis=0)),
            "axis_min_rad_s": axis_dict(means.min(axis=0)),
            "axis_max_rad_s": axis_dict(means.max(axis=0)),
        }

    return {
        "samples": int(time.size),
        "duration_s": float(time[-1]),
        "sample_period_s_median": dt,
        "sample_rate_hz_approx": 1.0 / dt,
        "session_mean_rad_s": axis_dict(mean),
        "session_mean_norm_rad_s": float(np.linalg.norm(mean)),
        "centered_axis_std_rad_s": axis_dict(std),
        "centered_vector_rms_rad_s": float(
            np.sqrt(np.mean(np.sum(centered * centered, axis=1)))
        ),
        "centered_abs_quantiles_rad_s": {
            "p95": axis_dict(np.quantile(np.abs(centered), 0.95, axis=0)),
            "p99": axis_dict(np.quantile(np.abs(centered), 0.99, axis=0)),
        },
        "gyro_linear_slope_rad_s2": axis_dict(slopes),
        "centered_autocorrelation": autocorr,
        "ar1_at_recorded_rate": {
            "phi": axis_dict(phi),
            "innovation_std_rad_s": axis_dict(innovation_std),
            "warning": "preliminary discrete model at the recorded ~20 Hz rate; do not reuse phi directly at 50 Hz",
        },
        "block_mean_scatter": blocks,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = {"before": args.before, "after": args.after}
    hashes = {name: sha256(path) for name, path in paths.items()}
    if hashes != EXPECTED:
        raise RuntimeError(f"input hash mismatch: {hashes}")

    before = analyze(*read_log(args.before))
    after = analyze(*read_log(args.after))
    result = {
        "schema": "igris-c.imu-randomization-profile.v1",
        "status": "PROVISIONAL_REPLAY_READY_DISTRIBUTION_NOT_READY",
        "inputs": {
            name: {"path": str(path), "sha256": hashes[name]}
            for name, path in paths.items()
        },
        "frame": {
            "name": "torso",
            "assumed_mount": "R_torso_from_imu = Ry(+90 deg)",
        },
        "before_ram_bias_capture": before,
        "after_ram_bias_capture": after,
        "recommended_first_pilot": {
            "episode_bias_conditions": {
                "ideal": {axis: 0.0 for axis in AXES},
                "measured_before": before["session_mean_rad_s"],
                "measured_after": after["session_mean_rad_s"],
            },
            "residual_noise": "deterministically replay the centered post-capture torso gyro sequence before fitting a stochastic model",
            "projected_gravity_noise": "none for the first drift-only pilot",
            "history_behavior": "apply one noise sample to the current 58-value frame before the ordinary two-frame shift",
            "same_seed_pairing": True,
        },
        "not_yet_authorized_as_training_distribution": [
            "Only one valid pre-capture and one post-capture stationary session are available.",
            "The recorded stream is about 20 Hz, not the 50 Hz policy observation rate.",
            "Temperature, restart-to-restart bias, motion-dependent vibration, and axis covariance are not covered.",
            "The real physical R_torso_from_imu mount has not been independently calibrated.",
        ],
        "next_measurement_contract": {
            "mode": "stationary read-only, no sensor write and no robot command",
            "minimum_sessions": 5,
            "duration_s_each": 120,
            "capture_rate_hz": 50,
            "strata": ["cold start", "warm state", "sensor restart"],
            "record": [
                "raw gyro",
                "filter quaternion",
                "sensor timestamp",
                "host monotonic timestamp",
                "temperature if exposed",
            ],
        },
        "excluded": [
            "Isaac configuration mutation",
            "training or rollout",
            "new robot access or calibration",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
