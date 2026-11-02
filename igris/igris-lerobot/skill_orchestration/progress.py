"""Causal, CPU-only completion scores for the two ACT skills.

The scores predict a demonstrator's handoff, not physical grasp/release success.
Serialized models contain only parameters fitted on declared source episodes.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def causal_velocity(q: np.ndarray, timestamp: np.ndarray) -> np.ndarray:
    """Backward differences; changing future samples cannot change past output."""
    q = np.asarray(q, dtype=float)
    timestamp = np.asarray(timestamp, dtype=float)
    if q.ndim != 2 or q.shape[1] != 17 or timestamp.shape != (len(q),):
        raise ValueError("Expected q[N,17] and timestamp[N]")
    if not np.isfinite(q).all() or not np.isfinite(timestamp).all():
        raise ValueError("Nonfinite observation")
    dt = np.diff(timestamp)
    if np.any(dt <= 0):
        raise ValueError("Observation times must increase")
    result = np.zeros_like(q)
    result[1:] = np.diff(q, axis=0) / dt[:, None]
    return result


def feature_vector(q: np.ndarray, dq: np.ndarray, elapsed: np.ndarray | float) -> np.ndarray:
    q, dq = np.asarray(q, dtype=float), np.asarray(dq, dtype=float)
    elapsed = np.asarray(elapsed, dtype=float)
    if q.ndim < 1 or q.shape != dq.shape or q.shape[-1] != 17 or not np.isfinite(q).all() or not np.isfinite(dq).all():
        raise ValueError("Expected finite matching 17D joint positions and velocities")
    if not np.isfinite(elapsed).all() or np.any(elapsed < 0):
        raise ValueError("Expected nonnegative elapsed time")
    elapsed = np.broadcast_to(elapsed, q.shape[:-1])
    # Waist departure is deliberately excluded: it is a consequence of handoff.
    return np.concatenate((q[..., 3:], dq[..., 3:], np.log1p(elapsed)[..., None]), axis=-1)


def sigmoid(x: np.ndarray | float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


class ProgressModel:
    def __init__(self, artifact: dict):
        if artifact.get("schema") != "pick_place_progress_v1":
            raise ValueError("Unsupported progress artifact")
        self.artifact = artifact

    @classmethod
    def load(cls, path: str | Path) -> "ProgressModel":
        return cls(json.loads(Path(path).read_text()))

    def threshold(self, skill: str) -> float:
        return float(self.artifact["skills"][skill]["threshold"])

    def dwell_s(self, skill: str) -> float:
        return float(self.artifact["skills"][skill]["dwell_s"])

    def min_elapsed_s(self, skill: str) -> float:
        return float(self.artifact["skills"][skill]["min_elapsed_s"])

    def entry_target(self, skill: str) -> np.ndarray:
        return np.asarray(self.artifact["skills"][skill]["entry_target"], dtype=float)

    def entry_tolerance(self, skill: str) -> np.ndarray:
        return np.asarray(self.artifact["skills"][skill]["entry_tolerance"], dtype=float)

    def terminal_target(self, skill: str) -> np.ndarray:
        return np.asarray(self.artifact["skills"][skill]["terminal_target"], dtype=float)

    def entry_ready(self, skill: str, q: np.ndarray, dq: np.ndarray) -> bool:
        q, dq = np.asarray(q, dtype=float), np.asarray(dq, dtype=float)
        if q.shape != (17,) or dq.shape != (17,) or not np.isfinite(q).all() or not np.isfinite(dq).all():
            return False
        return bool(
            np.all(np.abs(q - self.entry_target(skill)) <= self.entry_tolerance(skill))
            and abs(dq[0]) <= 0.10
            and np.sqrt(np.mean(dq[3:]**2)) <= 0.10
        )

    def scores(self, skill: str, q: np.ndarray, dq: np.ndarray, elapsed: np.ndarray | float) -> np.ndarray:
        cfg = self.artifact["skills"][skill]
        x = feature_vector(q, dq, elapsed)
        if cfg["method"] == "pose_rule":
            delta = (np.asarray(q)[..., 3:] - np.asarray(cfg["terminal_target"])[3:]) / cfg["pose_scale"]
            distance = np.mean(delta**2, axis=-1)
            speed = np.sqrt(np.mean(np.asarray(dq)[..., 3:] ** 2, axis=-1))
            result = np.exp(-0.5 * distance - 0.5 * (speed / cfg["speed_scale"]) ** 2)
        else:
            x = (x - cfg["mean"]) / cfg["scale"]
            if cfg["method"] == "logistic":
                result = sigmoid(x @ np.asarray(cfg["weight"]) + cfg["bias"])
            elif cfg["method"] == "mlp":
                for layer in cfg["layers"][:-1]:
                    x = np.tanh(x @ np.asarray(layer["weight"]).T + layer["bias"])
                layer = cfg["layers"][-1]
                result = sigmoid((x @ np.asarray(layer["weight"]).T + layer["bias"])[..., 0])
            else:
                raise ValueError(f"Unknown method {cfg['method']}")
        return np.where(np.asarray(elapsed) >= cfg["min_elapsed_s"], result, 0.0)

    def score(self, skill: str, q: np.ndarray, dq: np.ndarray, elapsed: float) -> float:
        value = self.scores(skill, q, dq, elapsed)
        if np.asarray(value).shape != ():
            raise ValueError("score expects one observation; use scores for a batch")
        return float(value)
