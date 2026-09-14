"""Validated GMR trajectory loading and three-pose upper-body replay."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import pickle
from collections.abc import Callable
from typing import Mapping

import numpy as np

from igris_ik.configuration import RobotConfiguration
from igris_ik.constants import UPPER_BODY_SDK_INDICES
from igris_ik.geometry import Pose, UpperBodyTargets
from igris_ik.ik import UpperBodyIK
from igris_ik.result import SolveResult


def _array(value: object, shape_tail: tuple[int, ...], label: str) -> np.ndarray:
    try:
        result = np.array(value, dtype=np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must be a finite numeric array") from exc
    if result.ndim != len(shape_tail) + 1 or result.shape[1:] != shape_tail:
        raise ValueError(f"{label} must have shape (frames, {', '.join(map(str, shape_tail))})")
    if result.shape[0] == 0 or not np.isfinite(result).all():
        raise ValueError(f"{label} must be a non-empty finite numeric array")
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class GmrTrajectory:
    """Minimal trusted GMR trajectory required for three-pose replay.

    Pickle can execute code while loading. Only use :meth:`load_pickle` with a
    file produced by a trusted pipeline.
    """

    fps: float
    root_pos: np.ndarray
    root_rot: np.ndarray
    dof_pos: np.ndarray

    def __post_init__(self) -> None:
        fps = float(self.fps)
        if not math.isfinite(fps) or fps <= 0.0:
            raise ValueError("fps must be finite and positive")
        root_pos = _array(self.root_pos, (3,), "root_pos")
        root_rot = _array(self.root_rot, (4,), "root_rot").copy()
        dof_pos = _array(self.dof_pos, (31,), "dof_pos")
        frame_count = dof_pos.shape[0]
        if root_pos.shape[0] != frame_count or root_rot.shape[0] != frame_count:
            raise ValueError("root and dof arrays must have the same frame count")
        norms = np.linalg.norm(root_rot, axis=1)
        if np.any(norms < 1e-12):
            raise ValueError("root_rot contains a zero quaternion")
        root_rot /= norms[:, None]
        root_rot.setflags(write=False)
        object.__setattr__(self, "fps", fps)
        object.__setattr__(self, "root_pos", root_pos)
        object.__setattr__(self, "root_rot", root_rot)
        object.__setattr__(self, "dof_pos", dof_pos)

    @classmethod
    def load_pickle(cls, path: str | Path) -> "GmrTrajectory":
        """Load a trusted GMR pickle and validate its minimal replay schema."""
        with Path(path).expanduser().open("rb") as stream:
            payload = pickle.load(stream)  # noqa: S301 - trusted-input API by contract
        if not isinstance(payload, Mapping):
            raise ValueError("GMR pickle root must be a mapping")
        required = ("fps", "root_pos", "root_rot", "dof_pos")
        missing = [name for name in required if name not in payload]
        if missing:
            raise ValueError(f"GMR pickle is missing fields: {missing}")
        return cls(
            fps=payload["fps"],
            root_pos=payload["root_pos"],
            root_rot=payload["root_rot"],
            dof_pos=payload["dof_pos"],
        )

    @property
    def frame_count(self) -> int:
        return int(self.dof_pos.shape[0])

    @property
    def duration_s(self) -> float:
        return self.frame_count / self.fps

    def _index(self, frame: int) -> int:
        if isinstance(frame, (bool, np.bool_)) or not isinstance(frame, (int, np.integer)):
            raise ValueError("frame must be an integer")
        index = int(frame)
        if not 0 <= index < self.frame_count:
            raise IndexError(f"frame must be in [0, {self.frame_count})")
        return index

    def configuration(self, frame: int) -> RobotConfiguration:
        return RobotConfiguration.from_sdk(self.dof_pos[self._index(frame)])

    def root_pose(self, frame: int) -> Pose:
        index = self._index(frame)
        return Pose(self.root_pos[index], self.root_rot[index])


class GmrUpperBodyReplay:
    """Reconstruct GMR upper-body motion through the live three-pose API."""

    def __init__(self, ik: UpperBodyIK, trajectory: GmrTrajectory) -> None:
        if not isinstance(ik, UpperBodyIK):
            raise ValueError("ik must be an UpperBodyIK")
        if not isinstance(trajectory, GmrTrajectory):
            raise ValueError("trajectory must be a GmrTrajectory")
        self.ik = ik
        self.trajectory = trajectory
        self._last_configuration = ik.default_configuration()
        # Every replay path builds one of these, and the first solve of each cuRobo solver
        # runs against a zero rest target until warmup() pins the package pose.
        ik.warmup(self._last_configuration)

    def reset(self) -> None:
        self._last_configuration = self.ik.default_configuration()
        self.ik.reset()

    def targets(self, frame: int) -> UpperBodyTargets:
        return self.ik.forward(self.trajectory.configuration(frame))

    def seed(self, frame: int) -> RobotConfiguration:
        reference = self.trajectory.configuration(frame).q_sdk.copy()
        reference[UPPER_BODY_SDK_INDICES] = self._last_configuration.q_sdk[
            UPPER_BODY_SDK_INDICES
        ]
        return RobotConfiguration.from_sdk(reference)

    def solve_frame(self, frame: int) -> SolveResult:
        result = self.ik.solve(self.seed(frame), self.targets(frame))
        # solve() always returns its best configuration, so seed the next frame from it
        # even when a residual threshold was missed.
        self._last_configuration = result.configuration
        return result

    def solve_all(
        self,
        progress: Callable[[int, int], None] | None = None,
    ) -> tuple[SolveResult, ...]:
        """Precompute all IK frames for deterministic recorded-rate playback."""
        self.reset()
        results: list[SolveResult] = []
        for frame in range(self.trajectory.frame_count):
            results.append(self.solve_frame(frame))
            if progress is not None:
                progress(frame + 1, self.trajectory.frame_count)
        return tuple(results)
