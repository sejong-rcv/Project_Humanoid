"""Fixed-pelvis MuJoCo tracking for GMR legs and reconstructed upper body."""

from __future__ import annotations

from collections.abc import Sequence
import numpy as np
import mujoco

from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.gmr import GmrTrajectory, GmrUpperBodyReplay
from igris_pyroki.result import UpperBodyIKResult
from igris_pyroki.sim.mujoco_model import MujocoModelBundle, load_fixed_hand_model
from igris_pyroki.upper_body import UpperBodyIK


DEFAULT_KP = np.asarray(
    [
        50, 25, 25, 500, 200, 50, 500, 50, 50, 500, 200, 50, 500, 50, 50,
        50, 50, 30, 30, 15, 15, 15, 50, 50, 30, 30, 15, 15, 15, 2, 5,
    ],
    dtype=np.float64,
)
DEFAULT_KD = np.asarray(
    [
        0.8, 0.8, 0.8, 3, 0.5, 0.5, 3, 3, 3, 3, 0.5, 0.5, 3, 3, 3,
        0.5, 0.5, 0.15, 0.15, 0.1, 0.1, 0.1, 0.5, 0.5, 0.15, 0.15,
        0.1, 0.1, 0.1, 0.05, 0.1,
    ],
    dtype=np.float64,
)


def _gain(values: np.ndarray | float, label: str) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64)
    if result.ndim == 0:
        result = np.full(31, float(result))
    if result.shape != (31,) or not np.isfinite(result).all() or np.any(result < 0.0):
        raise ValueError(f"{label} must be a non-negative scalar or 31-vector")
    return result


class FixedPelvisGmrSimulator:
    """Apply position-PD low-level tracking to each reconstructed GMR frame."""

    def __init__(
        self,
        ik: UpperBodyIK,
        trajectory: GmrTrajectory,
        *,
        kp: np.ndarray | float = DEFAULT_KP,
        kd: np.ndarray | float = DEFAULT_KD,
        bundle: MujocoModelBundle | None = None,
        results: Sequence[UpperBodyIKResult] | None = None,
    ) -> None:
        self.ik = ik
        self.trajectory = trajectory
        self.replay = GmrUpperBodyReplay(ik, trajectory)
        self.results = None if results is None else tuple(results)
        if self.results is not None and len(self.results) != trajectory.frame_count:
            raise ValueError("results length must match trajectory frame count")
        self.bundle = load_fixed_hand_model() if bundle is None else bundle
        self.model = self.bundle.model
        self.data = mujoco.MjData(self.model)
        self.kp = _gain(kp, "kp")
        self.kd = _gain(kd, "kd")
        self.steps_per_frame = max(
            1, int(round(1.0 / (trajectory.fps * self.model.opt.timestep)))
        )
        self.initial_result = (
            self.replay.solve_frame(0) if self.results is None else self.results[0]
        )
        initial = self.initial_result.q_sdk
        self._command = initial.copy()
        self._write_qpos(initial)
        mujoco.mj_forward(self.model, self.data)

    def _write_qpos(self, q_sdk: np.ndarray) -> None:
        self.data.qpos[np.asarray(self.bundle.qpos_addresses)] = q_sdk

    def measured_configuration(self) -> RobotConfiguration:
        values = self.data.qpos[np.asarray(self.bundle.qpos_addresses)]
        return RobotConfiguration.from_sdk(values)

    def track_frame(self, frame: int) -> UpperBodyIKResult:
        """Solve one recorded frame and simulate its complete 30 Hz interval."""
        index = self.trajectory._index(frame)
        result = (
            self.replay.solve_frame(index)
            if self.results is None
            else self.results[index]
        )
        destination = result.q_sdk
        qpos_addresses = np.asarray(self.bundle.qpos_addresses)
        dof_addresses = np.asarray(self.bundle.dof_addresses)
        actuator_ids = np.asarray(self.bundle.actuator_ids)
        ctrl_limits = self.model.actuator_ctrlrange[actuator_ids]
        origin = self._command.copy()
        for step in range(self.steps_per_frame):
            alpha = (step + 1) / self.steps_per_frame
            command = origin + alpha * (destination - origin)
            position = self.data.qpos[qpos_addresses]
            velocity = self.data.qvel[dof_addresses]
            torque = (
                self.kp * (command - position)
                - self.kd * velocity
                + np.asarray(self.data.qfrc_bias[dof_addresses])
            )
            self.data.ctrl[actuator_ids] = np.clip(
                torque, ctrl_limits[:, 0], ctrl_limits[:, 1]
            )
            mujoco.mj_step(self.model, self.data)
        self._command = destination.copy()
        return result
