"""Pinocchio whole-body kinematics helpers for Piper arms."""
from __future__ import annotations

from pathlib import Path

import numpy as np


class PinocchioArmKinematics:
    """FK/residual helper for one Piper arm inside the rcv_yor whole-body URDF."""

    def __init__(self, urdf_path: Path, side: str, frame_name: str | None = None):
        try:
            import pinocchio as pin
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "Pinocchio is not installed. Install it first, e.g. `pip install pin`."
            ) from exc

        self.pin = pin
        self.side = side
        self.urdf_path = Path(urdf_path)
        self.frame_name = frame_name or f"{side}_tcp"
        self.model = pin.buildModelFromUrdf(str(self.urdf_path))
        self.data = self.model.createData()
        self.q_full = pin.neutral(self.model)

        self.q_indices: list[int] = []
        self.v_indices: list[int] = []
        for name in [f"{side}_joint{i}" for i in range(1, 7)]:
            jid = self.model.getJointId(name)
            if jid >= self.model.njoints:
                raise RuntimeError(f"joint {name!r} not found in {self.urdf_path}")
            self.q_indices.append(self.model.joints[jid].idx_q)
            self.v_indices.append(self.model.joints[jid].idx_v)

        self.frame_id = self.model.getFrameId(self.frame_name)
        if self.frame_id >= len(self.model.frames):
            candidates = [
                f.name
                for f in self.model.frames
                if side in f.name and any(key in f.name for key in ("tcp", "link6", "gripper"))
            ]
            raise RuntimeError(
                f"frame {self.frame_name!r} not found in {self.urdf_path}; "
                f"candidates={candidates}"
            )

    def set_arm_q_in_full(self, q_arm: np.ndarray) -> None:
        for idx, value in zip(self.q_indices, q_arm):
            self.q_full[idx] = float(value)

    def placement(self, q_arm: np.ndarray):
        q_arm = np.asarray(q_arm, dtype=float)
        self.set_arm_q_in_full(q_arm)
        self.pin.forwardKinematics(self.model, self.data, self.q_full)
        self.pin.updateFramePlacements(self.model, self.data)
        return self.data.oMf[self.frame_id].copy()

    def pose(self, q_arm: np.ndarray) -> np.ndarray:
        placement = self.placement(q_arm)
        rpy = self.pin.rpy.matrixToRpy(placement.rotation)
        return np.concatenate((np.asarray(placement.translation), np.asarray(rpy)))

    def pose_to_se3(self, pose: np.ndarray):
        pose = np.asarray(pose, dtype=float)
        rotation = self.pin.rpy.rpyToMatrix(pose[3], pose[4], pose[5])
        return self.pin.SE3(rotation, pose[:3])

    def residual(
        self,
        current_pose: np.ndarray,
        target_pose: np.ndarray,
        pos_weight: float,
        ori_weight: float,
    ) -> np.ndarray:
        current = self.pose_to_se3(current_pose)
        target = self.pose_to_se3(target_pose)
        pos = current.translation - target.translation
        ori = self.pin.log3(target.rotation.T @ current.rotation)
        return np.concatenate((pos_weight * pos, ori_weight * ori))

    def residual_jacobian(self, q_arm: np.ndarray, target_pose: np.ndarray, pos_weight: float, ori_weight: float) -> np.ndarray:
        """현재 residual 정의에 맞는 frame Jacobian을 반환한다."""
        target = self.pose_to_se3(target_pose)
        self.set_arm_q_in_full(np.asarray(q_arm, dtype=float))
        self.pin.computeJointJacobians(self.model, self.data, self.q_full)
        self.pin.updateFramePlacements(self.model, self.data)
        frame_jac = self.pin.getFrameJacobian(
            self.model,
            self.data,
            self.frame_id,
            self.pin.ReferenceFrame.LOCAL_WORLD_ALIGNED,
        )[:, self.v_indices]
        jac = np.zeros((6, 6), dtype=float)
        jac[:3, :] = pos_weight * frame_jac[:3, :]
        jac[3:, :] = ori_weight * target.rotation.T @ frame_jac[3:, :]
        return jac

    def orientation_error_rad(self, current_pose: np.ndarray, target_pose: np.ndarray) -> float:
        current = self.pose_to_se3(current_pose)
        target = self.pose_to_se3(target_pose)
        return float(np.linalg.norm(self.pin.log3(target.rotation.T @ current.rotation)))
