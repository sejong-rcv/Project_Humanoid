#!/usr/bin/env python3
"""실시간 end-effector pose를 Piper joint target으로 바꾸는 최소 IK solver."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from rcv_yor.piper_teleop.pin_kinematics import PinocchioArmKinematics


DEFAULT_URDF_PATH = Path(__file__).resolve().parents[4] / "assets" / "rcv_yor" / "rcv_yor_no_gripper.urdf"

PIPER_LIMITS = np.asarray(
    [
        [-2.6180, +2.1680],
        [0.0000, +3.1400],
        [-2.9670, +0.0000],
        [-1.7450, +1.7450],
        [-1.2200, +1.2200],
        [-2.0944, +2.0944],
    ],
    dtype=float,
)
DEFAULT_JOINT_LIMIT_MARGIN = 0.01


@dataclass(frozen=True)
class IKSolverConfig:
    """IK solver 수치 파라미터."""

    pos_weight: float = 1.0
    ori_weight: float = 0.20
    damping: float = 0.05
    fd_eps: float = 1e-4
    max_iters: int = 12
    max_step: float = 0.08
    pos_tol: float = 0.003
    ori_tol: float = float(np.deg2rad(2.0))
    seed_weight: float = 0.08
    use_limits: bool = True
    joint_limits: np.ndarray = field(default_factory=lambda: PIPER_LIMITS.copy())
    joint_limit_margin: float = DEFAULT_JOINT_LIMIT_MARGIN


class PiperIKSolver:
    """EE pose를 받아 Piper joint target을 반환하는 IK solver.

    입력:
      target_pose: shape=(6,), [x, y, z, roll, pitch, yaw]
      seed_q: shape=(6,), IK 초기값으로 쓸 현재/이전 joint angle(rad)

    출력:
      q_target: shape=(6,), 로봇에 보낼 joint target(rad)
      info: success, iters, pos_err(m), ori_err(rad), res_norm을 담은 dict
    """

    def __init__(
        self,
        side: str,
        urdf_path: Path = DEFAULT_URDF_PATH,
        ee_frame: str | None = None,
        config: IKSolverConfig | None = None,
    ):
        """Pinocchio kinematics와 IK 설정을 준비한다."""
        self.side = side
        self.base_frame = f"{side}_base_link"
        self.kin = PinocchioArmKinematics(urdf_path, side, ee_frame)
        self.config = config or IKSolverConfig()
        self.last_q: np.ndarray | None = None
        self.base_frame_id = self.kin.model.getFrameId(self.base_frame)
        if self.base_frame_id >= len(self.kin.model.frames):
            raise RuntimeError(f"base frame {self.base_frame!r} not found in {urdf_path}")
        self._validate_config()

    def solve(self, target_pose: np.ndarray, seed_q: np.ndarray) -> tuple[np.ndarray, dict]:
        """target_pose 하나를 seed_q 기준으로 IK solve한다."""
        cfg = self.config
        target_pose = np.asarray(target_pose, dtype=float)
        q = np.asarray(seed_q, dtype=float).copy()
        if target_pose.shape != (6,):
            raise ValueError("target_pose must have shape (6,)")
        if q.shape != (6,):
            raise ValueError("seed_q must have shape (6,)")
        if cfg.use_limits:
            q = self._clip_to_limits(q)

        last_pose = self.kin.pose(q)
        last_res = self.kin.residual(last_pose, target_pose, cfg.pos_weight, cfg.ori_weight)
        for it in range(cfg.max_iters):
            pos_err = float(np.linalg.norm(last_pose[:3] - target_pose[:3]))
            ori_err = self.kin.orientation_error_rad(last_pose, target_pose)
            if pos_err <= cfg.pos_tol and ori_err <= cfg.ori_tol:
                info = self._make_info(True, it, pos_err, ori_err, last_res)
                self.last_q = q.copy()
                return q, info

            jac = self.kin.residual_jacobian(q, target_pose, cfg.pos_weight, cfg.ori_weight)

            seed_res = q - seed_q
            lhs = jac.T @ jac + ((cfg.damping**2) + (cfg.seed_weight**2)) * np.eye(6)
            rhs = -jac.T @ last_res - (cfg.seed_weight**2) * seed_res
            try:
                dq = np.linalg.solve(lhs, rhs)
            except np.linalg.LinAlgError:
                dq = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
            q = q + np.clip(dq, -cfg.max_step, cfg.max_step)
            if cfg.use_limits:
                q = self._clip_to_limits(q)
            last_pose = self.kin.pose(q)
            last_res = self.kin.residual(last_pose, target_pose, cfg.pos_weight, cfg.ori_weight)

        info = self._make_info(
            False,
            cfg.max_iters,
            float(np.linalg.norm(last_pose[:3] - target_pose[:3])),
            self.kin.orientation_error_rad(last_pose, target_pose),
            last_res,
        )
        self.last_q = q.copy()
        return q, info

    def solve_realtime(self, target_pose: np.ndarray, current_q: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
        """실시간 루프용 solve.

        current_q가 있으면 current_q를 seed로 쓰고, 없으면 직전 IK 결과(last_q)를 seed로 쓴다.
        """
        if current_q is None:
            if self.last_q is None:
                raise ValueError("first solve_realtime call requires current_q")
            seed_q = self.last_q
        else:
            seed_q = current_q
        return self.solve(target_pose, seed_q)

    def solve_base_pose(
        self,
        pos: np.ndarray,
        quat: np.ndarray,
        current_q: np.ndarray | None = None,
        *,
        quat_order: str = "xyzw",
    ) -> tuple[np.ndarray, dict]:
        """arm base 기준 [pos, quat] EE target을 whole-body frame으로 변환한 뒤 IK를 푼다.

        ZMQ에서 들어오는 left/right pose가 각각 left_base_link/right_base_link 기준이면
        이 메서드를 사용한다.
        """
        target_pose = self.base_pose_to_world_pose(pos, quat, quat_order=quat_order)
        q_target, info = self.solve_realtime(target_pose, current_q=current_q)
        info["target_pose_world"] = target_pose
        return q_target, info

    def base_pose_to_world_pose(self, pos: np.ndarray, quat: np.ndarray, *, quat_order: str = "xyzw") -> np.ndarray:
        """arm base 기준 pose를 IK가 쓰는 whole-body root 기준 pose로 바꾼다."""
        pos = np.asarray(pos, dtype=float)
        quat = np.asarray(quat, dtype=float)
        if pos.shape != (3,):
            raise ValueError("pos must have shape (3,)")
        if quat.shape != (4,):
            raise ValueError("quat must have shape (4,)")

        base_to_target = self.kin.pin.SE3(_quat_to_rot(quat, quat_order), pos)
        world_to_target = self._world_to_base() * base_to_target
        rpy = self.kin.pin.rpy.matrixToRpy(world_to_target.rotation)
        return np.concatenate((np.asarray(world_to_target.translation), np.asarray(rpy)))

    def reset(self, seed_q: np.ndarray | None = None) -> None:
        """직전 IK 결과 seed를 초기화한다."""
        self.last_q = None if seed_q is None else np.asarray(seed_q, dtype=float).copy()

    def _world_to_base(self):
        """whole-body root 기준 arm base_link placement를 반환한다."""
        self.kin.pin.forwardKinematics(self.kin.model, self.kin.data, self.kin.q_full)
        self.kin.pin.updateFramePlacements(self.kin.model, self.kin.data)
        return self.kin.data.oMf[self.base_frame_id].copy()

    def _clip_to_limits(self, q: np.ndarray) -> np.ndarray:
        """joint angle을 Piper joint limit보다 살짝 안쪽으로 clamp한다."""
        lower, upper = self._effective_limits()
        return np.clip(q, lower, upper)

    def _effective_limits(self) -> tuple[np.ndarray, np.ndarray]:
        """IK가 사용할 안전 joint limit을 반환한다."""
        limits = np.asarray(self.config.joint_limits, dtype=float)
        margin = float(self.config.joint_limit_margin)
        return limits[:, 0] + margin, limits[:, 1] - margin

    def _make_info(
        self,
        success: bool,
        iters: int,
        pos_err: float,
        ori_err: float,
        residual: np.ndarray,
    ) -> dict:
        """IK 결과 진단 정보를 dict로 만든다."""
        return {
            "success": success,
            "iters": iters,
            "pos_err": pos_err,
            "ori_err": ori_err,
            "res_norm": float(np.linalg.norm(residual)),
        }

    def _validate_config(self) -> None:
        """IK 설정값이 solve 가능한 범위인지 확인한다."""
        cfg = self.config
        if cfg.max_iters <= 0:
            raise ValueError("max_iters must be > 0")
        if cfg.max_step <= 0:
            raise ValueError("max_step must be > 0")
        if cfg.fd_eps <= 0:
            raise ValueError("fd_eps must be > 0")
        if cfg.damping < 0:
            raise ValueError("damping must be >= 0")
        if cfg.pos_tol < 0 or cfg.ori_tol < 0:
            raise ValueError("pos_tol and ori_tol must be >= 0")
        if cfg.seed_weight < 0:
            raise ValueError("seed_weight must be >= 0")
        if np.asarray(cfg.joint_limits, dtype=float).shape != (6, 2):
            raise ValueError("joint_limits must have shape (6, 2)")
        if cfg.joint_limit_margin < 0:
            raise ValueError("joint_limit_margin must be >= 0")
        limits = np.asarray(cfg.joint_limits, dtype=float)
        if np.any(limits[:, 0] + cfg.joint_limit_margin >= limits[:, 1] - cfg.joint_limit_margin):
            raise ValueError("joint_limit_margin is too large for joint_limits")


class BimanualPiperIKSolver:
    """left/right base 기준 EE pose를 받아 양쪽 IK를 각각 푼다."""

    def __init__(
        self,
        urdf_path: Path = DEFAULT_URDF_PATH,
        left_config: IKSolverConfig | None = None,
        right_config: IKSolverConfig | None = None,
    ):
        """left/right solver를 준비한다."""
        self.left = PiperIKSolver("left", urdf_path=urdf_path, config=left_config)
        self.right = PiperIKSolver("right", urdf_path=urdf_path, config=right_config)

    def solve_base_poses(
        self,
        left_pos: np.ndarray,
        left_quat: np.ndarray,
        right_pos: np.ndarray,
        right_quat: np.ndarray,
        *,
        current_left_q: np.ndarray | None = None,
        current_right_q: np.ndarray | None = None,
        quat_order: str = "xyzw",
    ) -> dict:
        """양쪽 base 기준 [pos, quat] target을 받아 양쪽 q_target을 반환한다."""
        left_q, left_info = self.left.solve_base_pose(
            left_pos,
            left_quat,
            current_q=current_left_q,
            quat_order=quat_order,
        )
        right_q, right_info = self.right.solve_base_pose(
            right_pos,
            right_quat,
            current_q=current_right_q,
            quat_order=quat_order,
        )
        return {
            "left_q": left_q,
            "right_q": right_q,
            "left_info": left_info,
            "right_info": right_info,
        }


def _quat_to_rot(quat: np.ndarray, quat_order: str) -> np.ndarray:
    """quaternion을 rotation matrix로 바꾼다."""
    q = np.asarray(quat, dtype=float)
    norm = float(np.linalg.norm(q))
    if norm <= 1e-12:
        raise ValueError("quat norm is too small")
    q = q / norm
    if quat_order == "xyzw":
        x, y, z, w = q
    elif quat_order == "wxyz":
        w, x, y, z = q
    else:
        raise ValueError("quat_order must be 'xyzw' or 'wxyz'")

    return np.asarray(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=float,
    )
