#!/usr/bin/env python3
"""PyRoki-backed realtime IK solver with the same interface as pinocchio_ik_solver.py."""
from __future__ import annotations

import argparse
import os
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


def _cuda_device_visible() -> bool:
    """Return True when the process appears to have a CUDA device available."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and visible.strip() in ("", "-1"):
        return False
    return any(Path(path).exists() for path in ("/dev/nvidia0", "/dev/nvidiactl"))


# Prefer CUDA when it is actually visible. On robot PCs without a CUDA device,
# default to CPU so PyRoki still runs without requiring user env setup.
_FORCE_JAX_CPU = (
    "JAX_PLATFORMS" not in os.environ
    and "JAX_PLATFORM_NAME" not in os.environ
    and not _cuda_device_visible()
)
if _FORCE_JAX_CPU:
    os.environ["JAX_PLATFORMS"] = "cpu"
    logging.getLogger("jax._src.xla_bridge").setLevel(logging.CRITICAL)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import jax_dataclasses as jdc  # noqa: E402
import jaxlie  # noqa: E402
import jaxls  # noqa: E402
import pyroki  # noqa: E402
import yourdfpy  # noqa: E402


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

DEFAULT_POS_WEIGHT = 40.0
DEFAULT_ORI_WEIGHT = 4.0
DEFAULT_DAMPING = 0.05
DEFAULT_MAX_ITERS = 15
DEFAULT_MAX_STEP = 0.08
DEFAULT_POS_TOL = 0.003
DEFAULT_ORI_TOL = float(np.deg2rad(2.0))

DEFAULT_USE_JOINT_LIMIT_CONSTRAINT = True
DEFAULT_JOINT_LIMIT_MARGIN = 0.04
DEFAULT_VALID_JOINT_LIMIT_MARGIN = 0.01
DEFAULT_JOINT_LIMIT_COST_WEIGHT = 0.0
DEFAULT_JOINT_LIMIT_COST_MARGIN = 0.08
DEFAULT_VELOCITY_COST_WEIGHT = 0.0
# DEFAULT_VELOCITY_COST_WEIGHT = 0.20
DEFAULT_VELOCITY_LIMIT_DT = 1.0 / 120.0
DEFAULT_SMOOTHNESS_COST_WEIGHT = 2
DEFAULT_REST_POSE_COST_WEIGHT = 0.01
# Wrist joints have many equivalent orientation branches; keep them close to
# the current feedback q so realtime teleop does not jump to a distant branch.
DEFAULT_SMOOTHNESS_WEIGHTS_PER_JOINT = np.asarray((0.8, 0.8, 0.4, 0.8, 1.0, 2.0), dtype=float)
DEFAULT_MAX_JOINT_DELTA = np.asarray((0.5, 0.5, 0.5, 0.5, 0.5, 0.5), dtype=float)
DEFAULT_VALID_POS_TOL = 0.01
# Validity is checked against a wider bound than the optimization hard
# constraint, so no extra post-check tolerance is needed by default.
DEFAULT_VALID_LIMIT_TOL = 0.0
DEFAULT_HOLD_LAST_VALID_ON_INVALID = False

# IK용 rest pose다. config.py의 실제 packed home은 일부 관절이 limit에 가까워서
# rest cost 기본값으로 쓰기보다, limit에서 떨어진 중립 자세를 기본으로 둔다.
# DEFAULT_LEFT_REST_Q = np.asarray((0.0, 1.5708, -1.5708, 0.0, 0.0, 0.0), dtype=float)
# DEFAULT_RIGHT_REST_Q = np.asarray((0.0, 1.5708, -1.5708, 0.0, 0.0, 0.0), dtype=float)

DEFAULT_LEFT_REST_Q = np.asarray((-0.995, 2.091, -2.419, -0.991, 0.754, 1.594), dtype=float)
DEFAULT_RIGHT_REST_Q = np.asarray((0.995, 2.091, -2.419, 0.991, 0.754, -1.594), dtype=float)


def jax_runtime_summary() -> str:
    """Return a short summary of the active JAX runtime."""
    devices = ", ".join(str(device) for device in jax.devices())
    return f"backend={jax.default_backend()} devices=[{devices}]"


def _joint_limit_cost_residual_jax(q_arm, lower, upper, margin):
    margin = jnp.maximum(jnp.asarray(margin, dtype=q_arm.dtype), jnp.asarray(1e-6, dtype=q_arm.dtype))
    lower_penalty = jnp.maximum((margin - (q_arm - lower)) / margin, 0.0)
    upper_penalty = jnp.maximum((margin - (upper - q_arm)) / margin, 0.0)
    return lower_penalty - upper_penalty


@jaxls.Cost.factory
def smoothness_cost(vals, joint_var, previous_cfg, weight):
    """Penalize moving away from the previous full robot configuration."""
    return ((vals[joint_var] - previous_cfg) * weight).flatten()


@jaxls.Cost.factory
def velocity_limit_cost(vals, joint_var, previous_cfg, velocity_limits, dt, weight, joint_mask):
    """Penalize only velocity-limit violations."""
    joint_velocity = (vals[joint_var] - previous_cfg) / dt
    violation = jnp.maximum(0.0, jnp.abs(joint_velocity) - velocity_limits)
    return (violation * weight * joint_mask).flatten()


@jaxls.Cost.factory
def joint_limit_margin_cost(vals, joint_var, lower_limits, upper_limits, margin, weight, joint_mask):
    """Penalize joints that enter the soft margin near hard limits."""
    joint_values = vals[joint_var]
    upper_cost = jnp.maximum(joint_values - (upper_limits - margin), 0.0)
    lower_cost = jnp.maximum((lower_limits + margin) - joint_values, 0.0)
    residual = jnp.concatenate([upper_cost, lower_cost])
    residual_mask = jnp.concatenate([joint_mask, joint_mask])
    return (residual / margin * weight * residual_mask).flatten()


@jaxls.Cost.factory(kind="constraint_leq_zero")
def joint_limit_constraint(vals, joint_var, lower_limits, upper_limits, joint_mask):
    """Hard joint-limit inequality constraint with masked non-arm joints."""
    joint_values = vals[joint_var]
    upper_violation = joint_values - upper_limits
    lower_violation = lower_limits - joint_values
    residual = jnp.concatenate([upper_violation, lower_violation])
    residual_mask = jnp.concatenate([joint_mask, joint_mask])
    return (residual * residual_mask).flatten()


@jdc.jit
def _solve_ik_jax(
    robot: pyroki.Robot,
    target_link_index,
    target_pose7,
    joint_mask,
    initial_cfg,
    rest_cfg,
    rest_weights,
    smoothness_weights,
    pos_weight,
    ori_weight,
    velocity_weight,
    velocity_dt,
    joint_limit_margin,
    joint_limit_weight,
    lower_limits,
    upper_limits,
):
    """JAX/JAXLS IK solve matching the standalone pyroki IK server style."""
    joint_var = robot.joint_var_cls(0)
    target_pose = jaxlie.SE3(target_pose7)
    costs = [
        pyroki.costs.pose_cost_analytic_jac(
            robot,
            joint_var,
            target_pose,
            target_link_index,
            pos_weight=pos_weight,
            ori_weight=ori_weight,
            joint_mask=joint_mask,
        ),
        pyroki.costs.rest_cost(
            joint_var,
            rest_pose=rest_cfg,
            weight=rest_weights,
        ),
        smoothness_cost(
            joint_var,
            previous_cfg=initial_cfg,
            weight=smoothness_weights,
        ),
        joint_limit_constraint(
            joint_var,
            lower_limits=lower_limits,
            upper_limits=upper_limits,
            joint_mask=joint_mask,
        ),
    ]
    sol = (
        jaxls.LeastSquaresProblem(costs=costs, variables=[joint_var])
        .analyze()
        .solve(
            verbose=False,
            linear_solver="dense_cholesky",
            trust_region=jaxls.TrustRegionConfig(lambda_initial=10.0),
            termination=jaxls.TerminationConfig(max_iterations=DEFAULT_MAX_ITERS),
            initial_vals=jaxls.VarValues.make([joint_var.with_value(initial_cfg)]),
        )
    )
    return sol[joint_var]


@jdc.jit
def _solve_bimanual_ik_jax(
    robot: pyroki.Robot,
    left_link_index,
    right_link_index,
    left_target_pose7,
    right_target_pose7,
    left_joint_mask,
    right_joint_mask,
    combined_joint_mask,
    initial_cfg,
    rest_cfg,
    rest_weights,
    smoothness_weights,
    left_pos_weight,
    left_ori_weight,
    right_pos_weight,
    right_ori_weight,
    lower_limits,
    upper_limits,
):
    """Solve left and right EE targets together as one full-robot IK problem."""
    joint_var = robot.joint_var_cls(0)
    left_target_pose = jaxlie.SE3(left_target_pose7)
    right_target_pose = jaxlie.SE3(right_target_pose7)
    costs = [
        pyroki.costs.pose_cost_analytic_jac(
            robot,
            joint_var,
            left_target_pose,
            left_link_index,
            pos_weight=left_pos_weight,
            ori_weight=left_ori_weight,
            joint_mask=left_joint_mask,
        ),
        pyroki.costs.pose_cost_analytic_jac(
            robot,
            joint_var,
            right_target_pose,
            right_link_index,
            pos_weight=right_pos_weight,
            ori_weight=right_ori_weight,
            joint_mask=right_joint_mask,
        ),
        pyroki.costs.rest_cost(
            joint_var,
            rest_pose=rest_cfg,
            weight=rest_weights,
        ),
        smoothness_cost(
            joint_var,
            previous_cfg=initial_cfg,
            weight=smoothness_weights,
        ),
        joint_limit_constraint(
            joint_var,
            lower_limits=lower_limits,
            upper_limits=upper_limits,
            joint_mask=combined_joint_mask,
        ),
    ]
    sol = (
        jaxls.LeastSquaresProblem(costs=costs, variables=[joint_var])
        .analyze()
        .solve(
            verbose=False,
            linear_solver="dense_cholesky",
            trust_region=jaxls.TrustRegionConfig(lambda_initial=10.0),
            termination=jaxls.TerminationConfig(max_iterations=DEFAULT_MAX_ITERS),
            initial_vals=jaxls.VarValues.make([joint_var.with_value(initial_cfg)]),
        )
    )
    return sol[joint_var]


@dataclass(frozen=True)
class IKSolverConfig:
    """IK solver 수치 파라미터."""

    pos_weight: float = DEFAULT_POS_WEIGHT
    ori_weight: float = DEFAULT_ORI_WEIGHT
    damping: float = DEFAULT_DAMPING
    max_iters: int = DEFAULT_MAX_ITERS
    max_step: float = DEFAULT_MAX_STEP
    pos_tol: float = DEFAULT_POS_TOL
    ori_tol: float = DEFAULT_ORI_TOL
    seed_weight: float = 0.0
    velocity_weight: float = DEFAULT_VELOCITY_COST_WEIGHT
    velocity_limit_dt: float = DEFAULT_VELOCITY_LIMIT_DT
    smoothness_weight: float = DEFAULT_SMOOTHNESS_COST_WEIGHT
    rest_pose_weight: float = DEFAULT_REST_POSE_COST_WEIGHT
    joint_limit_cost_weight: float = DEFAULT_JOINT_LIMIT_COST_WEIGHT
    smoothness_weights_per_joint: np.ndarray = field(default_factory=lambda: DEFAULT_SMOOTHNESS_WEIGHTS_PER_JOINT.copy())
    max_joint_delta: np.ndarray = field(default_factory=lambda: DEFAULT_MAX_JOINT_DELTA.copy())
    use_limits: bool = DEFAULT_USE_JOINT_LIMIT_CONSTRAINT
    joint_limits: np.ndarray = field(default_factory=lambda: PIPER_LIMITS.copy())
    joint_limit_margin: float = DEFAULT_JOINT_LIMIT_MARGIN
    valid_joint_limit_margin: float = DEFAULT_VALID_JOINT_LIMIT_MARGIN
    joint_limit_cost_margin: float = DEFAULT_JOINT_LIMIT_COST_MARGIN
    rest_q: np.ndarray | None = None


class PyrokiArmKinematics:
    """PyRoki FK helper exposing the .pose(q) interface used by the receiver."""

    def __init__(
        self,
        robot: pyroki.Robot,
        side: str,
        full_default_q: np.ndarray,
        side_indices: np.ndarray,
        link_index: int,
    ):
        self.robot = robot
        self.side = side
        self.full_default_q = jnp.asarray(full_default_q, dtype=jnp.float32)
        self.side_indices = jnp.asarray(side_indices, dtype=jnp.int32)
        self.link_index = int(link_index)

        def full_q_from_side(q_arm):
            return self.full_default_q.at[self.side_indices].set(q_arm)

        def link_pose_wxyz_xyz(q_arm):
            full_q = full_q_from_side(q_arm)
            return self.robot.forward_kinematics(full_q)[self.link_index]

        self._full_q_from_side_jax = full_q_from_side
        self._link_pose_wxyz_xyz_jax = link_pose_wxyz_xyz

    def pose(self, q_arm: np.ndarray) -> np.ndarray:
        """Return robot-base frame [x, y, z, roll, pitch, yaw]."""
        pose7 = np.asarray(self._link_pose_wxyz_xyz_jax(jnp.asarray(q_arm, dtype=jnp.float32)), dtype=float)
        quat_wxyz = pose7[:4]
        pos = pose7[4:7]
        rot = _quat_to_rot(quat_wxyz, "wxyz")
        rpy = _rot_to_rpy(rot)
        return np.concatenate((pos, rpy))


class PiperIKSolver:
    """EE pose를 받아 Piper joint target을 반환하는 PyRoki-backed IK solver."""

    def __init__(
        self,
        side: str,
        urdf_path: Path = DEFAULT_URDF_PATH,
        ee_frame: str | None = None,
        config: IKSolverConfig | None = None,
        robot: pyroki.Robot | None = None,
        full_default_q: np.ndarray | None = None,
        side_indices: np.ndarray | None = None,
    ):
        self.side = side
        self.base_frame = f"{side}_base_link"
        self.ee_frame = ee_frame or f"{side}_tcp"
        self.config = config or IKSolverConfig()
        self.last_q: np.ndarray | None = None
        self.last_valid_q: np.ndarray | None = None
        self.prev_q: np.ndarray | None = None

        if robot is None:
            urdf = yourdfpy.URDF.load(str(urdf_path))
            robot = pyroki.Robot.from_urdf(urdf)
        self.robot = robot

        if full_default_q is None:
            full_default_q = np.zeros((self.robot.joints.num_actuated_joints,), dtype=float)
        self.full_default_q = np.asarray(full_default_q, dtype=float)
        if side_indices is None:
            side_indices = _side_indices(self.robot, side)
        self.side_indices = np.asarray(side_indices, dtype=int)
        self.joint_mask = self._full_mask()
        self.kin = PyrokiArmKinematics(
            self.robot,
            side,
            self.full_default_q,
            self.side_indices,
            self._link_index(self.ee_frame),
        )
        self.base_link_index = self._link_index(self.base_frame)
        self.ee_link_index = self._link_index(self.ee_frame)
        self._validate_config()

    def solve(self, target_pose: np.ndarray, seed_q: np.ndarray) -> tuple[np.ndarray, dict]:
        """target_pose 하나를 seed_q 기준으로 IK solve한다."""
        solve_started_at = time.perf_counter()
        cfg = self.config
        stage_started_at = time.perf_counter()
        target_pose = np.asarray(target_pose, dtype=float)
        q = np.asarray(seed_q, dtype=float).copy()
        if target_pose.shape != (6,):
            raise ValueError("target_pose must have shape (6,)")
        if q.shape != (6,):
            raise ValueError("seed_q must have shape (6,)")
        if cfg.use_limits:
            q = self._clip_to_limits(q)
        if self.last_valid_q is None:
            self.last_valid_q = q.copy()

        target_pose7 = jnp.asarray(_pose6_to_wxyz_xyz(target_pose), dtype=jnp.float32)
        initial_cfg = self._full_q_from_arm(q)
        rest_cfg = self._full_q_from_arm(self._rest_q())
        rest_weights = self.joint_mask * float(cfg.rest_pose_weight)
        smoothness_weights = self._full_weights(np.asarray(cfg.smoothness_weights_per_joint, dtype=float))
        smoothness_weights = smoothness_weights * float(cfg.smoothness_weight + cfg.seed_weight)
        lower_limits, upper_limits = self._full_effective_limits()
        prep_ms = (time.perf_counter() - stage_started_at) * 1000.0
        stage_started_at = time.perf_counter()
        q_full = np.asarray(
            _solve_ik_jax(
                self.robot,
                jnp.asarray(self.ee_link_index, dtype=jnp.int32),
                target_pose7,
                jnp.asarray(self.joint_mask, dtype=jnp.float32),
                jnp.asarray(initial_cfg, dtype=jnp.float32),
                jnp.asarray(rest_cfg, dtype=jnp.float32),
                jnp.asarray(rest_weights, dtype=jnp.float32),
                jnp.asarray(smoothness_weights, dtype=jnp.float32),
                jnp.asarray(cfg.pos_weight, dtype=jnp.float32),
                jnp.asarray(cfg.ori_weight, dtype=jnp.float32),
                jnp.asarray(cfg.velocity_weight, dtype=jnp.float32),
                jnp.asarray(cfg.velocity_limit_dt, dtype=jnp.float32),
                jnp.asarray(cfg.joint_limit_cost_margin, dtype=jnp.float32),
                jnp.asarray(cfg.joint_limit_cost_weight, dtype=jnp.float32),
                jnp.asarray(lower_limits, dtype=jnp.float32),
                jnp.asarray(upper_limits, dtype=jnp.float32),
            ),
            dtype=float,
        )
        jax_solve_ms = (time.perf_counter() - stage_started_at) * 1000.0
        q_candidate = np.asarray(q_full[self.side_indices], dtype=float)
        return self._finalize_candidate(
            target_pose,
            q,
            q_candidate,
            solve_started_at=solve_started_at,
            timing_ms={
                "prep": prep_ms,
                "jax_solve": jax_solve_ms,
            },
        )

    def _finalize_candidate(
        self,
        target_pose: np.ndarray,
        seed_q: np.ndarray,
        q_candidate: np.ndarray,
        *,
        solve_started_at: float,
        timing_ms: dict[str, float] | None = None,
    ) -> tuple[np.ndarray, dict]:
        """Apply the shared realtime validity/hold bookkeeping to an IK candidate."""
        cfg = self.config
        target_pose = np.asarray(target_pose, dtype=float)
        q = np.asarray(seed_q, dtype=float)
        q_candidate = np.asarray(q_candidate, dtype=float)
        timing = {} if timing_ms is None else dict(timing_ms)
        stage_started_at = time.perf_counter()
        q_candidate_delta = q_candidate - q
        max_delta = np.asarray(cfg.max_joint_delta, dtype=float)
        lower, upper = self._valid_limits()
        lower_violation = np.maximum(lower - q_candidate, 0.0)
        upper_violation = np.maximum(q_candidate - upper, 0.0)
        limit_violation_by_joint = np.maximum(lower_violation, upper_violation)
        limit_violation = float(np.max(limit_violation_by_joint))
        limit_joint_index = int(np.argmax(limit_violation_by_joint))
        limit_side = "lower" if lower_violation[limit_joint_index] >= upper_violation[limit_joint_index] else "upper"
        limit_check_ms = (time.perf_counter() - stage_started_at) * 1000.0

        stage_started_at = time.perf_counter()
        candidate_pose = self.kin.pose(q_candidate)
        candidate_pos_err = float(np.linalg.norm(candidate_pose[:3] - target_pose[:3]))
        candidate_ori_err = _orientation_error_rad(candidate_pose, target_pose)
        candidate_fk_ms = (time.perf_counter() - stage_started_at) * 1000.0
        valid_pos = candidate_pos_err <= DEFAULT_VALID_POS_TOL
        valid_limit = limit_violation <= DEFAULT_VALID_LIMIT_TOL
        valid = valid_pos and valid_limit
        hold_last_valid = (not valid) and DEFAULT_HOLD_LAST_VALID_ON_INVALID
        q_out = self.last_valid_q.copy() if hold_last_valid else q_candidate
        q_delta = q_out - q

        stage_started_at = time.perf_counter()
        returned_pose = self.kin.pose(q_out)
        pos_err = float(np.linalg.norm(returned_pose[:3] - target_pose[:3]))
        ori_err = _orientation_error_rad(returned_pose, target_pose)
        returned_fk_ms = (time.perf_counter() - stage_started_at) * 1000.0
        success = valid and pos_err <= cfg.pos_tol and ori_err <= cfg.ori_tol
        stage_started_at = time.perf_counter()
        residual = self._diagnostic_residual(q_out, q, target_pose)
        residual_ms = (time.perf_counter() - stage_started_at) * 1000.0
        info = self._make_info(success, cfg.max_iters, pos_err, ori_err, residual)
        timing.update(
            {
                "limit_check": limit_check_ms,
                "candidate_fk": candidate_fk_ms,
                "returned_fk": returned_fk_ms,
                "residual": residual_ms,
                "total_inner": (time.perf_counter() - solve_started_at) * 1000.0,
            }
        )
        info["timing_ms"] = timing
        info["clamped"] = False
        info["valid"] = bool(valid)
        info["valid_pos"] = bool(valid_pos)
        info["valid_limit"] = bool(valid_limit)
        info["valid_reason"] = (
            "ok"
            if valid
            else "+".join(
                reason
                for reason, ok in (("pos_err", valid_pos), ("limit_violation", valid_limit))
                if not ok
            )
        )
        info["success_reason"] = (
            "ok"
            if success
            else (
                info["valid_reason"]
                if not valid
                else "+".join(
                    reason
                    for reason, ok in (("pos_tol", pos_err <= cfg.pos_tol), ("ori_tol", ori_err <= cfg.ori_tol))
                    if not ok
                )
            )
        )
        info["returned_hold"] = bool(hold_last_valid)
        info["hold_source"] = "last_valid" if hold_last_valid else "candidate"
        info["candidate_pos_err"] = candidate_pos_err
        info["candidate_ori_err"] = candidate_ori_err
        info["max_joint_delta"] = float(np.max(np.abs(q_delta)))
        info["candidate_max_joint_delta"] = float(np.max(np.abs(q_candidate_delta)))
        info["max_joint_delta_exceeded"] = bool(np.any(np.abs(q_candidate_delta) > max_delta + 1e-9))
        info["limit_violation"] = limit_violation
        info["limit_joint"] = limit_joint_index + 1
        info["limit_side"] = limit_side
        info["limit_joint_value"] = float(q_candidate[limit_joint_index])
        info["limit_lower"] = float(lower[limit_joint_index])
        info["limit_upper"] = float(upper[limit_joint_index])
        self._remember_solution(q_out, valid=bool(valid))
        return q_out, info

    def solve_realtime(self, target_pose: np.ndarray, current_q: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
        """실시간 루프용 solve."""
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
        """arm base 기준 [pos, quat] target을 robot base 기준으로 변환한 뒤 IK를 푼다."""
        target_pose = self.base_pose_to_world_pose(pos, quat, quat_order=quat_order)
        q_target, info = self.solve_realtime(target_pose, current_q=current_q)
        info["target_pose_world"] = target_pose
        return q_target, info

    def base_pose_to_world_pose(self, pos: np.ndarray, quat: np.ndarray, *, quat_order: str = "xyzw") -> np.ndarray:
        """arm base 기준 pose를 robot base(root) 기준 pose로 바꾼다."""
        pos = np.asarray(pos, dtype=float)
        quat = np.asarray(quat, dtype=float)
        if pos.shape != (3,):
            raise ValueError("pos must have shape (3,)")
        if quat.shape != (4,):
            raise ValueError("quat must have shape (4,)")

        base_pose7 = np.asarray(
            self.robot.forward_kinematics(self.kin.full_default_q)[self.base_link_index],
            dtype=float,
        )
        world_to_base = _pose7_to_matrix(base_pose7)
        base_to_target = np.eye(4)
        base_to_target[:3, :3] = _quat_to_rot(quat, quat_order)
        base_to_target[:3, 3] = pos
        world_to_target = world_to_base @ base_to_target
        return np.concatenate((world_to_target[:3, 3], _rot_to_rpy(world_to_target[:3, :3])))

    def reset(self, seed_q: np.ndarray | None = None) -> None:
        """직전 IK 결과 seed를 초기화한다."""
        self.last_q = None if seed_q is None else np.asarray(seed_q, dtype=float).copy()
        self.last_valid_q = None if seed_q is None else np.asarray(seed_q, dtype=float).copy()
        self.prev_q = None if seed_q is None else np.asarray(seed_q, dtype=float).copy()

    def _link_index(self, link_name: str) -> int:
        if link_name not in self.robot.links.names:
            candidates = [name for name in self.robot.links.names if self.side in name]
            raise RuntimeError(f"link {link_name!r} not found; candidates={candidates}")
        return int(self.robot.links.names.index(link_name))

    def _clip_to_limits(self, q: np.ndarray) -> np.ndarray:
        lower, upper = self._constraint_limits()
        return np.clip(q, lower, upper)

    def _full_mask(self) -> np.ndarray:
        mask = np.zeros(self.robot.joints.num_actuated_joints, dtype=float)
        mask[self.side_indices] = 1.0
        return mask

    def _full_q_from_arm(self, q_arm: np.ndarray) -> np.ndarray:
        full_q = self.full_default_q.copy()
        full_q[self.side_indices] = np.asarray(q_arm, dtype=float)
        return full_q

    def _full_weights(self, side_weights: np.ndarray) -> np.ndarray:
        weights = np.zeros(self.robot.joints.num_actuated_joints, dtype=float)
        weights[self.side_indices] = np.asarray(side_weights, dtype=float)
        return weights

    def _full_effective_limits(self) -> tuple[np.ndarray, np.ndarray]:
        lower = np.asarray(self.robot.joints.lower_limits, dtype=float).copy()
        upper = np.asarray(self.robot.joints.upper_limits, dtype=float).copy()
        if self.config.use_limits:
            side_lower, side_upper = self._constraint_limits()
        else:
            side_lower, side_upper = self._joint_limit_bounds()
        lower[self.side_indices] = side_lower
        upper[self.side_indices] = side_upper
        return lower, upper

    def _joint_limit_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        limits = np.asarray(self.config.joint_limits, dtype=float)
        return limits[:, 0], limits[:, 1]

    def _effective_limits(self) -> tuple[np.ndarray, np.ndarray]:
        return self._constraint_limits()

    def _constraint_limits(self) -> tuple[np.ndarray, np.ndarray]:
        limits = np.asarray(self.config.joint_limits, dtype=float)
        margin = float(self.config.joint_limit_margin)
        return limits[:, 0] + margin, limits[:, 1] - margin

    def _valid_limits(self) -> tuple[np.ndarray, np.ndarray]:
        limits = np.asarray(self.config.joint_limits, dtype=float)
        margin = float(self.config.valid_joint_limit_margin)
        return limits[:, 0] + margin, limits[:, 1] - margin

    def _rest_q(self) -> np.ndarray:
        if self.config.rest_q is not None:
            return np.asarray(self.config.rest_q, dtype=float)
        if self.side == "left":
            return DEFAULT_LEFT_REST_Q.copy()
        if self.side == "right":
            return DEFAULT_RIGHT_REST_Q.copy()
        return np.zeros(6, dtype=float)

    def _remember_solution(self, q: np.ndarray, *, valid: bool = True) -> None:
        q = np.asarray(q, dtype=float).copy()
        self.prev_q = q.copy() if self.last_q is None else self.last_q.copy()
        self.last_q = q
        if valid:
            self.last_valid_q = q.copy()

    def _diagnostic_residual(self, q: np.ndarray, seed_q: np.ndarray, target_pose: np.ndarray) -> np.ndarray:
        current_pose = self.kin.pose(q)
        pos_res = self.config.pos_weight * (current_pose[:3] - target_pose[:3])
        ori_res = self.config.ori_weight * np.asarray(
            [
                _orientation_error_rad(current_pose, target_pose),
            ],
            dtype=float,
        )
        velocity_res = self.config.velocity_weight * (np.asarray(q, dtype=float) - np.asarray(seed_q, dtype=float))
        rest_res = self.config.rest_pose_weight * (np.asarray(q, dtype=float) - self._rest_q())
        return np.concatenate((pos_res, ori_res, velocity_res, rest_res))

    def _make_info(self, success: bool, iters: int, pos_err: float, ori_err: float, residual: np.ndarray) -> dict:
        return {
            "success": success,
            "iters": iters,
            "pos_err": pos_err,
            "ori_err": ori_err,
            "res_norm": float(np.linalg.norm(residual)),
        }

    def _validate_config(self) -> None:
        cfg = self.config
        if cfg.max_iters <= 0:
            raise ValueError("max_iters must be > 0")
        if cfg.max_step <= 0:
            raise ValueError("max_step must be > 0")
        if cfg.damping < 0:
            raise ValueError("damping must be >= 0")
        if cfg.seed_weight < 0:
            raise ValueError("seed_weight must be >= 0")
        if cfg.velocity_weight < 0:
            raise ValueError("velocity_weight must be >= 0")
        if cfg.velocity_limit_dt <= 0:
            raise ValueError("velocity_limit_dt must be > 0")
        if cfg.smoothness_weight < 0:
            raise ValueError("smoothness_weight must be >= 0")
        if cfg.rest_pose_weight < 0:
            raise ValueError("rest_pose_weight must be >= 0")
        if cfg.joint_limit_cost_weight < 0:
            raise ValueError("joint_limit_cost_weight must be >= 0")
        if cfg.pos_tol < 0 or cfg.ori_tol < 0:
            raise ValueError("pos_tol and ori_tol must be >= 0")
        limits = np.asarray(cfg.joint_limits, dtype=float)
        if limits.shape != (6, 2):
            raise ValueError("joint_limits must have shape (6, 2)")
        if np.any(limits[:, 0] >= limits[:, 1]):
            raise ValueError("joint_limits lower values must be < upper values")
        if cfg.joint_limit_margin < 0:
            raise ValueError("joint_limit_margin must be >= 0")
        lower, upper = self._effective_limits()
        if np.any(lower >= upper):
            raise ValueError("joint_limit_margin leaves no valid joint range")
        if cfg.joint_limit_cost_margin < 0:
            raise ValueError("joint_limit_cost_margin must be >= 0")
        if cfg.rest_q is not None and np.asarray(cfg.rest_q, dtype=float).shape != (6,):
            raise ValueError("rest_q must have shape (6,)")
        if np.asarray(cfg.smoothness_weights_per_joint, dtype=float).shape != (6,):
            raise ValueError("smoothness_weights_per_joint must have shape (6,)")
        if np.any(np.asarray(cfg.smoothness_weights_per_joint, dtype=float) < 0):
            raise ValueError("smoothness_weights_per_joint must be >= 0")
        if np.asarray(cfg.max_joint_delta, dtype=float).shape != (6,):
            raise ValueError("max_joint_delta must have shape (6,)")
        if np.any(np.asarray(cfg.max_joint_delta, dtype=float) <= 0):
            raise ValueError("max_joint_delta must be > 0")


class BimanualPiperIKSolver:
    """left/right EE pose target을 하나의 full-robot IK 문제로 함께 푼다."""

    def __init__(
        self,
        urdf_path: Path = DEFAULT_URDF_PATH,
        left_config: IKSolverConfig | None = None,
        right_config: IKSolverConfig | None = None,
    ):
        urdf = yourdfpy.URDF.load(str(urdf_path))
        robot = pyroki.Robot.from_urdf(urdf)
        default_q = np.asarray((robot.joints.lower_limits + robot.joints.upper_limits) / 2.0, dtype=float)
        default_q = np.where(np.isfinite(default_q), default_q, 0.0)
        self.left = PiperIKSolver(
            "left",
            urdf_path=urdf_path,
            config=left_config,
            robot=robot,
            full_default_q=default_q,
            side_indices=_side_indices(robot, "left"),
        )
        self.right = PiperIKSolver(
            "right",
            urdf_path=urdf_path,
            config=right_config,
            robot=robot,
            full_default_q=default_q,
            side_indices=_side_indices(robot, "right"),
        )

    def solve_world_poses(
        self,
        left_pose: np.ndarray,
        right_pose: np.ndarray,
        *,
        current_left_q: np.ndarray | None = None,
        current_right_q: np.ndarray | None = None,
    ) -> dict:
        solve_started_at = time.perf_counter()
        stage_started_at = time.perf_counter()
        left_pose = np.asarray(left_pose, dtype=float)
        right_pose = np.asarray(right_pose, dtype=float)
        if left_pose.shape != (6,) or right_pose.shape != (6,):
            raise ValueError("left_pose and right_pose must have shape (6,)")

        left_seed = self._seed_for_arm(self.left, current_left_q)
        right_seed = self._seed_for_arm(self.right, current_right_q)
        self._ensure_last_valid(self.left, left_seed)
        self._ensure_last_valid(self.right, right_seed)

        initial_cfg = self.left.full_default_q.copy()
        initial_cfg[self.left.side_indices] = left_seed
        initial_cfg[self.right.side_indices] = right_seed

        rest_cfg = self.left.full_default_q.copy()
        rest_cfg[self.left.side_indices] = self.left._rest_q()
        rest_cfg[self.right.side_indices] = self.right._rest_q()

        rest_weights = np.zeros_like(initial_cfg, dtype=float)
        rest_weights[self.left.side_indices] = float(self.left.config.rest_pose_weight)
        rest_weights[self.right.side_indices] = float(self.right.config.rest_pose_weight)

        smoothness_weights = np.zeros_like(initial_cfg, dtype=float)
        smoothness_weights[self.left.side_indices] = (
            np.asarray(self.left.config.smoothness_weights_per_joint, dtype=float)
            * float(self.left.config.smoothness_weight + self.left.config.seed_weight)
        )
        smoothness_weights[self.right.side_indices] = (
            np.asarray(self.right.config.smoothness_weights_per_joint, dtype=float)
            * float(self.right.config.smoothness_weight + self.right.config.seed_weight)
        )

        lower_limits, upper_limits = self._bimanual_effective_limits()
        combined_mask = np.maximum(self.left.joint_mask, self.right.joint_mask)
        prep_ms = (time.perf_counter() - stage_started_at) * 1000.0

        stage_started_at = time.perf_counter()
        q_full = np.asarray(
            _solve_bimanual_ik_jax(
                self.left.robot,
                jnp.asarray(self.left.ee_link_index, dtype=jnp.int32),
                jnp.asarray(self.right.ee_link_index, dtype=jnp.int32),
                jnp.asarray(_pose6_to_wxyz_xyz(left_pose), dtype=jnp.float32),
                jnp.asarray(_pose6_to_wxyz_xyz(right_pose), dtype=jnp.float32),
                jnp.asarray(self.left.joint_mask, dtype=jnp.float32),
                jnp.asarray(self.right.joint_mask, dtype=jnp.float32),
                jnp.asarray(combined_mask, dtype=jnp.float32),
                jnp.asarray(initial_cfg, dtype=jnp.float32),
                jnp.asarray(rest_cfg, dtype=jnp.float32),
                jnp.asarray(rest_weights, dtype=jnp.float32),
                jnp.asarray(smoothness_weights, dtype=jnp.float32),
                jnp.asarray(self.left.config.pos_weight, dtype=jnp.float32),
                jnp.asarray(self.left.config.ori_weight, dtype=jnp.float32),
                jnp.asarray(self.right.config.pos_weight, dtype=jnp.float32),
                jnp.asarray(self.right.config.ori_weight, dtype=jnp.float32),
                jnp.asarray(lower_limits, dtype=jnp.float32),
                jnp.asarray(upper_limits, dtype=jnp.float32),
            ),
            dtype=float,
        )
        jax_solve_ms = (time.perf_counter() - stage_started_at) * 1000.0

        left_q, left_info = self.left._finalize_candidate(
            left_pose,
            left_seed,
            q_full[self.left.side_indices],
            solve_started_at=solve_started_at,
            timing_ms={
                "bimanual_prep": prep_ms,
                "bimanual_jax_solve": jax_solve_ms,
            },
        )
        right_q, right_info = self.right._finalize_candidate(
            right_pose,
            right_seed,
            q_full[self.right.side_indices],
            solve_started_at=solve_started_at,
            timing_ms={
                "bimanual_prep": prep_ms,
                "bimanual_jax_solve": jax_solve_ms,
            },
        )
        total_ms = (time.perf_counter() - solve_started_at) * 1000.0
        left_info["solve_time_ms"] = total_ms
        right_info["solve_time_ms"] = total_ms
        left_info["target_pose_world"] = left_pose
        right_info["target_pose_world"] = right_pose
        return {
            "left_q": left_q,
            "right_q": right_q,
            "left_info": left_info,
            "right_info": right_info,
            "bimanual_solve_time_ms": total_ms,
        }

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
        left_pose = self.left.base_pose_to_world_pose(left_pos, left_quat, quat_order=quat_order)
        right_pose = self.right.base_pose_to_world_pose(right_pos, right_quat, quat_order=quat_order)
        return self.solve_world_poses(
            left_pose,
            right_pose,
            current_left_q=current_left_q,
            current_right_q=current_right_q,
        )

    def _seed_for_arm(self, arm: PiperIKSolver, current_q: np.ndarray | None) -> np.ndarray:
        if current_q is None:
            if arm.last_q is None:
                raise ValueError("first bimanual solve call requires current_left_q/current_right_q")
            seed_q = arm.last_q
        else:
            seed_q = current_q
        seed_q = np.asarray(seed_q, dtype=float).copy()
        if seed_q.shape != (6,):
            raise ValueError(f"{arm.side} seed_q must have shape (6,)")
        if arm.config.use_limits:
            seed_q = arm._clip_to_limits(seed_q)
        return seed_q

    @staticmethod
    def _ensure_last_valid(arm: PiperIKSolver, seed_q: np.ndarray) -> None:
        if arm.last_valid_q is None:
            arm.last_valid_q = np.asarray(seed_q, dtype=float).copy()

    def _bimanual_effective_limits(self) -> tuple[np.ndarray, np.ndarray]:
        lower = np.asarray(self.left.robot.joints.lower_limits, dtype=float).copy()
        upper = np.asarray(self.left.robot.joints.upper_limits, dtype=float).copy()
        lower[self.left.side_indices], upper[self.left.side_indices] = self.left._constraint_limits()
        lower[self.right.side_indices], upper[self.right.side_indices] = self.right._constraint_limits()
        return lower, upper


def _side_indices(robot: pyroki.Robot, side: str) -> np.ndarray:
    names = tuple(robot.joints.actuated_names)
    indices = [names.index(f"{side}_joint{i}") for i in range(1, 7)]
    return np.asarray(indices, dtype=int)


def _pose6_to_wxyz_xyz(pose: np.ndarray) -> np.ndarray:
    pose = np.asarray(pose, dtype=float)
    quat_wxyz = _rpy_to_quat_wxyz(pose[3], pose[4], pose[5])
    return np.concatenate((quat_wxyz, pose[:3]))


def _pose7_to_matrix(pose7_wxyz_xyz: np.ndarray) -> np.ndarray:
    pose7 = np.asarray(pose7_wxyz_xyz, dtype=float)
    mat = np.eye(4)
    mat[:3, :3] = _quat_to_rot(pose7[:4], "wxyz")
    mat[:3, 3] = pose7[4:7]
    return mat


def _orientation_error_rad(current_pose: np.ndarray, target_pose: np.ndarray) -> float:
    current_rot = _rpy_to_rot(current_pose[3], current_pose[4], current_pose[5])
    target_rot = _rpy_to_rot(target_pose[3], target_pose[4], target_pose[5])
    err_rot = target_rot.T @ current_rot
    cos_angle = np.clip((np.trace(err_rot) - 1.0) * 0.5, -1.0, 1.0)
    return float(np.arccos(cos_angle))


def _quat_to_rot(quat: np.ndarray, quat_order: str) -> np.ndarray:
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


def _rpy_to_rot(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.asarray(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=float,
    )


def _rot_to_rpy(rot: np.ndarray) -> np.ndarray:
    rot = np.asarray(rot, dtype=float)
    sy = float(np.sqrt(rot[0, 0] * rot[0, 0] + rot[1, 0] * rot[1, 0]))
    if sy > 1e-6:
        return np.asarray(
            [
                np.arctan2(rot[2, 1], rot[2, 2]),
                np.arctan2(-rot[2, 0], sy),
                np.arctan2(rot[1, 0], rot[0, 0]),
            ],
            dtype=float,
        )
    return np.asarray(
        [
            np.arctan2(-rot[1, 2], rot[1, 1]),
            np.arctan2(-rot[2, 0], sy),
            0.0,
        ],
        dtype=float,
    )


def _rpy_to_quat_wxyz(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = np.cos(roll * 0.5), np.sin(roll * 0.5)
    cp, sp = np.cos(pitch * 0.5), np.sin(pitch * 0.5)
    cy, sy = np.cos(yaw * 0.5), np.sin(yaw * 0.5)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return np.asarray([w, x, y, z], dtype=float)


def _parse_q(text: str) -> np.ndarray:
    values = [float(item.strip()) for item in text.split(",") if item.strip()]
    q = np.asarray(values, dtype=float)
    if q.shape != (6,):
        raise argparse.ArgumentTypeError(f"expected 6 comma-separated joint values, got {len(values)}")
    return q


def _self_test_joint_cases() -> list[tuple[str, np.ndarray, np.ndarray]]:
    return [
        (
            "rest/current",
            DEFAULT_LEFT_REST_Q.copy(),
            DEFAULT_RIGHT_REST_Q.copy(),
        ),
        (
            "nearby_minus",
            DEFAULT_LEFT_REST_Q + np.asarray((0.04, -0.05, 0.06, -0.04, 0.03, -0.03), dtype=float),
            DEFAULT_RIGHT_REST_Q + np.asarray((-0.04, -0.05, 0.06, 0.04, 0.03, 0.03), dtype=float),
        ),
        (
            "nearby_plus",
            DEFAULT_LEFT_REST_Q + np.asarray((-0.05, 0.04, -0.05, 0.05, -0.03, 0.04), dtype=float),
            DEFAULT_RIGHT_REST_Q + np.asarray((0.05, 0.04, -0.05, -0.05, -0.03, -0.04), dtype=float),
        ),
    ]


def _print_self_test_row(
    side: str,
    case_name: str,
    target_pose: np.ndarray,
    seed_q: np.ndarray,
    q_result: np.ndarray,
    fk_pose: np.ndarray,
    info: dict,
) -> float:
    pos_err = float(np.linalg.norm(fk_pose[:3] - target_pose[:3]))
    ori_err = _orientation_error_rad(fk_pose, target_pose)
    print(f"[self-test] {side} {case_name}")
    print(f"    target_pos={np.round(target_pose[:3], 5).tolist()} target_rpy={np.round(target_pose[3:], 5).tolist()}")
    print(f"    seed_q    ={np.round(seed_q, 5).tolist()}")
    print(f"    result_q  ={np.round(q_result, 5).tolist()}")
    print(f"    fk_pos    ={np.round(fk_pose[:3], 5).tolist()} fk_rpy={np.round(fk_pose[3:], 5).tolist()}")
    print(
        "    err: "
        f"pos={pos_err * 100.0:.2f}cm ori={np.rad2deg(ori_err):.2f}deg "
        f"info_pos={float(info.get('pos_err', float('nan'))) * 100.0:.2f}cm "
        f"success={info.get('success')} limit={info.get('limit_violation')}"
    )
    return pos_err


def run_self_test(args: argparse.Namespace) -> int:
    solver = BimanualPiperIKSolver(urdf_path=args.urdf)
    print(f"PyRoki self-test runtime: {jax_runtime_summary()}")
    print(f"URDF: {args.urdf}")
    print(f"threshold: {args.threshold * 100.0:.1f}cm")

    max_pos_err = 0.0
    for case_name, left_q_truth, right_q_truth in _self_test_joint_cases():
        left_q_truth = np.clip(left_q_truth, PIPER_LIMITS[:, 0] + 0.02, PIPER_LIMITS[:, 1] - 0.02)
        right_q_truth = np.clip(right_q_truth, PIPER_LIMITS[:, 0] + 0.02, PIPER_LIMITS[:, 1] - 0.02)
        left_target_pose = solver.left.kin.pose(left_q_truth)
        right_target_pose = solver.right.kin.pose(right_q_truth)
        solver.left.reset(seed_q=left_q_truth)
        solver.right.reset(seed_q=right_q_truth)
        result = solver.solve_world_poses(
            left_target_pose,
            right_target_pose,
            current_left_q=left_q_truth,
            current_right_q=right_q_truth,
        )
        for side, arm, target_pose, q_truth, q_result, info in (
            ("left", solver.left, left_target_pose, left_q_truth, result["left_q"], result["left_info"]),
            ("right", solver.right, right_target_pose, right_q_truth, result["right_q"], result["right_info"]),
        ):
            fk_pose = arm.kin.pose(q_result)
            max_pos_err = max(
                max_pos_err,
                _print_self_test_row(side, f"{case_name}_bimanual", target_pose, q_truth, q_result, fk_pose, info),
            )
        for side, arm, q_truth in (
            ("left", solver.left, left_q_truth),
            ("right", solver.right, right_q_truth),
        ):
            target_pose = arm.kin.pose(q_truth)
            arm.reset(seed_q=q_truth)
            q_result, info = arm.solve_realtime(target_pose, current_q=q_truth)
            fk_pose = arm.kin.pose(q_result)
            max_pos_err = max(
                max_pos_err,
                _print_self_test_row(side, case_name, target_pose, q_truth, q_result, fk_pose, info),
            )

    if args.log_targets:
        log_left_targets = (
            np.asarray((0.2303, -0.3807, 0.8922), dtype=float),
            np.asarray((0.2508, -0.3733, 0.8470), dtype=float),
        )
        log_right_targets = (
            np.asarray((-0.2550, -0.3996, 0.8462), dtype=float),
            np.asarray((-0.2436, -0.3847, 0.8528), dtype=float),
        )
        for index, (left_pos, right_pos) in enumerate(zip(log_left_targets, log_right_targets), start=1):
            for side, arm, pos, seed_q in (
                ("left", solver.left, left_pos, args.left_seed),
                ("right", solver.right, right_pos, args.right_seed),
            ):
                seed_pose = arm.kin.pose(seed_q)
                target_pose = np.concatenate((pos, seed_pose[3:]))
                arm.reset(seed_q=seed_q)
                q_result, info = arm.solve_realtime(target_pose, current_q=seed_q)
                fk_pose = arm.kin.pose(q_result)
                max_pos_err = max(
                    max_pos_err,
                    _print_self_test_row(
                        side,
                        f"log_target_{index}_seed_orientation",
                        target_pose,
                        seed_q,
                        q_result,
                        fk_pose,
                        info,
                    ),
                )

    print(f"[self-test] max_pos_err={max_pos_err:.6f}m ({max_pos_err * 100.0:.2f}cm)")
    return 0 if max_pos_err <= args.threshold else 2


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Standalone PyRoki IK solver self-test.")
    parser.add_argument("--self-test", action="store_true", help="run FK-generated reachable target IK tests")
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF_PATH, help="URDF path for the PyRoki robot")
    parser.add_argument("--threshold", type=float, default=0.01, help="maximum allowed position error in meters")
    parser.add_argument(
        "--log-targets",
        action="store_true",
        help="also test selected target positions from zmq_robot_receiver logs using seed orientation",
    )
    parser.add_argument(
        "--left-seed",
        type=_parse_q,
        default=DEFAULT_LEFT_REST_Q.copy(),
        help="comma-separated left seed q for --log-targets",
    )
    parser.add_argument(
        "--right-seed",
        type=_parse_q,
        default=DEFAULT_RIGHT_REST_Q.copy(),
        help="comma-separated right seed q for --log-targets",
    )
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = _parse_args()
    if cli_args.self_test:
        raise SystemExit(run_self_test(cli_args))
    raise SystemExit("Pass --self-test to run the standalone PyRoki IK test.")
