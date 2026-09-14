"""Two-hand cuRobo IK over an arbitrary active-joint subset, with the PyRoki class names.

Where :class:`igris_ik.ik.UpperBodyIK` always solves waist + arms (+ neck) against two wrist
connectors and a third keypoint, :class:`HandIK` solves *only* the joints named by
:data:`JOINT_SETS` against the two ``*_hand_root`` tool frames. Everything else on the body --
legs, neck, and whichever of waist/arms the joint set leaves out -- is locked, follows the
seed configuration bit for bit, and is pushed into cuRobo's baked ``fixed_transforms`` by
:meth:`RobotModel.relock` whenever the seed moves it.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
import threading
import time
from types import MappingProxyType
from typing import Literal, Mapping, Sequence

import numpy as np

from igris_ik._rigid import rotate_vector
from igris_ik.assets import load_default_pose
from igris_ik.configuration import RobotConfiguration
from igris_ik.constants import DEFAULT_SELF_COLLISION_BUFFER_M, URDF_JOINT_NAMES
from igris_ik.geometry import HandPoses, Pose, PoseDelta, UpperBodyTargets
from igris_ik.ik import (
    _ZERO_POSE,
    _configuration,
    _cspace_costs,
    _enable_rest_cost,
    _optimizer_config,
    _orientation_error,
    _rest_target_pointers,
    _set_rest_target,
    _static_constraint_reasons,
)
from igris_ik.ik_config import IKConfig
from igris_ik.joint_map import ActiveJointMap
from igris_ik.model import RobotModel
from igris_ik.result import HandIKDiagnostics, SolveResult


JOINT_SETS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "arms": URDF_JOINT_NAMES[15:29],
        "wrists": (
            "l_wrist_yaw", "l_wrist_roll", "l_wrist_pitch",
            "r_wrist_yaw", "r_wrist_roll", "r_wrist_pitch",
        ),
        "arms_waist_yaw": ("waist_yaw",) + URDF_JOINT_NAMES[15:29],
        "arms_waist_yaw_pitch": ("waist_yaw", "waist_pitch") + URDF_JOINT_NAMES[15:29],
    }
)


def _frozen(mapping: Mapping) -> Mapping:
    return MappingProxyType(dict(mapping))


@dataclass(frozen=True)
class HandIKConfig:
    """Owned, read-only tuning of a :class:`HandIK` solver pair."""

    joint_set: Literal["arms", "wrists", "arms_waist_yaw", "arms_waist_yaw_pitch"] = "arms"
    position_axes_weight: tuple[float, float, float] = (1.0, 1.0, 1.0)
    # cuRobo scales the vector part of ``q_current * q_goal^-1``, so these are *base*-frame
    # axes, not hand-root axes: (1, 1, 0) frees rotation about base +Z.
    rotation_axes_weight: tuple[float, float, float] = (1.0, 1.0, 1.0)
    # An axis weighted at zero is not a goal, so its residual is not a failure either: with
    # ``position_axes_weight=(0, 0, 0)`` success means collision-free plus the orientation
    # residual (see HandIK.solve).
    max_position_error_m: float = 0.008
    max_orientation_error_rad: float = 0.08
    # 1.0, not UpperBodyIK's 5.0: the local solver below runs lbfgs_ik.yml (pose weights
    # 10000/500), where a rest term of 5.0 still pulled poses far from the default posture
    # off target by up to 5 mm; 1.0 measured <= 1 mm and 0.5 measured 0 mm.
    rest_weight: float = 1.0
    null_space_weight: Mapping[str, float] = field(
        default_factory=lambda: _frozen({"arm": 0.08, "waist_yaw": 1.0, "waist_pitch": 1.0})
    )
    # Below this the seed's locked joints count as unchanged and cuRobo keeps its baked
    # fixed_transforms; above it the model is relocked and the warm start dropped.
    lock_tolerance_rad: float = 1e-4
    control_dt_s: float = 1.0 / 90.0
    # Velocity-bound the local solver at control_dt_s * velocity_limit_rad_s (~0.044 rad per
    # arm joint per solve). Off by default: one solve then converges fully, which is what the
    # palm/grasp/planner callers assume when they step a goal by centimetres per call --
    # bounded, a 3 cm step left 12-24 mm on the table. UpperBodyIK keeps its bound for
    # streaming teleop.
    velocity_bounded_local: bool = False
    velocity_limit_rad_s: Mapping[str, float] = field(
        default_factory=lambda: _frozen({"arm": 4.0, "waist": 1.5})
    )
    global_num_seeds: int = 32
    local_num_iters: int = 100
    recovery_after_frames: int = 5
    self_collision_check: bool = True
    self_collision_buffer_m: float = DEFAULT_SELF_COLLISION_BUFFER_M
    device: str = "cuda:0"

    def __post_init__(self) -> None:
        if self.joint_set not in JOINT_SETS:
            raise ValueError(f"joint_set must be one of {tuple(JOINT_SETS)}")
        object.__setattr__(self, "null_space_weight", _frozen(self.null_space_weight))
        object.__setattr__(self, "velocity_limit_rad_s", _frozen(self.velocity_limit_rad_s))
        for name in ("position_axes_weight", "rotation_axes_weight"):
            weights = getattr(self, name)
            if len(weights) != 3 or any(not math.isfinite(w) or w < 0.0 for w in weights):
                raise ValueError(f"{name} must be 3 finite non-negative values")
        if not any(self.position_axes_weight) and not any(self.rotation_axes_weight):
            # No goal axis left: every solve would be pose-blind and could only ever fail on
            # self-collision.
            raise ValueError(
                "position_axes_weight and rotation_axes_weight must not both be all zero"
            )
        for name in ("max_position_error_m", "max_orientation_error_rad", "lock_tolerance_rad"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be > 0")
        if "arm" not in self.null_space_weight or self.null_space_weight["arm"] < 0.0:
            raise ValueError("null_space_weight['arm'] must be >= 0")
        for key in ("arm", "waist"):
            if key not in self.velocity_limit_rad_s or self.velocity_limit_rad_s[key] <= 0.0:
                raise ValueError(f"velocity_limit_rad_s[{key}] must be > 0")
        if not (math.isfinite(self.control_dt_s) and self.control_dt_s > 0.0):
            raise ValueError("control_dt_s must be > 0")
        if self.rest_weight <= 0.0:
            # 0 leaves cuRobo's cspace target term off, so the rest-posture pin silently
            # does nothing (see igris_ik.ik._enable_rest_cost).
            raise ValueError("rest_weight must be > 0")
        if self.local_num_iters <= 0 or self.local_num_iters % 20 != 0:
            raise ValueError("local_num_iters must be a positive multiple of 20")
        if self.global_num_seeds < 1 or self.recovery_after_frames < 0:
            raise ValueError("global_num_seeds >= 1 and recovery_after_frames >= 0 required")
        if self.self_collision_buffer_m < 0.0:
            raise ValueError("self_collision_buffer_m must be >= 0")

    # The names the waist-assist and object-control callers read.
    @property
    def max_hand_position_error_m(self) -> float:
        return self.max_position_error_m

    @property
    def max_hand_orientation_error_rad(self) -> float:
        return self.max_orientation_error_rad


def _ik_config(config: HandIKConfig) -> IKConfig:
    """The :class:`IKConfig` that carries a :class:`HandIKConfig` into :class:`RobotModel`.

    Only the fields the model reads matter here -- URDF waist/velocity limits, the cspace
    null-space weights, the solver factory flags. The waist/neck modes and the keypoint
    weights do not: ``active_joints`` supersedes the modes, and the tool-pose criteria are
    rewritten per solver in :meth:`HandIK.__init__`.
    """
    nsw = config.null_space_weight
    return IKConfig(
        waist_mode="ik",
        neck_mode="fixed",
        third_keypoint="torso",
        null_space_weight={
            "waist_yaw": nsw.get("waist_yaw", 1.0),
            "waist_pitch": nsw.get("waist_pitch", 1.0),
            "waist_roll": 1.0,
            "arm": nsw["arm"],
            "neck": 0.05,
        },
        rest_weight=config.rest_weight,
        control_dt_s=config.control_dt_s,
        velocity_limit_rad_s={
            "arm": config.velocity_limit_rad_s["arm"],
            "waist": config.velocity_limit_rad_s["waist"],
            "neck": 3.0,
        },
        global_num_seeds=config.global_num_seeds,
        local_num_iters=config.local_num_iters,
        recovery_after_frames=config.recovery_after_frames,
        self_collision_check=config.self_collision_check,
        self_collision_buffer_m=config.self_collision_buffer_m,
        device=config.device,
    )


class HandIK:
    """Solve the joints of one :data:`JOINT_SETS` entry from two hand-root poses.

    Thread-safe by serialisation, not by concurrency: one re-entrant lock covers
    ``solve``/``forward``/``warmup``/``reset`` and the relock, exactly as in
    :class:`igris_ik.ik.UpperBodyIK`.
    """

    TOOL_FRAMES = ("l_hand_root", "r_hand_root")

    def __init__(self, config: HandIKConfig = HandIKConfig(), *,
                 tool_frames: Sequence[str] | None = None) -> None:
        from curobo.types import ToolPoseCriteria

        if not isinstance(config, HandIKConfig):
            raise ValueError("config must be a HandIKConfig")
        if tool_frames is not None:
            frames = tuple(tool_frames)
            if (len(frames) != 2 or
                    any(not isinstance(name, str) or not name or name in ('torso', 'head')
                        for name in frames) or len(set(frames)) != 2):
                raise ValueError("tool_frames must name two distinct hand TCP links")
            self.TOOL_FRAMES = frames
        self.config = config
        active = JOINT_SETS[config.joint_set]
        # torso and head ride along as zero-weight goals so subclasses and diagnostics can read
        # them off the same FK; they cost nothing in the optimizer.
        self.model = RobotModel(
            _ik_config(config), active_joints=active, tool_frames=self.TOOL_FRAMES + ("torso", "head")
        )
        self.joint_map = ActiveJointMap.from_names(self.model.active_joint_names)
        self._locked_names = tuple(name for name in URDF_JOINT_NAMES if name not in active)
        self._locked_sdk = np.asarray(
            [URDF_JOINT_NAMES.index(name) for name in self._locked_names], dtype=np.int32
        )
        weights = list(config.position_axes_weight) + list(config.rotation_axes_weight)
        criteria = {
            self.TOOL_FRAMES[0]: ToolPoseCriteria(terminal_pose_axes_weight_factor=weights),
            self.TOOL_FRAMES[1]: ToolPoseCriteria(terminal_pose_axes_weight_factor=weights),
            "torso": ToolPoseCriteria(terminal_pose_axes_weight_factor=[0.0] * 6),
            "head": ToolPoseCriteria(terminal_pose_axes_weight_factor=[0.0] * 6),
        }
        self._global = self.model.make_ik_solver(
            num_seeds=config.global_num_seeds,
            optimizer_configs=["ik/particle_ik.yml", _optimizer_config("lbfgs_ik.yml", config.rest_weight)],
            optimization_dt=None,
            override_optimizer_num_iters={"particle": None, "lbfgs": None},
            velocity_regularization_weight=None,
            use_lm_seed=True,
            exit_early=False,
        )
        # lbfgs_ik.yml, not lbfgs_retarget_ik.yml: the retarget config weighs the pose goal
        # 1000/100 against the global config's 10000/500, so its rest term outweighed tens of mm
        # of hand error once the arm left the default posture (26-40 mm on the grasp alignment
        # path, against 1-12 mm for the global solver). With lbfgs_ik.yml every step measured
        # <= 1 mm at the same 9.1/9.7 ms p50/p95.
        self._local = self.model.make_ik_solver(
            num_seeds=1,
            optimizer_configs=[_optimizer_config("lbfgs_ik.yml", config.rest_weight)],
            optimization_dt=config.control_dt_s if config.velocity_bounded_local else None,
            override_optimizer_num_iters={"lbfgs": config.local_num_iters},
            velocity_regularization_weight=None,
            use_lm_seed=False,
            exit_early=False,
        )
        cspace = self.model.robot_dict["kinematics"]["cspace"]
        null_space_weight = dict(zip(cspace["joint_names"], cspace["null_space_weight"], strict=True))
        self._rest_dof_weights = [null_space_weight[name] for name in self.model.active_joint_names]
        for solver in (self._global, self._local):
            solver.update_tool_pose_criteria(criteria)
            _enable_rest_cost(solver, self._rest_dof_weights)
        self._joint_names = list(self._global.joint_names)
        self._rest_target = self.joint_map.sdk_to_active(load_default_pose().q_sdk)
        self._continuation_rest = None
        self._rest_pending = [self._global, self._local]
        self._rest_pointers: dict[int, tuple] = {}
        self._applied_rest: dict[int, np.ndarray] = {}
        self._applied_weights: dict[int, np.ndarray] = {}
        self._prev_solution = None      # torch (1, dof)
        self._prev_velocity = None      # torch (1, dof) or None
        self._local_failures = 0
        self._tool_order = [*self.TOOL_FRAMES, "torso", "head"]
        # A residual on an unweighted axis is not a failure: it was never asked for.
        self._check_position = any(config.position_axes_weight)
        self._check_orientation = any(config.rotation_axes_weight)
        self.sdk_limits = self._sdk_limits()
        self._lock = threading.RLock()   # re-entrant: warmup() calls forward()/solve()/reset()

    def _sdk_limits(self) -> tuple[np.ndarray, np.ndarray]:
        lower, upper = self.model.full_joint_limits()
        lower.setflags(write=False)
        upper.setflags(write=False)
        return lower, upper

    @staticmethod
    def default_configuration() -> RobotConfiguration:
        return load_default_pose()

    def reset(self, q_sdk: RobotConfiguration | Sequence[float] | None = None) -> None:
        """Forget the warm start; the next solve runs the global (multi-seed) solver."""
        del q_sdk  # the global solve does not use a seed; kept for API symmetry
        with self._lock:
            self._prev_solution = None
            self._prev_velocity = None
            self._local_failures = 0
            self._continuation_rest = None

    def warmup(self, q_sdk: RobotConfiguration | Sequence[float]) -> None:
        """Compile both solvers' CUDA graphs and pin their rest-posture target."""
        with self._lock:
            configuration = _configuration(q_sdk)
            hands = self.forward(configuration)
            self.reset()
            self.solve(configuration, hands.left, hands.right)   # global
            self.solve(configuration, hands.left, hands.right)   # local
            self.reset()

    def forward(self, q_sdk: RobotConfiguration | Sequence[float]) -> HandPoses:
        """Selected hand TCP poses of a 31-axis configuration, independent of the locks."""
        with self._lock:
            poses = self.model.forward_full(_configuration(q_sdk).q_sdk)
        return HandPoses(left=Pose(*poses[self.TOOL_FRAMES[0]]), right=Pose(*poses[self.TOOL_FRAMES[1]]))

    def constraint_reasons(self, q_sdk) -> tuple[str, ...]:
        """Check the actual arm configuration, including coupled wrist limits."""
        with self._lock:
            q = _configuration(q_sdk).q_sdk
            self._ensure_lock(q)
            return _static_constraint_reasons(
                self.model, self.joint_map, self._local, self._joint_names, q)

    def prime(self, q_sdk) -> None:
        """Anchor a local continuation and its rest posture at a validated capture.

        reset() restores the normal home-posture preference. Use a dedicated
        solver for planning so a captured rest posture cannot affect teleop.
        """
        import torch

        with self._lock:
            q = _configuration(q_sdk).q_sdk
            reasons = self.constraint_reasons(q)
            if reasons:
                raise ValueError("invalid initial configuration: " + ",".join(reasons))
            self._prev_solution = torch.as_tensor(
                self.joint_map.sdk_to_active(q), dtype=torch.float32,
                device=self.model.device_cfg.device).view(1, -1).clone()
            self._continuation_rest = self.joint_map.sdk_to_active(q).copy()
            self._prev_velocity = None
            self._local_failures = 0

    def forward_upper_body(self, q_sdk: RobotConfiguration | Sequence[float]) -> UpperBodyTargets:
        with self._lock:
            poses = self.model.forward_full(_configuration(q_sdk).q_sdk)
        return UpperBodyTargets(
            left=Pose(*poses[self.TOOL_FRAMES[0]]),
            right=Pose(*poses[self.TOOL_FRAMES[1]]),
            head=Pose(*poses["head"]),
            torso=Pose(*poses["torso"]),
        )

    def _ensure_lock(self, q_sdk: np.ndarray) -> None:
        """Bake the seed's non-active joints into cuRobo when they have moved.

        Locked values live in ``fixed_transforms``, so a seed with a different waist or elbow
        would otherwise be solved against the *old* body. Relocking invalidates the warm start
        (the previous solution belongs to a different kinematic chain), hence the reset.
        """
        wanted = np.asarray(q_sdk)[self._locked_sdk]
        current = np.asarray([self.model.locked_joint_values[name] for name in self._locked_names])
        if float(np.max(np.abs(wanted - current))) <= self.config.lock_tolerance_rad:
            return
        self.model.relock(dict(zip(self._locked_names, wanted.tolist(), strict=True)),
                          solvers=(self._global, self._local))
        self.reset()

    def _pin_rest(self, solver, rest: np.ndarray) -> None:
        """Aim one solver's rest-posture cost at ``rest`` and remember where and what."""
        _set_rest_target(solver, rest)
        self._applied_rest[id(solver)] = np.array(rest, dtype=np.float64)
        self._rest_pointers[id(solver)] = _rest_target_pointers(solver)

    def _goal(self, left: Pose, right: Pose):
        import torch
        from curobo.types import GoalToolPose, Pose as CuPose

        device = self.model.device_cfg.device

        def cu(pose: Pose) -> CuPose:
            return CuPose(
                position=torch.tensor(pose.position, dtype=torch.float32, device=device).view(1, 3),
                quaternion=torch.tensor(pose.wxyz, dtype=torch.float32, device=device).view(1, 4),
            )

        return GoalToolPose.from_poses(
            {
                self.TOOL_FRAMES[0]: cu(left),
                self.TOOL_FRAMES[1]: cu(right),
                "torso": cu(_ZERO_POSE),   # weighted by zero
                "head": cu(_ZERO_POSE),    # weighted by zero
            },
            ordered_tool_frames=self._tool_order,
        )

    def _solve_active(
        self,
        q_sdk: RobotConfiguration,
        left: Pose,
        right: Pose,
        *,
        rest_active: np.ndarray | None = None,
        rest_dof_weights: Sequence[float] | None = None,
    ) -> tuple[np.ndarray, bool, bool]:
        """One cuRobo solve: ``(clipped active joints, collision_free, used_global)``.

        ``rest_active``/``rest_dof_weights`` let a subclass bias one solve toward another rest
        posture. Leaving them out restores the package default pose and the cspace null-space
        weights, so a biased solve never leaks into the next plain one.
        """
        import torch
        from curobo.types import JointState

        # Always on the seed actually being solved: a subclass calling this hook directly with a
        # fresh measured state would otherwise be solved against the previously baked locks.
        self._ensure_lock(_configuration(q_sdk).q_sdk)
        goal = self._goal(left, right)
        default_rest = self._rest_target if self._continuation_rest is None else self._continuation_rest
        rest = default_rest if rest_active is None else np.asarray(rest_active, dtype=np.float64)
        weights = self._rest_dof_weights if rest_dof_weights is None else list(rest_dof_weights)
        use_global = self._prev_solution is None or (
            self.config.recovery_after_frames > 0
            and self._local_failures >= self.config.recovery_after_frames
        )
        solver = self._global if use_global else self._local
        key = id(solver)

        # Every write here is a host-to-device copy per rollout (~1 ms all told), so the
        # buffers are only rewritten when the value actually changes. They hold whatever was
        # written last; the pointer check below catches cuRobo reallocating them underneath.
        if not np.array_equal(self._applied_weights.get(key), weights):
            for cost in _cspace_costs(solver):
                buffer = cost.config.cspace_target_dof_weight
                buffer.copy_(torch.as_tensor(weights, dtype=buffer.dtype, device=buffer.device))
            self._applied_weights[key] = np.asarray(weights, dtype=np.float64)
        if solver not in self._rest_pending and not np.array_equal(self._applied_rest.get(key), rest):
            self._pin_rest(solver, rest)   # the target buffer exists: aim it before the solve

        if use_global:
            result = solver.solve_pose(goal_tool_poses=goal, return_seeds=1)
        else:
            seed = self._prev_solution.view(1, 1, -1)
            current = JointState.from_position(self._prev_solution.clone(), joint_names=self._joint_names)
            if self._prev_velocity is not None:
                current.velocity = self._prev_velocity.clone()
            result = solver.solve_pose(
                goal_tool_poses=goal, seed_config=seed, current_state=current, return_seeds=1
            )

        if solver in self._rest_pending:
            self._pin_rest(solver, rest)   # the buffer only exists after a solve
            self._rest_pending.remove(solver)
        elif _rest_target_pointers(solver) != self._rest_pointers[key]:
            self._pin_rest(solver, rest)   # cuRobo reallocated the buffer

        # js_solution spans all 31 URDF joints (locked ones included); keep the active ones.
        dof = len(self._joint_names)
        active_solution = solver.get_active_js(result.js_solution)
        solution = active_solution.position.view(1, dof)
        self._prev_solution = solution.clone()
        velocity = active_solution.velocity
        self._prev_velocity = velocity.view(1, dof).clone() if velocity is not None else None

        lower, upper = self.model.joint_limits()
        q_active = np.clip(solution[0].detach().cpu().numpy().astype(np.float64), lower, upper)
        return q_active, bool(result.success.view(-1)[0].item()), use_global

    def solve(
        self, q_sdk: RobotConfiguration | Sequence[float], left: Pose, right: Pose
    ) -> SolveResult:
        with self._lock:
            if not isinstance(left, Pose) or not isinstance(right, Pose):
                raise ValueError("left and right targets must be Pose values")
            started = time.perf_counter()
            configuration = _configuration(q_sdk)
            q_active, collision_free, used_global = self._solve_active(configuration, left, right)
            q_out = self.joint_map.active_to_sdk(q_active, configuration.q_sdk)

            poses = self.model.forward_full(q_out)
            left_p = float(np.linalg.norm(poses[self.TOOL_FRAMES[0]][0] - left.position))
            right_p = float(np.linalg.norm(poses[self.TOOL_FRAMES[1]][0] - right.position))
            left_o = _orientation_error(poses[self.TOOL_FRAMES[0]][1], left.wxyz)
            right_o = _orientation_error(poses[self.TOOL_FRAMES[1]][1], right.wxyz)

            reasons: list[str] = []
            if self._check_position and max(left_p, right_p) > self.config.max_position_error_m:
                reasons.append("position_residual")
            if (
                self._check_orientation
                and max(left_o, right_o) > self.config.max_orientation_error_rad
            ):
                reasons.append("orientation_residual")
            if not collision_free:
                reasons.append("self_collision")
            self._local_failures = 0 if not reasons or used_global else self._local_failures + 1

            diagnostics = HandIKDiagnostics(
                solve_time_s=time.perf_counter() - started,
                left_position_error_m=left_p, right_position_error_m=right_p,
                left_orientation_error_rad=left_o, right_orientation_error_rad=right_o,
                used_global=used_global,
            )
            return SolveResult(
                configuration=RobotConfiguration.from_sdk(q_out), success=not reasons,
                collision_free=collision_free, reasons=tuple(reasons), diagnostics=diagnostics,
            )

    def solve_delta(
        self,
        q_sdk: RobotConfiguration | Sequence[float],
        left_delta: PoseDelta,
        right_delta: PoseDelta,
        *,
        reference: Literal["current", "default"],
    ) -> SolveResult:
        if not isinstance(left_delta, PoseDelta) or not isinstance(right_delta, PoseDelta):
            raise ValueError("left_delta and right_delta must be PoseDelta values")
        with self._lock:
            configuration = _configuration(q_sdk)
            if reference == "current":
                base = self.forward(configuration)
            elif reference == "default":
                base = self.forward(self.default_configuration())
            else:
                raise ValueError("reference must be 'current' or 'default'")
            return self.solve(configuration, left_delta.apply(base.left), right_delta.apply(base.right))


class BimanualIK(HandIK):
    """The 14 arm joints against two hand-root poses."""


# The cuRobo local solver already bounds its own latency (one L-BFGS stage, a fixed iteration
# count and a CUDA graph), so the PyRoki split into a separate bounded realtime class is moot.
RealtimeBimanualIK = BimanualIK


WRIST_CONFIG = HandIKConfig(joint_set="wrists", position_axes_weight=(0.0, 0.0, 0.0))
WRIST_AXIS_CONFIG = replace(WRIST_CONFIG, rotation_axes_weight=(1.0, 1.0, 0.0))


class WristOrientationIK(HandIK):
    """Hand-root orientation from the six wrist joints; position is not a goal."""

    def __init__(self, config: HandIKConfig = WRIST_CONFIG) -> None:
        super().__init__(config)


def _axis_error(actual_wxyz: np.ndarray, target_wxyz: np.ndarray) -> float:
    """Angle between the hand-root +Y axes of two orientations."""
    actual_y = rotate_vector(actual_wxyz, [0.0, 1.0, 0.0])
    target_y = rotate_vector(target_wxyz, [0.0, 1.0, 0.0])
    return math.acos(float(np.clip(actual_y @ target_y, -1.0, 1.0)))


class WristAxisAlignmentIK(WristOrientationIK):
    """Align hand-root +Y only, leaving rotation about it free.

    ``rotation_axes_weight=(1, 1, 0)`` frees rotation about *base* +Z, which is the same
    freedom as long as the target +Y points along base +Z (the ground-normal targets this
    serves). The residual reported below is the true hand-root +Y angle either way.
    """

    def __init__(self, config: HandIKConfig = WRIST_AXIS_CONFIG) -> None:
        super().__init__(config)

    def solve(
        self, q_sdk: RobotConfiguration | Sequence[float], left: Pose, right: Pose
    ) -> SolveResult:
        with self._lock:
            result = super().solve(q_sdk, left, right)
            actual = self.forward(result.configuration)
            errors = (
                _axis_error(actual.left.wxyz, left.wxyz),
                _axis_error(actual.right.wxyz, right.wxyz),
            )
            reasons = [reason for reason in result.reasons if reason != "orientation_residual"]
            if max(errors) > self.config.max_orientation_error_rad:
                reasons.append("axis_residual")
            # HandIK.solve already counted its own orientation verdict toward the local-failure
            # streak that triggers a global recovery; the axis verdict only differs while the
            # free axis carries most of the residual, which is exactly a frame worth recovering.
            diagnostics = replace(
                result.diagnostics,
                left_orientation_error_rad=errors[0],
                right_orientation_error_rad=errors[1],
            )
            return SolveResult(
                configuration=result.configuration, success=not reasons,
                collision_free=result.collision_free, reasons=tuple(reasons),
                diagnostics=diagnostics,
            )
