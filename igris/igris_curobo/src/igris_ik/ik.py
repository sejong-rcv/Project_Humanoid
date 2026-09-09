"""cuRobo-backed upper-body IK for IGRIS-C: hands (6D) + head orientation, waist + arms + neck."""
from __future__ import annotations

import math
from pathlib import Path
import threading
import time
from typing import Sequence

import numpy as np
import yaml

from igris_ik.assets import load_default_pose
from igris_ik.configuration import RobotConfiguration
from igris_ik.geometry import Pose, UpperBodyTargets, conjugate_wxyz, multiply_wxyz
from igris_ik.ik_config import IKConfig
from igris_ik.joint_map import ActiveJointMap
from igris_ik.model import RobotModel
from igris_ik.result import IKDiagnostics, SolveResult


# The torso goal only exists so the tool-pose buffer keeps its shape; with a zero cost
# weight and no yaw hint its value is irrelevant (see UpperBodyIK._goal).
_ZERO_POSE = Pose([0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0])


def _configuration(value: RobotConfiguration | Sequence[float]) -> RobotConfiguration:
    return value if isinstance(value, RobotConfiguration) else RobotConfiguration.from_sdk(value)


def _orientation_error(actual: np.ndarray, target: np.ndarray) -> float:
    dot = float(np.clip(abs(np.dot(actual, target)), -1.0, 1.0))
    return 2.0 * math.acos(dot)


def _yaw_pitch_error(actual_wxyz: np.ndarray, target_wxyz: np.ndarray) -> float:
    """Angle between the forward (+x) axes of the two head frames: ignores roll about x."""
    def forward(q):
        w, x, y, z = q
        return np.array([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)])
    a, b = forward(actual_wxyz), forward(target_wxyz)
    return float(math.acos(float(np.clip(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)), -1.0, 1.0))))


def _optimizer_config(file_name: str, rest_weight: float) -> dict:
    """Packaged cuRobo IK optimizer config with the rest (retract) cost enabled.

    Both ``lbfgs_ik.yml`` and ``lbfgs_retarget_ik.yml`` ship ``cspace_target_weight: 0.0``,
    which switches the null-space term off entirely and leaves the redundant upper body
    free to pick an arbitrary waist/neck split. ``rest_weight`` turns it back on; the
    per-joint factors come from the robot dict cspace written by :class:`RobotModel`.
    """
    import curobo

    path = Path(curobo.__file__).resolve().parent / "content" / "configs" / "task" / "ik" / file_name
    with path.open("r", encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    cfg["rollout"]["cost_cfg"]["cspace_cfg"]["cspace_target_weight"] = float(rest_weight)
    return cfg


def _cspace_costs(solver) -> list:
    """Every rollout's cspace cost object, or a loud failure.

    cuRobo exposes no public API for the rest-posture target or for per-joint rest weights on
    an IK solver, so the two helpers below reach into these cost objects. A silent no-op here
    would leave the redundant upper body unconstrained without any visible symptom.
    """
    costs = [
        cost
        for rollout in solver.get_all_rollout_instances(include_optimizer_rollouts=True)
        for cost in rollout.get_cost_component_by_name("cspace")
    ]
    if not costs:
        raise RuntimeError(
            "cuRobo rollouts expose no 'cspace' cost component "
            "(RolloutRobot.get_cost_component_by_name): cannot apply the rest posture"
        )
    return costs


def _enable_rest_cost(solver, dof_weights: Sequence[float]) -> None:
    """Switch the rest-posture cost on with the per-joint null-space weights.

    cuRobo builds every cspace cost with the target term zeroed
    (``CSpaceCostBase._init_post_config``) and rewrites ``cspace_target_dof_weight`` to ones
    (``CSpaceCostCfg.update_dof``), so neither ``cspace_target_weight`` from the optimizer
    YAML nor ``cspace.null_space_weight`` from the robot dict reaches the optimizer on its
    own. Without this the upper body is redundant and unconstrained: the waist/neck split of
    a head turn comes out arbitrary and differs from solve to solve.
    """
    import torch

    solver.enable_joint_position_tracking()
    for cost in _cspace_costs(solver):
        weights = cost.config.cspace_target_dof_weight
        weights.copy_(torch.as_tensor(dof_weights, dtype=weights.dtype, device=weights.device))


def _set_rest_target(solver, q_rest: np.ndarray) -> None:
    """Aim the rest-posture cost at ``q_rest`` instead of cuRobo's all-zeros placeholder.

    ``solve_pose`` never fills ``goal_js`` (it does not forward ``goal_state`` to
    ``_prepare_goal_buffer``), so the cspace cost falls back to
    ``PositionCSpaceCost._target_joint_state`` -- which ``setup_batch_tensors`` allocates as
    ``torch.zeros(dof)`` on the first solve. Left alone the cost pulls the upper body toward
    all-zero joint angles rather than toward a rest posture. Because that buffer only exists
    once a solve has run, call this right after the first ``solve_pose`` of each solver, and
    write in place so the CUDA graphs stay valid.

    Only the optimizer rollouts carry a non-zero rest weight; the particle stage and the
    metrics rollouts leave it at zero, and some of those are never evaluated at all (their
    ``setup_batch_tensors`` never runs, so they have no target buffer). Their target is
    multiplied by zero either way, so they are skipped -- but a rollout that does carry the
    weight and has no buffer is a real failure, as is finding no weighted rollout at all.
    """
    import torch

    pinned = 0
    for cost in _cspace_costs(solver):
        if float(cost._cspace_target_weight) == 0.0:
            continue
        target = getattr(cost, "_target_joint_state", None)
        if target is None:
            raise RuntimeError(
                "cuRobo PositionCSpaceCost._target_joint_state is missing on a rollout that "
                "applies the rest cost: cannot pin the rest posture"
            )
        position = target.position
        position.copy_(torch.as_tensor(q_rest, dtype=position.dtype, device=position.device))
        pinned += 1
    if not pinned:
        raise RuntimeError(
            "no cuRobo cspace cost carries a non-zero _cspace_target_weight after "
            "enable_joint_position_tracking(): the rest posture would be ignored"
        )


def _rest_target_pointers(solver) -> tuple:
    """Storage pointers of the rest-target buffers pinned by :func:`_set_rest_target`.

    cuRobo allocates ``_target_joint_state`` lazily in ``setup_batch_tensors`` and reallocates
    it whenever the batch shape changes, which would silently drop the pin written in place.
    Comparing the pointers after every solve turns that into a re-pin instead of a rest cost
    that quietly aims at all-zero joint angles again.
    """
    pointers = []
    for cost in _cspace_costs(solver):
        if float(cost._cspace_target_weight) == 0.0:
            continue
        target = getattr(cost, "_target_joint_state", None)
        pointers.append(None if target is None else target.position.data_ptr())
    return tuple(pointers)


class UpperBodyIK:
    """Solve waist (3), arms (14) and, with ``neck_mode="ik"``, neck (2) from two hand poses
    and a third keypoint orientation.

    With the defaults (``neck_mode="fixed"``, ``third_keypoint="torso"``) the two neck joints
    are locked at the package default pose and pass the input value through, and the third
    keypoint is the **torso** link: only its orientation is a goal -- roll included -- and it
    is served by the three waist axes alone. ``third_keypoint="head"`` aims the same goal at
    the head link instead, which is what a solved neck (``neck_mode="ik"``) needs.

    Always returns the best joint configuration found; ``success`` only reports whether
    residual thresholds and self-collision constraints were met.

    Thread-safe by serialisation, not by concurrency: ``solve``/``forward``/``warmup``/``reset``
    all take one re-entrant lock, so a call from a second thread waits for the first to finish.
    cuRobo preallocates its FK and optimizer buffers per solver instance, so overlapping calls
    would read each other's link poses. Sharing one instance between a tracker thread (FK) and
    an IK worker is therefore correct but not parallel; give each thread its own instance if
    the ~9 ms solve must not block the FK.
    """

    def __init__(self, config: IKConfig = IKConfig()) -> None:
        from curobo.types import ToolPoseCriteria

        iters = config.local_num_iters
        if iters is not None and (iters <= 0 or iters % 20 != 0):
            raise ValueError("local_num_iters must be a positive multiple of 20")
        self.config = config
        extra_frames = ["l_upper_arm", "l_elbow_bracket", "r_upper_arm", "r_elbow_bracket"]
        frames = ["l_wrist_connector", "r_wrist_connector", "head", "torso"]
        self.model = RobotModel(config, tool_frames=frames + extra_frames if config.elbow_position_weight else None)
        self._elbow_active = False
        self.joint_map = ActiveJointMap.from_names(self.model.active_joint_names)
        criteria = {
            "l_wrist_connector": ToolPoseCriteria(terminal_pose_axes_weight_factor=list(config.hand_axes_weight)),
            "r_wrist_connector": ToolPoseCriteria(terminal_pose_axes_weight_factor=list(config.hand_axes_weight)),
            "head": ToolPoseCriteria(terminal_pose_axes_weight_factor=list(config.head_axes_weight)),
            "torso": ToolPoseCriteria(terminal_pose_axes_weight_factor=list(config.torso_axes_weight)),
        }
        if config.elbow_position_weight:
            criteria.update({name: ToolPoseCriteria(terminal_pose_axes_weight_factor=[0.] * 6)
                             for name in extra_frames})
        self._global = self.model.make_ik_solver(
            num_seeds=config.global_num_seeds,
            optimizer_configs=["ik/particle_ik.yml", _optimizer_config("lbfgs_ik.yml", config.rest_weight)],
            optimization_dt=None,
            override_optimizer_num_iters={"particle": None, "lbfgs": None},
            velocity_regularization_weight=None,
            use_lm_seed=True,
            # exit_early would return the raw LM seed unrefined: with
            # success_requires_convergence=False cuRobo's early-exit test only asks whether
            # the best seed is collision-free, which is true on essentially every frame.
            exit_early=False,
        )
        self._local = self.model.make_ik_solver(
            num_seeds=1,
            optimizer_configs=[_optimizer_config("lbfgs_retarget_ik.yml", config.rest_weight)],
            optimization_dt=config.control_dt_s,
            override_optimizer_num_iters={"lbfgs": config.local_num_iters},
            velocity_regularization_weight=None,
            use_lm_seed=False,
            exit_early=False,
        )
        cspace = self.model.robot_dict["kinematics"]["cspace"]
        null_space_weight = dict(zip(cspace["joint_names"], cspace["null_space_weight"], strict=True))
        rest_dof_weights = [null_space_weight[name] for name in self.model.active_joint_names]
        for solver in (self._global, self._local):
            solver.update_tool_pose_criteria(criteria)
            _enable_rest_cost(solver, rest_dof_weights)
        self._joint_names = list(self._global.joint_names)
        self._rest_target = self.joint_map.sdk_to_active(load_default_pose().q_sdk)
        # Turns a head orientation into the torso orientation that carries it. The neck is
        # locked (third_keypoint="torso" demands it) but not at zero -- it holds the package
        # default pose -- so head = torso * R_neck with R_neck read off the model here rather
        # than assumed to be identity. Constant for the life of the solver.
        self._neck_lock_inverse = None
        if config.third_keypoint == "torso":
            lock_poses = self.model.forward(self._rest_target)
            self._neck_lock_inverse = multiply_wxyz(
                conjugate_wxyz(lock_poses["head"][1]), lock_poses["torso"][1]
            )
        self._rest_target_pending = [self._global, self._local]
        self._prev_solution = None      # torch (1, dof)
        self._prev_velocity = None      # torch (1, dof) or None
        self._local_failures = 0
        self._tool_order = list(self.model.tool_frames)
        # A locked neck (every third_keypoint="torso" config included) asks for the whole
        # orientation, so the diagnostic has to score roll too; with the neck free only the
        # forward axis is a goal.
        self._head_error = _orientation_error if config.neck_mode == "fixed" else _yaw_pitch_error
        self._rest_pointers: dict[int, tuple] = {}
        self._rest_repins = 0
        self._lock = threading.RLock()   # re-entrant: warmup() calls forward()/solve()/reset()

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

    def warm_start(self):
        """Opaque snapshot of the warm start, so a caller can undo a :meth:`reset`."""
        with self._lock:
            return (self._prev_solution, self._prev_velocity, self._local_failures)

    def lock_to(self, q_sdk: RobotConfiguration | Sequence[float]) -> None:
        """Bake the actual non-commanded posture into FK and both IK solvers at arming.

        WALK_LOW's waist/legs need not equal the packaged neutral. Merely passing their
        values through the returned q does not move cuRobo's locked transforms.
        """
        with self._lock:
            configuration = _configuration(q_sdk)
            named = configuration.to_dict()
            self.model.relock({name: named[name] for name in self.model.locked_joint_values},
                              solvers=(self._global, self._local))
            if self.config.third_keypoint == "torso":
                poses = self.model.forward(self.joint_map.sdk_to_active(configuration.q_sdk))
                self._neck_lock_inverse = multiply_wxyz(conjugate_wxyz(poses["head"][1]), poses["torso"][1])
            self.reset()

    def restore_warm_start(self, snapshot) -> None:
        """Put back a :meth:`warm_start` snapshot; the next solve is local again."""
        with self._lock:
            self._prev_solution, self._prev_velocity, self._local_failures = snapshot

    def forward(self, q_sdk: RobotConfiguration | Sequence[float]) -> UpperBodyTargets:
        with self._lock:
            q_active = self.joint_map.sdk_to_active(_configuration(q_sdk).q_sdk)
            poses = self.model.forward(q_active)
        return UpperBodyTargets(
            left=Pose(*poses["l_wrist_connector"]),
            right=Pose(*poses["r_wrist_connector"]),
            head=Pose(*poses["head"]),
            torso=Pose(*poses["torso"]),
        )

    def warmup(self, q_sdk: RobotConfiguration | Sequence[float]) -> None:
        """Compile both solvers' CUDA graphs and pin their rest-posture target."""
        with self._lock:
            configuration = _configuration(q_sdk)
            targets = self.forward(configuration)
            self.reset()
            self.solve(configuration, targets)   # global
            self.solve(configuration, targets)   # local
            self.reset()

    def _third_goal(self, targets: UpperBodyTargets) -> tuple[str, Pose]:
        """The tool frame the third keypoint drives and the pose it aims at.

        In ``third_keypoint="torso"`` mode only the orientation is weighted, so a caller that
        only has a head pose (the older three-pose call, and the HMD stream) still works: the
        neck is locked there, so the head target is turned back by the fixed neck-lock
        rotation (1.42 deg at the package default pose) to give the torso goal that carries
        it. That makes a head target from :meth:`forward` round-trip exactly.
        """
        if self.config.third_keypoint == "head":
            if targets.head is None:
                raise ValueError("third_keypoint='head' needs targets.head")
            return "head", targets.head
        if targets.torso is not None:
            return "torso", targets.torso
        if targets.head is None:
            raise ValueError("third_keypoint='torso' needs targets.torso or targets.head")
        # position is weighted by zero; the orientation is head * R_neck^-1
        return "torso", Pose(
            _ZERO_POSE.position, multiply_wxyz(targets.head.wxyz, self._neck_lock_inverse)
        )

    def _goal(self, targets: UpperBodyTargets, q_seed_active: np.ndarray, elbow_targets=None):
        import torch
        from curobo.types import GoalToolPose, Pose as CuPose

        device = self.model.device_cfg.device
        def cu(pose: Pose) -> CuPose:
            return CuPose(
                position=torch.tensor(pose.position, dtype=torch.float32, device=device).view(1, 3),
                quaternion=torch.tensor(pose.wxyz, dtype=torch.float32, device=device).view(1, 4),
            )
        frame, third = self._third_goal(targets)
        if frame == "torso":
            head_pose, torso_pose = _ZERO_POSE, third   # the head goal is weighted by zero here
        elif targets.torso_yaw is None and self.config.torso_yaw_weight == 0.0:
            head_pose = third
            torso_pose = _ZERO_POSE   # weighted by zero: skip the per-frame GPU FK entirely
        else:
            head_pose = third
            torso_now = self.model.forward(q_seed_active)["torso"]
            if targets.torso_yaw is None:
                torso_pose = Pose(*torso_now)
            else:
                half = targets.torso_yaw / 2.0
                torso_pose = Pose(torso_now[0], [math.cos(half), 0.0, 0.0, math.sin(half)])
        poses = {"l_wrist_connector": cu(targets.left), "r_wrist_connector": cu(targets.right),
                 "head": cu(head_pose), "torso": cu(torso_pose)}
        if self.config.elbow_position_weight:
            for name in ("l_upper_arm", "r_upper_arm"):
                poses[name] = cu(_ZERO_POSE)
            for i, name in enumerate(("l_elbow_bracket", "r_elbow_bracket")):
                poses[name] = cu(_ZERO_POSE if elbow_targets is None else Pose(elbow_targets[i], [1, 0, 0, 0]))
        return GoalToolPose.from_poses(
            poses,
            ordered_tool_frames=self._tool_order,
        )

    def arm_landmarks(self, q_sdk) -> np.ndarray:
        """Measured shoulder/elbow/wrist link origins, shape (2, 3, 3)."""
        with self._lock:
            q = self.joint_map.sdk_to_active(_configuration(q_sdk).q_sdk)
            poses = self.model.forward(q)
            return np.asarray([[poses[f"{side}_{link}"][0] for link in
                               ("upper_arm", "elbow_bracket", "wrist_connector")] for side in ("l", "r")])

    def solve(self, q_sdk: RobotConfiguration | Sequence[float], targets: UpperBodyTargets, *, elbow_targets=None) -> SolveResult:
        with self._lock:
            from curobo.types import JointState

            if not isinstance(targets, UpperBodyTargets):
                raise ValueError("targets must be an UpperBodyTargets value")
            started = time.perf_counter()
            configuration = _configuration(q_sdk)
            q_seed_active = self.joint_map.sdk_to_active(configuration.q_sdk)
            active = elbow_targets is not None
            if active:
                elbow_targets = np.asarray(elbow_targets, dtype=float)
                if not self.config.elbow_position_weight or elbow_targets.shape != (2, 3) or not np.isfinite(elbow_targets).all():
                    raise ValueError("elbow targets require enabled cost and two finite xyz positions")
            if active != self._elbow_active:
                from curobo.types import ToolPoseCriteria
                weight = self.config.elbow_position_weight if active else 0.
                criteria = {name: ToolPoseCriteria(terminal_pose_axes_weight_factor=[weight] * 3 + [0.] * 3)
                            for name in ("l_elbow_bracket", "r_elbow_bracket")}
                for solver in (self._global, self._local):
                    solver.update_tool_pose_criteria(criteria)
                self._elbow_active = active
            goal = self._goal(targets, q_seed_active, elbow_targets)

            use_global = self._prev_solution is None or (
                self.config.recovery_after_frames > 0 and self._local_failures >= self.config.recovery_after_frames
            )
            solver = self._global if use_global else self._local
            if use_global:
                result = solver.solve_pose(goal_tool_poses=goal, return_seeds=1)
            else:
                seed = self._prev_solution.view(1, 1, -1)
                current = JointState.from_position(self._prev_solution.clone(), joint_names=self._joint_names)
                if self._prev_velocity is not None:
                    current.velocity = self._prev_velocity.clone()
                result = solver.solve_pose(goal_tool_poses=goal, seed_config=seed, current_state=current, return_seeds=1)
            if solver in self._rest_target_pending:
                _set_rest_target(solver, self._rest_target)   # the buffer only exists after a solve
                self._rest_target_pending.remove(solver)
                self._rest_pointers[id(solver)] = _rest_target_pointers(solver)
            elif _rest_target_pointers(solver) != self._rest_pointers[id(solver)]:
                _set_rest_target(solver, self._rest_target)   # cuRobo reallocated the buffer
                self._rest_pointers[id(solver)] = _rest_target_pointers(solver)
                self._rest_repins += 1

            # js_solution spans all 31 URDF joints (locked legs included); keep the active ones.
            dof = len(self._joint_names)
            active_solution = solver.get_active_js(result.js_solution)
            solution = active_solution.position.view(1, dof)
            self._prev_solution = solution.clone()
            velocity = active_solution.velocity
            self._prev_velocity = velocity.view(1, dof).clone() if velocity is not None else None
            collision_free = bool(result.success.view(-1)[0].item())

            lower, upper = self.model.joint_limits()
            q_active = np.clip(solution[0].detach().cpu().numpy().astype(np.float64), lower, upper)
            q_out = self.joint_map.active_to_sdk(q_active, configuration.q_sdk)

            poses = self.model.forward(q_active)
            left_p = float(np.linalg.norm(poses["l_wrist_connector"][0] - targets.left.position))
            right_p = float(np.linalg.norm(poses["r_wrist_connector"][0] - targets.right.position))
            left_o = _orientation_error(poses["l_wrist_connector"][1], targets.left.wxyz)
            right_o = _orientation_error(poses["r_wrist_connector"][1], targets.right.wxyz)
            frame, third = self._third_goal(targets)
            head_o = self._head_error(poses[frame][1], third.wxyz)

            reasons: list[str] = []
            if max(left_p, right_p) > self.config.max_hand_position_error_m:
                reasons.append("hand_position_residual")
            if max(left_o, right_o) > self.config.max_hand_orientation_error_rad:
                reasons.append("hand_orientation_residual")
            if head_o > self.config.max_head_orientation_error_rad:
                reasons.append("head_orientation_residual")
            if not collision_free:
                reasons.append("self_collision")
            self._local_failures = 0 if not reasons or use_global else self._local_failures + 1

            diagnostics = IKDiagnostics(
                solve_time_s=time.perf_counter() - started,
                left_position_error_m=left_p, right_position_error_m=right_p,
                left_orientation_error_rad=left_o, right_orientation_error_rad=right_o,
                head_orientation_error_rad=head_o, used_global=use_global,
            )
            return SolveResult(
                configuration=RobotConfiguration.from_sdk(q_out), success=not reasons,
                collision_free=collision_free, reasons=tuple(reasons), diagnostics=diagnostics,
            )
