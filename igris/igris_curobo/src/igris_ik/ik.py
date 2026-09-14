"""cuRobo-backed upper-body IK for IGRIS-C: hands (6D) + head orientation, waist + arms + neck."""
from __future__ import annotations

import math
from pathlib import Path
import threading
import time
from typing import Sequence

import numpy as np
import yaml

from igris_ik.assets import HAND_TOOL_FRAMES, WRIST_FRAMES, load_default_pose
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


def _yaw_error(actual: np.ndarray, target: np.ndarray) -> float:
    """Heading error in the pelvis frame, independent of torso lean."""
    def yaw(q):
        w, x, y, z = q
        return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return abs((yaw(actual) - yaw(target) + math.pi) % (2 * math.pi) - math.pi)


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


def _set_collision_cost_margin(solver, margin: float) -> None:
    """Steer away before the hard self-collision boundary; never inflate metrics geometry."""
    from copy import copy
    from dataclasses import replace

    for rollout in solver.core.optimizer_rollouts:
        for cost in rollout.get_cost_component_by_name("self_collision"):
            # Rollouts share kinematics/padding. Detach both config and tensor so the
            # metrics gate retains the physical buffer, including after a balance relock.
            cost.config = copy(cost.config)
            kinematics = cost.config.self_collision_kin_config
            cost.config.self_collision_kin_config = replace(
                kinematics, sphere_padding=kinematics.sphere_padding + margin / 2.)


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


def _static_constraint_reasons(model, joint_map, solver, joint_names, q_sdk):
    """Evaluate joint/collision constraints on the actual candidate configuration."""
    import torch
    from curobo.types import JointState
    from curobo._src.state.state_robot import RobotState

    active = torch.as_tensor(joint_map.sdk_to_active(q_sdk), dtype=torch.float32,
                             device=model.device_cfg.device).view(1, 1, -1)
    state = JointState.from_position(active, joint_names=joint_names)
    robot = RobotState(joint_state=state, cuda_robot_model_state=solver.compute_kinematics(state))
    costs = solver.metrics_rollout.metrics_constraint_manager.compute_costs(robot, goal=None)
    return tuple("joint_limits" if name == "cspace" else name
                 for name, value in zip(costs.names, costs.values)
                 if not bool((torch.isfinite(value) & (value <= 0)).all().item()))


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

    def __init__(self, config: IKConfig = IKConfig(), *, tool_frames=None) -> None:
        from curobo.types import ToolPoseCriteria

        iters = config.local_num_iters
        if iters is not None and (iters <= 0 or iters % 20 != 0):
            raise ValueError("local_num_iters must be a positive multiple of 20")
        self.config = config
        self.hand_tool_frames = HAND_TOOL_FRAMES if tool_frames is None else tuple(tool_frames)
        if (len(self.hand_tool_frames) != 2
                or any(not isinstance(n, str) or not n or n in ("head", "torso")
                       for n in self.hand_tool_frames)
                or len(set(self.hand_tool_frames)) != 2):
            raise ValueError("tool_frames must name two distinct hand TCP links")
        extra_frames = ["l_upper_arm", "l_elbow_bracket", "r_upper_arm", "r_elbow_bracket", *WRIST_FRAMES]
        frames = [*self.hand_tool_frames, "head", "torso"]
        self._elbow_frames = bool(config.elbow_position_weight or config.elbow_out_weight)
        self.model = RobotModel(config, tool_frames=frames + extra_frames if self._elbow_frames else frames)
        self._elbow_active = 0.
        self.joint_map = ActiveJointMap.from_names(self.model.active_joint_names)
        criteria = {
            self.hand_tool_frames[0]: ToolPoseCriteria(terminal_pose_axes_weight_factor=list(config.hand_axes_weight)),
            self.hand_tool_frames[1]: ToolPoseCriteria(terminal_pose_axes_weight_factor=list(config.hand_axes_weight)),
            "head": ToolPoseCriteria(terminal_pose_axes_weight_factor=list(config.head_axes_weight)),
            "torso": ToolPoseCriteria(terminal_pose_axes_weight_factor=list(config.torso_axes_weight)),
        }
        if self._elbow_frames:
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
        local_optimizer = _optimizer_config("lbfgs_retarget_ik.yml", config.rest_weight)
        local_cspace = local_optimizer["rollout"]["cost_cfg"]["cspace_cfg"]
        local_cspace["squared_l2_regularization_weight"][1] = config.local_acceleration_weight
        local_cspace["weight"][0] = config.local_joint_limit_weight
        self._local = self.model.make_ik_solver(
            num_seeds=1,
            optimizer_configs=[local_optimizer],
            optimization_dt=config.control_dt_s,
            override_optimizer_num_iters={"lbfgs": config.local_num_iters},
            velocity_regularization_weight=None,
            use_lm_seed=False,
            exit_early=False,
        )
        if config.self_collision_check and config.self_collision_cost_margin_m:
            _set_collision_cost_margin(self._local, config.self_collision_cost_margin_m)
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
        # Score only the requested torso task. A yaw-only HMD must not reject the
        # pitch/roll that the redundant waist uses to reach a hand target.
        self._head_error = _orientation_error if config.neck_mode == "fixed" else _yaw_pitch_error
        if config.torso_yaw_only:
            self._head_error = _yaw_error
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

    def lock_to(self, q_sdk: RobotConfiguration | Sequence[float], *, preserve_warm_start: bool = False, joint_offsets=None) -> None:
        """Bake the actual non-commanded posture into FK and both IK solvers at arming.

        WALK_LOW's waist/legs need not equal the packaged neutral. Merely passing their
        values through the returned q does not move cuRobo's locked transforms.
        Balance updates preserve the active-joint seed; explicit arming still resets it.
        Optional output-angle offsets affect FK, not motor-space variables or limits.
        """
        with self._lock:
            configuration = _configuration(q_sdk)
            named = configuration.to_dict()
            self.model.relock({name: named[name] for name in self.model.locked_joint_values},
                              solvers=(self._global, self._local), joint_offsets=joint_offsets)
            if self.config.third_keypoint == "torso":
                poses = self.model.forward(self.joint_map.sdk_to_active(configuration.q_sdk))
                self._neck_lock_inverse = multiply_wxyz(conjugate_wxyz(poses["head"][1]), poses["torso"][1])
            if not preserve_warm_start:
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
            left=Pose(*poses[self.hand_tool_frames[0]]),
            right=Pose(*poses[self.hand_tool_frames[1]]),
            head=Pose(*poses["head"]),
            torso=Pose(*poses["torso"]),
        )

    def warmup(self, q_sdk: RobotConfiguration | Sequence[float]) -> None:
        """Compile both solvers' CUDA graphs and pin their rest-posture target."""
        import torch

        with self._lock:
            configuration = _configuration(q_sdk)
            targets = self.forward(configuration)
            self.reset()
            self.solve(configuration, targets)   # global
            # Global feasibility is not guaranteed. Always compile local IK from
            # the supplied pose, rather than accidentally running global twice.
            self._prev_solution = torch.tensor(self.joint_map.sdk_to_active(configuration.q_sdk),
                                                  dtype=torch.float32, device=self.model.device_cfg.device).view(1, -1)
            self._prev_velocity = None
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
        if self.config.base_link == "torso":
            return "torso", _ZERO_POSE  # fixed root, no HMD/waist optimization task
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
        poses = {self.hand_tool_frames[0]: cu(targets.left), self.hand_tool_frames[1]: cu(targets.right),
                 "head": cu(head_pose), "torso": cu(torso_pose)}
        if self._elbow_frames:
            for name in ("l_upper_arm", "r_upper_arm", *WRIST_FRAMES):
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

    def _outward_elbows(self, q_active):
        """Soft, independent elbow hints in the measured torso frame; wrist goals stay exact.

        Only the missing lateral clearance is requested. An already open elbow keeps its
        current position, so this does not prescribe a human arm pose or a hand separation.
        """
        from scipy.spatial.transform import Rotation

        poses = self.model.forward(q_active)
        lateral = Rotation.from_quat(np.asarray(poses["torso"][1])[[1, 2, 3, 0]]).as_matrix()[:, 1]
        goals = []
        for side, sign in (("l", 1.), ("r", -1.)):
            shoulder = poses[f"{side}_upper_arm"][0]
            elbow = poses[f"{side}_elbow_bracket"][0]
            outward = sign * lateral
            missing = max(0., self.config.elbow_out_offset_m - float((elbow - shoulder) @ outward))
            goals.append(elbow + missing * outward)
        return np.asarray(goals)

    def solve(self, q_sdk: RobotConfiguration | Sequence[float], targets: UpperBodyTargets, *, elbow_targets=None) -> SolveResult:
        with self._lock:
            from curobo.types import JointState

            if not isinstance(targets, UpperBodyTargets):
                raise ValueError("targets must be an UpperBodyTargets value")
            started = time.perf_counter()
            configuration = _configuration(q_sdk)
            q_seed_active = self.joint_map.sdk_to_active(configuration.q_sdk)
            weight = 0.
            if elbow_targets is not None:
                elbow_targets = np.asarray(elbow_targets, dtype=float)
                if not self.config.elbow_position_weight or elbow_targets.shape != (2, 3) or not np.isfinite(elbow_targets).all():
                    raise ValueError("elbow targets require enabled cost and two finite xyz positions")
                weight = self.config.elbow_position_weight
            elif self.config.elbow_out_weight:
                elbow_targets = self._outward_elbows(q_seed_active)
                weight = self.config.elbow_out_weight
            if weight != self._elbow_active:
                from curobo.types import ToolPoseCriteria
                criteria = {name: ToolPoseCriteria(terminal_pose_axes_weight_factor=[weight] * 3 + [0.] * 3)
                            for name in ("l_elbow_bracket", "r_elbow_bracket")}
                for solver in (self._global, self._local):
                    solver.update_tool_pose_criteria(criteria)
                self._elbow_active = weight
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
            q_active = solution[0].detach().cpu().numpy().astype(np.float64)
            projected = False
            if not use_global:
                previous = self._prev_solution[0].detach().cpu().numpy().astype(np.float64)
                delta = q_active - previous
                fraction = min(1., float(np.min(self._step_bounds() / np.maximum(np.abs(delta), 1e-12))))
                if fraction < 1.:
                    # The optimizer's soft step penalty can overshoot. Shorten along
                    # the same joint segment, then recheck collision and original FK gates.
                    q_active = previous + delta * fraction * (1. - 1e-4)
                    solution = solution.new_tensor(q_active).view(1, dof)
                    q_active = solution[0].detach().cpu().numpy().astype(np.float64)
                    projected = True
            q_out = self.joint_map.active_to_sdk(q_active, configuration.q_sdk)
            # cuRobo success/feasible includes cspace's current-state step bounds.
            # Recheck static constraints only on failure to identify the actual cause.
            constraints = ()
            if projected or not bool(result.feasible.view(-1)[0].item()):
                constraints = self._static_constraints(q_out)
                if not constraints and not projected:
                    step_exceeded = (not use_global and np.any(np.abs(q_active -
                        self._prev_solution[0].detach().cpu().numpy()) > self._step_bounds()))
                    constraints = ("joint_step_limit" if step_exceeded else "solver_constraint",)
            checked = self._configuration_result(q_out, targets, constraints, started, use_global)
            # An invalid optimizer output must never become the next current_state.
            if checked.feasible:
                velocity = (solution - self._prev_solution) / self.config.control_dt_s if projected else active_solution.velocity
                self._prev_solution = solution.clone()
                self._prev_velocity = velocity.view(1, dof).clone() if velocity is not None else None
            self._local_failures = 0 if checked.success or use_global else self._local_failures + 1
            return checked

    def _static_constraints(self, q_sdk) -> tuple[str, ...]:
        return _static_constraint_reasons(
            self.model, self.joint_map, self._local, self._joint_names, q_sdk)

    def check_configuration(self, q_sdk, targets: UpperBodyTargets, *, update_warm_start=False) -> SolveResult:
        """Static joint/collision and original pose gates for a recovery waypoint."""
        import torch

        with self._lock:
            started = time.perf_counter()
            q = _configuration(q_sdk).q_sdk
            checked = self._configuration_result(q, targets, self._static_constraints(q), started, True)
            if update_warm_start and checked.success:
                self._prev_solution = torch.as_tensor(self.joint_map.sdk_to_active(q), dtype=torch.float32,
                                                       device=self.model.device_cfg.device).view(1, -1).clone()
                self._prev_velocity = None
                self._local_failures = 0
            return checked

    def _step_bounds(self) -> np.ndarray:
        return np.array([self.config.velocity_limit_rad_s[
            "waist" if n.startswith("waist") else "neck" if n.startswith("neck") else "arm"]
            for n in self._joint_names]) * self.config.control_dt_s

    def check_motion(self, previous, candidate, targets) -> SolveResult:
        """Check one IK timestep plus sampled static clearance; no goal residual relaxation."""
        from dataclasses import replace

        with self._lock:
            q = _configuration(candidate).q_sdk
            start = _configuration(previous).q_sdk
            active = self.joint_map.sdk_to_active(q)
            old = self.joint_map.sdk_to_active(start)
            bounds = self._step_bounds()
            result = self.check_configuration(q, targets)
            if np.any(np.abs(active - old) > bounds):
                return replace(result, success=False, constraints_satisfied=False,
                               reasons=(*result.reasons, "joint_step_limit"))
            # ponytail: sampled joint corridor, not continuous swept collision certification.
            samples = max(1, int(np.ceil(np.max(np.abs(active - old)) / .01)))
            for alpha in np.linspace(0., 1., samples + 1):
                point = self.joint_map.active_to_sdk(old + alpha * (active - old), q)
                constraints = self._static_constraints(point)
                if constraints:
                    return replace(result, success=False, constraints_satisfied=False,
                                   collision_free=not any("collision" in n for n in constraints),
                                   reasons=(*result.reasons, *constraints, "motion_path"))
            return result

    def _configuration_result(self, q_out, targets, constraints, started, use_global):
        q_active = self.joint_map.sdk_to_active(q_out)
        poses = self.model.forward(q_active)
        left_p = float(np.linalg.norm(poses[self.hand_tool_frames[0]][0] - targets.left.position))
        right_p = float(np.linalg.norm(poses[self.hand_tool_frames[1]][0] - targets.right.position))
        left_o = _orientation_error(poses[self.hand_tool_frames[0]][1], targets.left.wxyz)
        right_o = _orientation_error(poses[self.hand_tool_frames[1]][1], targets.right.wxyz)
        frame, third = self._third_goal(targets)
        head_o = self._head_error(poses[frame][1], third.wxyz)

        reasons: list[str] = []
        if max(left_p, right_p) > self.config.max_hand_position_error_m:
            reasons.append("hand_position_residual")
        if max(left_o, right_o) > self.config.max_hand_orientation_error_rad:
            reasons.append("hand_orientation_residual")
        if head_o > self.config.max_head_orientation_error_rad:
            reasons.append("head_orientation_residual")
        reasons.extend(constraints)
        collision_free = not any("collision" in name for name in constraints)

        diagnostics = IKDiagnostics(
            solve_time_s=time.perf_counter() - started,
            left_position_error_m=left_p, right_position_error_m=right_p,
            left_orientation_error_rad=left_o, right_orientation_error_rad=right_o,
            head_orientation_error_rad=head_o, used_global=use_global,
        )
        return SolveResult(
            configuration=RobotConfiguration.from_sdk(q_out), success=not reasons,
            collision_free=collision_free, reasons=tuple(reasons), diagnostics=diagnostics,
            constraints_satisfied=not constraints,
        )
