"""Operator-invoked box skills. Plans are kinematic candidates, never commands.

All poses use the pelvis frame. Capture uses the measured hand-root FK and a
virtual frame at the two palm centers' midpoint; no camera pose is required.
Only the arm joints, plus explicitly requested waist yaw, may change.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Callable, Sequence
from uuid import uuid4

import numpy as np

from igris_pyroki._rigid import (
    compose_pose, inverse_pose, quaternion_angle, quaternion_multiply,
    relative_pose, rotate_vector, slerp_wxyz,
)
from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.constants import ARM_SDK_INDICES
from igris_pyroki.geometry import HandPoses, Pose


class BoxSkillPhase(str, Enum):
    HAND_CONTROL = "HAND_CONTROL"
    GRASP_LOCKED = "GRASP_LOCKED"
    RETRACTED = "RETRACTED"
    TURNED = "TURNED"
    PLACED = "PLACED"
    RELEASED = "RELEASED"
    RETURNED = "RETURNED"


def _number(value: float, label: str, *, minimum: float | None = None) -> float:
    result = float(value)
    if not math.isfinite(result) or (minimum is not None and result < minimum):
        raise ValueError(f"{label} must be finite and >= {minimum}")
    return result


def _interpolate(a: Pose, b: Pose, ratio: float) -> Pose:
    return Pose(a.position + ratio * (b.position - a.position),
                slerp_wxyz(a.wxyz, b.wxyz, ratio))


def _axis_rotation(axis: Sequence[float], angle: float) -> np.ndarray:
    vector = np.asarray(axis, dtype=float)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError("tilt_axis_object must be a finite 3-vector")
    norm = np.linalg.norm(vector)
    if norm < 1e-9:
        raise ValueError("tilt_axis_object must be nonzero")
    return np.array([math.cos(angle / 2), *(vector / norm * math.sin(angle / 2))])


def _centers(hands: HandPoses) -> HandPoses:
    # Keep this module dependency-light (no JAX, SDK or Viser on import).
    offset = Pose([0, 0, 0.125], [1, 0, 0, 0])
    return HandPoses(compose_pose(hands.left, offset), compose_pose(hands.right, offset))


@dataclass(frozen=True)
class VirtualBoxGrasp:
    """Captured hand-root offsets, not a measurement of physical box geometry."""

    object_pose: Pose
    object_hands: HandPoses

    @classmethod
    def capture(cls, hands: HandPoses, *, object_wxyz: Sequence[float]) -> "VirtualBoxGrasp":
        centers = _centers(hands)
        if np.linalg.norm(centers.left.position - centers.right.position) < 1e-6:
            raise ValueError("palm centers must be distinct")
        pose = Pose((centers.left.position + centers.right.position) / 2, object_wxyz)
        return cls(pose, HandPoses(relative_pose(pose, hands.left),
                                  relative_pose(pose, hands.right)))

    def targets(self, object_pose: Pose) -> HandPoses:
        return HandPoses(compose_pose(object_pose, self.object_hands.left),
                         compose_pose(object_pose, self.object_hands.right))


@dataclass(frozen=True)
class BoxSkillPlan:
    skill: str
    session_id: str
    revision: int
    start_phase: BoxSkillPhase
    end_phase: BoxSkillPhase
    configurations: tuple[RobotConfiguration, ...]
    object_poses: tuple[Pose | None, ...]
    owned_joint_ids: tuple[int, ...]
    success: bool
    reasons: tuple[str, ...]
    min_self_clearance_m: float
    warnings: tuple[str, ...] = ("kinematic_only", "payload_environment_unchecked")
    min_payload_clearance_m: float | None = None
    candidate_attempts: tuple[dict, ...] = ()

    @property
    def configuration(self) -> RobotConfiguration:
        """Last checked waypoint; on failure this is only a partial prefix."""
        return self.configurations[-1]

    @property
    def owned_q(self) -> np.ndarray:
        """Positions for the explicit ownership mask, never a full LowCmd."""
        values = np.stack([q.q_sdk[list(self.owned_joint_ids)] for q in self.configurations])
        values.setflags(write=False)
        return values


class BoxSkillSession:
    """Plan independent skills and advance only on an explicit completion report.

    ``complete(plan, observed)`` consumes a measured endpoint from an external
    executor. Offline viewers may deliberately pass the preview endpoint and
    must label that as preview. Planning alone never advances the session.
    No timers, DDS publishers, force controller or automatic skill selection.
    """

    def __init__(self, ik, *, return_configuration: RobotConfiguration,
                 position_step_m: float = 0.01,
                 rotation_step_rad: float = math.radians(3),
                 joint_step_rad: float = math.radians(0.5),
                 payload_clearance: Callable[[RobotConfiguration, Pose], float] | None = None,
                 payload_margin_m: float = 0.005) -> None:
        self.ik = ik
        self.return_configuration = return_configuration
        for name, value in (("position_step_m", position_step_m),
                            ("rotation_step_rad", rotation_step_rad),
                            ("joint_step_rad", joint_step_rad)):
            setattr(self, name, _number(value, name, minimum=1e-6))
        self.phase = BoxSkillPhase.HAND_CONTROL
        self.configuration = return_configuration
        self.grasp: VirtualBoxGrasp | None = None
        self.object_pose: Pose | None = None
        self.session_id = uuid4().hex
        self.revision = 0
        self._pending: BoxSkillPlan | None = None
        self.payload_clearance = payload_clearance
        self.payload_margin_m = _number(payload_margin_m, "payload_margin_m", minimum=0)

    def capture_grasp(self, configuration: RobotConfiguration, *,
                      operator_confirmed: bool,
                      object_wxyz: Sequence[float] | None = None) -> VirtualBoxGrasp:
        if self.phase not in (BoxSkillPhase.HAND_CONTROL, BoxSkillPhase.RETURNED):
            raise ValueError("grasp_already_locked")
        if operator_confirmed is not True:
            raise ValueError("operator_grasp_confirmation_required")
        torso = self.ik.forward_upper_body(configuration).torso
        grasp = VirtualBoxGrasp.capture(
            self.ik.forward(configuration),
            object_wxyz=torso.wxyz if object_wxyz is None else object_wxyz,
        )
        self.grasp, self.object_pose = grasp, grasp.object_pose
        self.configuration = configuration
        self.phase = BoxSkillPhase.GRASP_LOCKED
        self.cancel()
        return grasp

    def cancel(self) -> None:
        """Invalidate pending plans without releasing a possibly held object."""
        self._pending = None
        self.revision += 1

    def hand_back(self, observed: RobotConfiguration, *, operator_confirmed: bool) -> None:
        """Explicit authority hand-back; this does not open hands or move joints."""
        if operator_confirmed is not True:
            raise ValueError("operator_handover_confirmation_required")
        self.cancel()
        self.configuration = observed
        self.grasp = None
        self.object_pose = None
        self.phase = BoxSkillPhase.HAND_CONTROL

    def _require_grasp(self) -> None:
        if self.grasp is None or self.phase in (
            BoxSkillPhase.HAND_CONTROL, BoxSkillPhase.RELEASED, BoxSkillPhase.RETURNED,
        ):
            raise ValueError("grasp_required")

    def _count(self, start: Pose, end: Pose) -> int:
        return max(1, math.ceil(np.linalg.norm(end.position - start.position) / self.position_step_m),
                   math.ceil(quaternion_angle(start.wxyz, end.wxyz) / self.rotation_step_rad))

    def _closure_ok(self, q: RobotConfiguration, pose: Pose) -> bool:
        assert self.grasp is not None
        hands = self.ik.forward(q)
        objects = [compose_pose(actual, inverse_pose(offset)) for actual, offset in (
            (hands.left, self.grasp.object_hands.left),
            (hands.right, self.grasp.object_hands.right),
        )]
        pairs = ((objects[0], pose), (objects[1], pose), (objects[0], objects[1]))
        return all(np.linalg.norm(a.position - b.position) <= self.ik.config.max_position_error_m
                   and quaternion_angle(a.wxyz, b.wxyz) <= self.ik.config.max_orientation_error_rad
                   for a, b in pairs)

    def _plan(self, skill: str, end_phase: BoxSkillPhase,
              targets: list[tuple[HandPoses, Pose | None, float]], *,
              allow_yaw: bool = False,
              joint_goals: list[RobotConfiguration] | None = None,
              cancelled: Callable[[], bool] | None = None) -> BoxSkillPlan:
        self.cancel()
        revision = self.revision
        start = self.configuration
        owned = tuple(int(i) for i in ARM_SDK_INDICES)
        if allow_yaw:
            owned = (0, *owned)
        fixed = [i for i in range(31) if i not in owned]
        qs = [start]
        poses = [self.object_pose]
        reasons: tuple[str, ...] = ()
        clearance = math.inf
        payload_min = math.inf
        attempts = []
        def payload_reason(q, pose):
            nonlocal payload_min
            if self.payload_clearance is None or pose is None:
                return ()
            distance = float(self.payload_clearance(q, pose))
            if not math.isfinite(distance):
                return ("payload_clearance_invalid",)
            payload_min = min(payload_min, distance)
            return ("payload_collision_path",) if distance < self.payload_margin_m else ()

        reasons = payload_reason(start, self.object_pose)
        lower, upper = self.ik.sdk_limits
        for index, (hands, pose, yaw) in enumerate(targets):
            if reasons:
                break
            if self.revision != revision or (cancelled is not None and cancelled()):
                reasons = ("cancelled",)
                break
            seed_q = qs[-1].q_sdk.copy()
            seed_q[0] = yaw
            seed = RobotConfiguration(seed_q)
            if np.any(seed.q_sdk < lower) or np.any(seed.q_sdk > upper):
                reasons = ("joint_limit",)
                break
            def validate(candidate):
                nonlocal clearance
                if not np.array_equal(candidate.q_sdk[fixed], start.q_sdk[fixed]):
                    return ("fixed_joint_changed",)
                if abs(candidate.q_sdk[0] - yaw) > 1e-10:
                    return ("waist_yaw_target_changed",)
                if np.any(candidate.q_sdk < lower) or np.any(candidate.q_sdk > upper):
                    return ("joint_limit",)
                check = self.ik.check_self_collision_path(
                    qs[-1], candidate, max_joint_step_rad=self.joint_step_rad)
                clearance = min(clearance, check.min_collision_distance_m)
                if not check.collision_free:
                    return ("self_collision_path",)
                # Check grasp closure between endpoints, including reseeded IK.
                if pose is not None and joint_goals is None:
                    count = max(1, math.ceil(np.max(np.abs(candidate.q_sdk - qs[-1].q_sdk))
                                             / self.joint_step_rad))
                    previous_pose = poses[-1]
                    assert previous_pose is not None
                    for fraction in np.linspace(0, 1, count + 1):
                        q = RobotConfiguration(qs[-1].q_sdk + fraction * (candidate.q_sdk - qs[-1].q_sdk))
                        sample_pose = _interpolate(previous_pose, pose, fraction)
                        failure = payload_reason(q, sample_pose)
                        if failure:
                            return failure
                        if not self._closure_ok(q, sample_pose):
                            return ("grasp_closure_path",)
                return ()

            if joint_goals is None:
                self.ik.reset(seed)
                solve_candidates = getattr(self.ik, "solve_candidates", None)
                results = (solve_candidates(seed, hands.left, hands.right) if solve_candidates else
                           (self.ik.solve(seed, hands.left, hands.right),))
                proposals = ((r.configuration, () if r.success else
                              (tuple(r.reasons) or ("solver_invalid",)),
                              getattr(r, "diagnostics", None)) for r in results)
            else:
                proposals = ((joint_goals[index], (), None),)
            accepted_clearance, accepted_payload = clearance, payload_min
            reasons = ("no_ik_candidates",)
            for attempt, (candidate, failure, diagnostics) in enumerate(proposals):
                clearance, payload_min = accepted_clearance, accepted_payload
                if self.revision != revision or (cancelled is not None and cancelled()):
                    reasons = ("cancelled",)
                    break
                reasons = failure or validate(candidate)
                attempts.append(dict(waypoint=index + 1, candidate=attempt,
                    success=not reasons, reasons=list(reasons), q_sdk=candidate.q_sdk.tolist(),
                    position_error_m=([diagnostics.left_position_error_m,
                                       diagnostics.right_position_error_m] if diagnostics else None),
                    orientation_error_rad=([diagnostics.left_orientation_error_rad,
                                            diagnostics.right_orientation_error_rad] if diagnostics else None)))
                if not reasons:
                    break
            if reasons:
                break
            qs.append(candidate)
            poses.append(pose)
        if self.revision != revision or (cancelled is not None and cancelled()):
            reasons = ("cancelled",)
        plan = BoxSkillPlan(skill, self.session_id, revision, self.phase, end_phase,
                            tuple(qs), tuple(poses), owned, not reasons, reasons, clearance,
                            min_payload_clearance_m=payload_min if math.isfinite(payload_min) else None,
                            candidate_attempts=tuple(attempts))
        if self.revision == revision:
            self._pending = plan
        return plan

    def _object_path_targets(self, object_poses: Sequence[Pose]):
        self._require_grasp()
        previous = self.object_pose
        targets = []
        for endpoint in object_poses:
            if not isinstance(endpoint, Pose):
                raise ValueError("object path requires Pose endpoints")
            for t in np.linspace(0, 1, self._count(previous, endpoint) + 1)[1:]:
                pose = _interpolate(previous, endpoint, float(t))
                targets.append((self.grasp.targets(pose), pose, float(self.configuration.q_sdk[0])))
            previous = endpoint
        return targets

    def plan_object_path(self, object_poses: Sequence[Pose], *,
                         cancelled: Callable[[], bool] | None = None) -> BoxSkillPlan:
        """Check a piecewise rigid-grasp path without advancing this session."""
        return self._plan("compact_carry", BoxSkillPhase.RETRACTED,
                          self._object_path_targets(object_poses), cancelled=cancelled)

    def plan_lift_retract(self, *, lift_m: float, inward_m: float, tilt_rad: float,
                          cancelled: Callable[[], bool] | None = None) -> BoxSkillPlan:
        """First lift along torso +Z, then pull along -X and tilt about object +Y.

        All inputs are relative to the captured/current pose. One atomic plan;
        no partial stage is accepted into the session automatically.
        """
        self._require_grasp()
        lift = _number(lift_m, "lift_m", minimum=0)
        inward = _number(inward_m, "inward_m", minimum=0)
        tilt = _number(tilt_rad, "tilt_rad")
        assert self.object_pose is not None and self.grasp is not None
        torso = self.ik.forward_upper_body(self.configuration).torso
        start = self.object_pose
        lifted = start.translated(rotate_vector(torso.wxyz, [0, 0, lift]))
        end = Pose(lifted.position + rotate_vector(torso.wxyz, [-inward, 0, 0]),
                   quaternion_multiply(start.wxyz, _axis_rotation((0, 1, 0), tilt)))
        targets = []
        for a, b in ((start, lifted), (lifted, end)):
            for t in np.linspace(0, 1, self._count(a, b) + 1)[1:]:
                pose = _interpolate(a, b, float(t))
                targets.append((self.grasp.targets(pose), pose, float(self.configuration.q_sdk[0])))
        return self._plan("box_lift_retract", BoxSkillPhase.RETRACTED, targets, cancelled=cancelled)

    def plan_retract(self, *, inward_m: float, tilt_rad: float,
                     lift_m: float = 0.0,
                     tilt_axis_object: Sequence[float] = (0, 1, 0),
                     cancelled: Callable[[], bool] | None = None) -> BoxSkillPlan:
        """Tilt about the virtual center while translating along torso -X/+Z.

        Inputs are increments from the current accepted pose. Tilt is about the
        captured object's local axis, not independent mirrored wrist rotation.
        """
        self._require_grasp()
        inward = _number(inward_m, "inward_m", minimum=0)
        lift = _number(lift_m, "lift_m")
        tilt = _number(tilt_rad, "tilt_rad")
        assert self.object_pose is not None and self.grasp is not None
        start = self.object_pose
        torso = self.ik.forward_upper_body(self.configuration).torso
        end = Pose(start.position + rotate_vector(torso.wxyz, [-inward, 0, lift]),
                   quaternion_multiply(start.wxyz, _axis_rotation(tilt_axis_object, tilt)))
        targets = []
        for t in np.linspace(0, 1, self._count(start, end) + 1)[1:]:
            pose = _interpolate(start, end, float(t))
            targets.append((self.grasp.targets(pose), pose, float(self.configuration.q_sdk[0])))
        return self._plan("box_retract", BoxSkillPhase.RETRACTED, targets, cancelled=cancelled)

    def plan_turn(self, *, waist_yaw_rad: float,
                  cancelled: Callable[[], bool] | None = None) -> BoxSkillPlan:
        """Absolute SDK waist-yaw target; carry the virtual object with the torso.

        Uses actual torso FK at each yaw, including the waist pivot and current
        fixed roll/pitch, rather than rotating around the pelvis origin.
        """
        self._require_grasp()
        yaw = _number(waist_yaw_rad, "waist_yaw_rad")
        assert self.object_pose is not None and self.grasp is not None
        start_q = self.configuration.q_sdk
        torso = self.ik.forward_upper_body(self.configuration).torso
        torso_object = relative_pose(torso, self.object_pose)
        count = max(1, math.ceil(abs(yaw - start_q[0]) / self.rotation_step_rad))
        targets = []
        for t in np.linspace(0, 1, count + 1)[1:]:
            q = start_q.copy()
            q[0] += t * (yaw - start_q[0])
            current_torso = self.ik.forward_upper_body(RobotConfiguration(q)).torso
            pose = compose_pose(current_torso, torso_object)
            targets.append((self.grasp.targets(pose), pose, float(q[0])))
        return self._plan("waist_turn", BoxSkillPhase.TURNED, targets,
                          allow_yaw=True, cancelled=cancelled)

    def plan_place(self, target: Pose, *, via: Pose | None = None,
                   cancelled: Callable[[], bool] | None = None) -> BoxSkillPlan:
        """User-specified virtual-center target and optional slot entrance pose.

        Target and via are absolute pelvis-frame poses. Reaching the endpoint
        means PLACED geometrically, not that the box is supported or released.
        """
        self._require_grasp()
        if not isinstance(target, Pose) or (via is not None and not isinstance(via, Pose)):
            raise ValueError("target/via must be pelvis-frame Pose values")
        assert self.object_pose is not None and self.grasp is not None
        previous = self.object_pose
        targets = []
        for end in ([via, target] if via is not None else [target]):
            for t in np.linspace(0, 1, self._count(previous, end) + 1)[1:]:
                pose = _interpolate(previous, end, float(t))
                targets.append((self.grasp.targets(pose), pose, float(self.configuration.q_sdk[0])))
            previous = end
        return self._plan("box_place", BoxSkillPhase.PLACED, targets, cancelled=cancelled)

    def plan_release(self, *, separation_per_hand_m: float,
                     support_confirmed: bool,
                     cancelled: Callable[[], bool] | None = None) -> BoxSkillPlan:
        """Open the friction clamp along the palm-center line, no finger action."""
        self._require_grasp()
        if support_confirmed is not True:
            raise ValueError("operator_support_confirmation_required")
        distance = _number(separation_per_hand_m, "separation_per_hand_m", minimum=1e-6)
        hands = self.ik.forward(self.configuration)
        centers = _centers(hands)
        line = centers.left.position - centers.right.position
        norm = np.linalg.norm(line)
        if norm < 1e-6:
            raise ValueError("palm centers must be distinct")
        delta = line / norm * distance
        targets = [(HandPoses(hands.left.translated(t * delta), hands.right.translated(-t * delta)),
                    None, float(self.configuration.q_sdk[0]))
                   for t in np.linspace(0, 1, max(1, math.ceil(distance / self.position_step_m)) + 1)[1:]]
        return self._plan("box_release", BoxSkillPhase.RELEASED, targets, cancelled=cancelled)

    def plan_return(self, *, cancelled: Callable[[], bool] | None = None) -> BoxSkillPlan:
        """Return arms/yaw after release. A blocked direct path is not executed."""
        if self.phase is not BoxSkillPhase.RELEASED:
            raise ValueError("release_required_before_return")
        start = self.configuration.q_sdk
        end = start.copy()
        owned = [0, *ARM_SDK_INDICES]
        end[owned] = self.return_configuration.q_sdk[owned]
        count = max(1, math.ceil(np.max(np.abs(end - start)) / self.joint_step_rad))
        qs = [RobotConfiguration(start + t * (end - start)) for t in np.linspace(0, 1, count + 1)[1:]]
        targets = [(self.ik.forward(q), None, float(q.q_sdk[0])) for q in qs]
        return self._plan("return_posture", BoxSkillPhase.RETURNED, targets,
                          allow_yaw=True, joint_goals=qs, cancelled=cancelled)

    def complete(self, plan: BoxSkillPlan, observed: RobotConfiguration, *,
                 joint_tolerance_rad: float = 0.02) -> None:
        """Accept explicit endpoint feedback; never call merely because IK finished."""
        tolerance = _number(joint_tolerance_rad, "joint_tolerance_rad", minimum=0)
        if (plan is not self._pending or plan.session_id != self.session_id
                or plan.revision != self.revision or plan.start_phase != self.phase):
            raise ValueError("stale_or_foreign_plan")
        if not plan.success:
            raise ValueError("blocked_plan")
        if np.max(np.abs(observed.q_sdk - plan.configuration.q_sdk)) > tolerance:
            raise ValueError("endpoint_not_reached")
        pose = plan.object_poses[-1]
        if pose is not None and not self._closure_ok(observed, pose):
            raise ValueError("endpoint_grasp_closure")
        self.configuration = observed
        self.phase = plan.end_phase
        self.object_pose = pose
        if self.phase in (BoxSkillPhase.RELEASED, BoxSkillPhase.RETURNED):
            self.grasp = None
        self.cancel()
