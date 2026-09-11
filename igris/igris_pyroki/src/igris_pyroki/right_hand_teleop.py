"""Right-hand relative object control, latest-only and preview-only.

No DDS, command publisher, or actuator dependency. The caller owns a single
solver worker; release() can invalidate its in-flight result from another thread.
"""
from dataclasses import dataclass
import json
import math
import threading
import time
import numpy as np

from ._rigid import (quaternion_multiply, quaternion_conjugate, quaternion_angle,
                     rotate_vector, slerp_wxyz)
from .configuration import RobotConfiguration
from .geometry import Pose


@dataclass(frozen=True)
class HandInput:
    source: str
    sequence: int
    sent_at: float  # same-host monotonic; NOT device wall clock/header.seq
    pose: Pose | None = None
    right_q: tuple[float, ...] | None = None

    def __post_init__(self):
        if not self.source or not isinstance(self.source, str):
            raise ValueError('source required')
        if isinstance(self.sequence, bool) or not isinstance(self.sequence, int) or self.sequence < 0:
            raise ValueError('sequence must be nonnegative integer')
        if not math.isfinite(self.sent_at):
            raise ValueError('invalid input time')
        if (self.pose is None) == (self.right_q is None):
            raise ValueError('exactly one of pose or right_q required')
        if self.pose is not None and not isinstance(self.pose, Pose):
            raise ValueError('pose required')
        if self.right_q is not None:
            q = np.asarray(self.right_q, dtype=float)
            if q.shape != (7,) or not np.isfinite(q).all():
                raise ValueError('right_q requires seven finite radians')
            object.__setattr__(self, 'right_q', tuple(float(v) for v in q))


def decode_hand_packet(data, *, received_at):
    """Local observer packet. Only seven right-arm targets enter the preview."""
    raw = json.loads(data)
    if not isinstance(raw, dict) or raw.get('version') != 1:
        raise ValueError('unsupported packet')
    sample = HandInput(raw['source'], raw['sequence'], raw['sent_at'], right_q=raw['right_q'])
    if not 0 <= received_at - sample.sent_at <= .2:
        raise ValueError('old/future packet or clocks not on same host')
    return sample


class LatestHandInput:
    def __init__(self):
        self._lock = threading.Lock()
        self._sample = None
        self.received = 0

    def put(self, sample):
        with self._lock:
            previous = self._sample
            if previous is not None and previous.source == sample.source and (
                    sample.sequence <= previous.sequence or sample.sent_at < previous.sent_at):
                return False
            self._sample = sample
            self.received += 1
            return True

    def latest(self):
        with self._lock:
            return self._sample


class RightHandObjectMapping:
    """Decoupled translation + rotation about the BOX center, not hand pivot."""
    def __init__(self, hand, box, *, translation_scale=.5, axes_wxyz=(1,0,0,0)):
        if not math.isfinite(translation_scale) or translation_scale <= 0:
            raise ValueError('translation_scale must be positive finite')
        self.hand, self.box, self.scale = hand, box, translation_scale
        self.axes = Pose([0,0,0], axes_wxyz).wxyz

    def target(self, hand):
        shift = self.scale * rotate_vector(self.axes, hand.position-self.hand.position)
        rotation = quaternion_multiply(hand.wxyz, quaternion_conjugate(self.hand.wxyz))
        rotation = quaternion_multiply(quaternion_multiply(self.axes, rotation),
                                       quaternion_conjugate(self.axes))
        return Pose(self.box.position+shift, quaternion_multiply(rotation, self.box.wxyz))


@dataclass(frozen=True)
class PreviewUpdate:
    accepted: bool
    reasons: tuple[str, ...]
    configuration: RobotConfiguration
    object_pose: Pose
    requested_pose: Pose | None
    solve_s: float
    input_age_s: float
    sequence: int


class RightHandPreview:
    """Bounded local steps through the existing collision/grasp path gates.

    Supply RealtimeBimanualIK, NOT the precise-fallback adapter. The deadline is
    an acceptance deadline, not a preemptible JAX execution guarantee.
    """
    def __init__(self, session, *, clock=time.monotonic, deadline_s=.1,
                 input_timeout_s=.2, translation_scale=.5):
        self.session, self.clock = session, clock
        self.deadline_s, self.input_timeout_s = deadline_s, input_timeout_s
        self.translation_scale = translation_scale
        self.mapping = None
        self.source = None
        self.fault = None
        self._revision = 0
        self._lock = threading.RLock()
        self._previous_tick = clock()
        self._input_base = session.configuration

    def hand_pose(self, sample):
        if sample.pose is not None:
            return sample.pose
        # Torso/legs and the unused left arm do not follow TOW3 input.
        q = self._input_base.q_sdk.copy()
        q[22:29] = sample.right_q
        lower, upper = self.session.ik.sdk_limits
        if np.any(q[22:29] < lower[22:29]) or np.any(q[22:29] > upper[22:29]):
            raise ValueError('right_input_joint_limit')
        return self.session.ik.forward(RobotConfiguration(q)).right

    def capture(self, sample):
        if sample is None or not 0 <= self.clock()-sample.sent_at <= self.input_timeout_s:
            raise ValueError('fresh right-hand input required')
        hand = self.hand_pose(sample)
        with self._lock:
            self._revision += 1
            self.mapping = RightHandObjectMapping(hand, self.session.object_pose,
                                                  translation_scale=self.translation_scale)
            self.source, self.fault = sample.source, None
            self._previous_tick = self.clock()

    def release(self):
        """Release input clutch, NOT the box grasp or physical gripper."""
        with self._lock:
            self._revision += 1
            self.mapping = None

    def step(self, sample):
        started = self.clock()
        age = math.inf if sample is None else started-sample.sent_at
        sequence = -1 if sample is None else sample.sequence
        requested = None
        def result(accepted, reasons):
            return PreviewUpdate(accepted, tuple(reasons), self.session.configuration,
                self.session.object_pose, requested, self.clock()-started,
                math.inf if sample is None else self.clock()-sample.sent_at, sequence)
        with self._lock:
            revision, mapping = self._revision, self.mapping
            if self.fault:
                return result(False, (self.fault,))
            if mapping is None:
                return result(False, ('unlocked',))
            if not 0 <= age <= self.input_timeout_s:
                self.fault = 'input_stale'
                return result(False, (self.fault,))
            if sample.source != self.source:
                self.fault = 'source_changed'
                return result(False, (self.fault,))
        try:
            requested = mapping.target(self.hand_pose(sample))
            previous = self.session.object_pose
            delta = requested.position-previous.position
            distance = float(np.linalg.norm(delta))
            angle = quaternion_angle(previous.wxyz, requested.wxyz)
            if distance < 1e-7 and angle < 1e-6:
                self._previous_tick = started
                return result(False, ('at_target',))
            dt = min(.05, max(1/60, started-self._previous_tick))
            self._previous_tick = started
            # At most 5 mm / 2 deg per solve; elapsed pause never causes a jump.
            fraction = min(1., min(.005,.1*dt)/max(distance,1e-12),
                           min(math.radians(2),math.radians(45)*dt)/max(angle,1e-12))
            endpoint = Pose(previous.position+fraction*delta,
                            slerp_wxyz(previous.wxyz,requested.wxyz,fraction))
            expired = lambda: self._revision != revision or self.clock()-started > self.deadline_s
            plan = self.session.plan_object_path([endpoint], cancelled=expired)
            with self._lock:
                if revision != self._revision:
                    return result(False, ('cancelled',))
                if self.clock()-started > self.deadline_s:
                    return result(False, ('solve_deadline',))
                if self.clock()-sample.sent_at > self.input_timeout_s:
                    self.fault = 'input_stale'
                    return result(False, (self.fault,))
                if not plan.success:
                    return result(False, plan.reasons)
                self.session.configuration = plan.configuration
                self.session.object_pose = plan.object_poses[-1]
                return result(True, ())
        except Exception as exc:
            self.fault = f'preview_error:{type(exc).__name__}:{exc}'
            return result(False, (self.fault,))


def create_right_hand_preview(base_ik, start, primitives, box_size, object_wxyz):
    """Own a separate bounded solver; do not share mutable IK with GUI/planner."""
    from dataclasses import fields
    from .solver import RealtimeBimanualIK, RealtimeBimanualSolverConfig, SolverConfig
    from .payload_collision import BodyPayloadGuard
    from .box_skills import BoxSkillSession
    config = RealtimeBimanualSolverConfig(
        **{f.name:getattr(base_ik.config,f.name) for f in fields(SolverConfig)}, max_iterations=3)
    ik = RealtimeBimanualIK(config)
    ik.replace_collision_spheres(base_ik.collision_spheres)
    ik.replace_collision_primitives(base_ik.collision_primitives)
    guard = BodyPayloadGuard(ik, primitives, box_size)
    session = BoxSkillSession(ik, return_configuration=start, position_step_m=.006,
        rotation_step_rad=math.radians(2.1), payload_clearance=guard)
    session.capture_grasp(start, operator_confirmed=True, object_wxyz=object_wxyz)
    ik.warmup(start)
    # Compile the same small connecting-path checks before exposing Lock.
    session.plan_object_path([session.object_pose.translated([.001,0,0])])
    ik.reset(start)
    return RightHandPreview(session)
