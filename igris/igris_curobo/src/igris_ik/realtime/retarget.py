"""Operator-frame retargeting guards for the VR teleop loop -- pure numpy, no ROS.

Three of the four pieces are ported from ROBOTIS' ``cyclo_control`` (Apache-2.0), as ideas
rather than code: :class:`ReferenceJumpChecker` is ``utils/reference_checker_node.cpp`` (a
goal that moves more than 0.1 m or 30 deg between consecutive frames is a tracking glitch,
not an operator), :class:`StartGate` is the startup arming check in
``nodes/ai_worker/vr_controller_node.cpp`` (control only enables once both goals sit near the
measured end effectors), and :func:`clamp_reach` is the sphere version of
``scripts/arm_retargeting.py::_project_wrist_to_forearm_length`` (re-express the human target
at the robot's own limb length instead of asking for reach it does not have).

:class:`DeltaCalibration` is ours: one calibration frame makes the operator's pose the zero of
a delta mapping onto the robot's own pose, so the two frames never have to be aligned
absolutely -- only their yaw, which the HMD gives.

Quaternions are wxyz. Output coordinates follow the calibrated robot poses' reference frame.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Sequence

import numpy as np

from igris_ik.geometry import Pose, UpperBodyTargets, conjugate_wxyz, multiply_wxyz
from igris_ik.realtime.gravity import _matrix

# Shoulder roots in the pelvis frame, measured 2026-09-04 on the fixed-hand MJCF
# (``igris_ik.sim.mujoco_model.load_fixed_hand_model``, ``l_/r_shoulder_frame``).
SHOULDER_LEFT = np.asarray([-0.050, 0.171, 0.332])
SHOULDER_RIGHT = np.asarray([-0.050, -0.171, 0.332])
# Same measurement: shoulder -> wrist_connector is 0.4865 m with the arm straight (all arm
# joints at 0) and 0.4842 m at ``RobotConfiguration.default()`` -- the arms hang nearly
# straight at rest, so there is only ~2 mm of room. The clamp has to sit inside the straight
# arm (the IK singularity, ~10 deg of elbow bend left) and *outside* the robot's own resting
# pose: a smaller radius (0.46 was tried) clamps every frame and pulls the hands 2.4 cm in
# before the operator has moved at all.
REACH_M = 0.485


def _angle_deg(left: Sequence[float], right: Sequence[float]) -> float:
    """Rotation angle between two unit wxyz quaternions, like cyclo's ``pose_error``."""
    dot = abs(float(np.dot(np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64))))
    return math.degrees(2.0 * math.acos(min(1.0, dot)))


def _yaw_rad(wxyz: Sequence[float]) -> float:
    w, x, y, z = (float(value) for value in wxyz)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _yaw_wxyz(psi: float) -> np.ndarray:
    return np.asarray([math.cos(0.5 * psi), 0.0, 0.0, math.sin(0.5 * psi)])


def _wrap(angle: float) -> float:
    """An angle difference folded into (-pi, pi]."""
    return (float(angle) + math.pi) % (2.0 * math.pi) - math.pi


def hmd_waist_yaw(head: Pose, head_zero_yaw: float, waist_zero: float, limits) -> float:
    """Clutched HMD yaw in SDK sign; positive SDK yaw turns right.

    Direct motor target for torso-root teleop; never an arm IK optimization variable.
    HMD translation, roll and pitch do not drive the waist.
    """
    delta = _wrap(_yaw_rad(head.wxyz) - head_zero_yaw)
    return float(np.clip(waist_zero - delta, *limits))


def hand_pair_bearing(operator: UpperBodyTargets) -> float:
    """Yaw of the left-hand -> right-hand vector in the xy plane, in the stream's own frame.

    A glance leaves this where it is; a torso turn carries it with the head. The head -> hand
    midpoint bearing was tried first (2026-09-07) and is degenerate exactly where every session
    starts: with the arms at the sides the midpoint sits 2 cm from the head axis, so its bearing
    is 0 or 180 deg on a whim of the calibration pose and the signature flips sign for the
    whole session. The hand pair is 0.2-0.45 m long in every pose the operator uses, and a
    parallel sweep of both hands (the S10 glance) does not rotate it either.
    """
    pair = operator.right.position - operator.left.position
    return math.atan2(float(pair[1]), float(pair[0]))


def _body_frames(
    targets: UpperBodyTargets, yaw: float | None = None
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Each hand as ``(offset from the HMD, rotation)``, both in the ``yaw`` frame.

    ``yaw`` defaults to the HMD's own yaw; :class:`DeltaCalibration` hands in the filtered
    body yaw instead, so a glance does not swing the frame the hands are measured in.
    """
    back = _yaw_wxyz(-(_yaw_rad(targets.head.wxyz) if yaw is None else float(yaw)))
    unyaw = _matrix(back)
    return {
        name: (
            unyaw @ (hand.position - targets.head.position),
            multiply_wxyz(back, hand.wxyz),
        )
        for name, hand in (("left", targets.left), ("right", targets.right))
    }


@dataclass
class ReferenceJumpChecker:
    """Reject a goal pair that teleported since the last *accepted* one."""

    pos_m: float = 0.10
    ori_deg: float = 30.0
    _last: tuple[Pose, Pose] | None = field(default=None, init=False, repr=False)

    def check(self, left: Pose, right: Pose) -> str | None:
        """``None`` if the pair is sane (and is remembered), else a short reason."""
        if self._last is not None:
            for name, new, old in (("left", left, self._last[0]), ("right", right, self._last[1])):
                moved = float(np.linalg.norm(new.position - old.position))
                if moved > self.pos_m:
                    return f"{name} {moved:.2f} m"
                turned = _angle_deg(new.wxyz, old.wxyz)
                if turned > self.ori_deg:
                    return f"{name} {turned:.0f} deg"
        # only an accepted pair becomes the reference, so a single glitch frame is dropped
        # and the next sane frame is measured against the last good one
        self._last = (left, right)
        return None

    def reset(self) -> None:
        self._last = None


def clamp_reach(pose: Pose, shoulder: Sequence[float], radius_m: float) -> tuple[Pose, bool]:
    """Pull a target onto the shoulder sphere, keeping its direction and orientation."""
    origin = np.asarray(shoulder, dtype=np.float64)
    offset = pose.position - origin
    reach = float(np.linalg.norm(offset))
    if reach <= radius_m or reach < 1e-9:
        return pose, False
    return Pose(origin + offset * (radius_m / reach), pose.wxyz), True


def clamp_bimanual_reach(left: Pose, right: Pose, shoulder_left, shoulder_right,
                         radius_m: float, *, preserve_relative: bool = True,
                         wrist_offsets=None) -> tuple[Pose, Pose, bool]:
    """Clamp independently when disabled, otherwise move the pair together into reach.

    Inspired by cyclo_control's wrist-distance priority. Here the relative vector is
    preserved exactly; an infeasible pair is rejected instead of squeezing the object.
    """
    if not math.isfinite(radius_m) or radius_m <= 0:
        raise ValueError("reach radius must be finite and positive")
    if wrist_offsets is not None:
        offsets = np.asarray(wrist_offsets, dtype=float)
        if offsets.shape != (2, 3) or not np.isfinite(offsets).all():
            raise ValueError("wrist offsets must be two finite tool-frame 3-vectors")
        # The arm's reach ends at the wrist. Shift each sphere into tool-position
        # space at the requested orientation, retaining the EE pair constraint.
        shoulder_left = np.asarray(shoulder_left) - _matrix(left.wxyz) @ offsets[0]
        shoulder_right = np.asarray(shoulder_right) - _matrix(right.wxyz) @ offsets[1]
    if not preserve_relative:
        left, left_hit = clamp_reach(left, shoulder_left, radius_m)
        right, right_hit = clamp_reach(right, shoulder_right, radius_m)
        return left, right, left_hit or right_hit
    midpoint = (left.position + right.position) / 2
    half = (left.position - right.position) / 2
    centers = (np.asarray(shoulder_left) - half, np.asarray(shoulder_right) + half)
    if any(c.shape != (3,) or not np.isfinite(c).all() for c in centers):
        raise ValueError("reach shoulders must be finite 3-vectors")
    if np.linalg.norm(centers[0] - centers[1]) > 2 * radius_m:
        raise ValueError("hand separation exceeds bimanual reach")
    original = midpoint.copy()
    # ponytail: 32 alternating projections; hold near tangency if unconverged, use an
    # analytic lens projection if such edge-of-workspace poses become a real task need.
    for _ in range(32):
        for center in centers:
            delta = midpoint - center
            distance = np.linalg.norm(delta)
            if distance > radius_m:
                midpoint = center + delta * (radius_m / distance)
        if all(np.linalg.norm(midpoint - c) <= radius_m + 1e-6 for c in centers):
            shift = midpoint - original
            return left.translated(shift), right.translated(shift), bool(np.linalg.norm(shift) > 1e-9)
    raise ValueError("bimanual reach projection did not converge")


class TorsoYawEstimator:
    """Tell a torso turn from a head glance, from the HMD yaw and where the hands sit.

    The HMD gives head yaw, not body yaw, and the two only agree when the operator turns his
    whole body. The tell is what the hands do: a glance leaves them where they are, a torso
    turn carries them along, so the *bearing* of the left-hand -> right-hand vector turns
    with the head. Hence the **signature**: ``|dpsi| > signature_deg`` and the bearing turned the
    same way by more than half of it.

    Two outputs come off the same delta:

    * :attr:`frame_yaw_rad` -- the yaw of the frame the hands are measured in. It follows the
      head as soon as the signature is there (EMA ``tau_frame_s``), so the hands ride the
      torso through a turn instead of sweeping sideways.
    * :attr:`waist_yaw_delta_rad` -- the world-yaw turn to ask the waist for, and only once
      the turn is committed: engage at ``engage_deg`` **with** the signature, release below
      ``release_deg``, then EMA ``tau_waist_s``, ``rate_deg_s`` and +-``limit_deg``. This is a
      *world* yaw; the SDK's ``waist_yaw`` turns the robot right, so the caller negates it.

    Residual ambiguity: a glance while the hands *rotate around each other* (one forward,
    one back) reads as a torso turn. A parallel sweep of both hands does not (the pair vector
    keeps its direction), so the old S10 case is covered.
    """

    def __init__(
        self,
        engage_deg: float = 20.0,
        release_deg: float = 10.0,
        signature_deg: float = 5.0,
        tau_frame_s: float = 0.25,
        tau_waist_s: float = 0.5,
        rate_deg_s: float = 30.0,
        limit_deg: float = 60.0,
    ) -> None:
        self.engage_rad = math.radians(float(engage_deg))
        self.release_rad = math.radians(float(release_deg))
        self.signature_rad = math.radians(float(signature_deg))
        self.tau_frame_s = float(tau_frame_s)
        self.tau_waist_s = float(tau_waist_s)
        self.rate_rad_s = math.radians(float(rate_deg_s))
        self.limit_rad = math.radians(float(limit_deg))
        self._psi0 = 0.0
        self._bearing0 = 0.0
        self._frame = 0.0   # EMA of the frame yaw delta
        self._waist = 0.0   # EMA of the waist target, before the rate limit
        self._out = 0.0     # the rate-limited waist target
        self.delta_yaw_rad = 0.0
        self.engaged = False
        self.signature = False

    def calibrate(self, head_yaw_rad: float, bearing_rad: float) -> None:
        """Take this head yaw and hand bearing as the zero, and clear the filters."""
        self._psi0 = float(head_yaw_rad)
        self._bearing0 = float(bearing_rad)
        self._frame = self._waist = self._out = self.delta_yaw_rad = 0.0
        self.engaged = self.signature = False

    def update(self, head_yaw_rad: float, bearing_rad: float, dt: float) -> None:
        """Advance one stream frame."""
        dpsi = _wrap(float(head_yaw_rad) - self._psi0)
        dbearing = _wrap(float(bearing_rad) - self._bearing0)
        self.delta_yaw_rad = dpsi
        self.signature = (
            abs(dpsi) > self.signature_rad
            and dbearing * dpsi > 0.0
            and abs(dbearing) > 0.5 * abs(dpsi)
        )
        if not self.engaged and abs(dpsi) > self.engage_rad and self.signature:
            self.engaged = True
        elif self.engaged and abs(dpsi) < self.release_rad:
            self.engaged = False
        step = float(dt)
        waist_target = min(self.limit_rad, max(-self.limit_rad, dpsi if self.engaged else 0.0))
        frame_target = dpsi if (self.engaged or self.signature) else 0.0
        self._frame += (frame_target - self._frame) * min(1.0, step / self.tau_frame_s)
        self._waist += (waist_target - self._waist) * min(1.0, step / self.tau_waist_s)
        slew = self.rate_rad_s * step
        self._out += min(slew, max(-slew, self._waist - self._out))

    @property
    def frame_yaw_rad(self) -> float:
        """Yaw of the frame the hands are measured in (absolute, not a delta)."""
        return self._psi0 + self._frame

    @property
    def waist_yaw_delta_rad(self) -> float:
        """World yaw to turn the torso by, filtered, rate-limited and clipped."""
        return self._out


class DeltaCalibration:
    """Map operator poses onto robot poses as deltas from one shared calibration frame.

    Positions and orientations are both relative: at the calibration frame the mapping is the
    identity on the robot's own pose, so an operator standing anywhere with any hand offset
    starts the session without moving the robot. The only absolute term is the HMD yaw, which
    anchors the operator's heading to the robot's -- roll and pitch of the head are dropped.

    ``delta_scale`` shrinks the operator's *position* delta (rotations are never scaled): the
    robot's arm is 0.485 m against a human's ~0.65 m, so half of a 2026-09-07 session's frames
    asked for reach it does not have.

    ``body_relative`` (the default, and only with a head in the sample) measures each hand as
    its offset from the HMD in the body-yaw frame and takes the delta of *that*: an operator who
    turns his body carries his hands with him instead of sweeping them sideways. The world
    stream measured on 2026-09-07 drifted 15 deg of head yaw (45 deg peak), which put both raw
    hand deltas 0.21-0.27 m into +y and the robot's right hand inside 12 cm of its own midline
    on 64 % of frames -- the one self-collision pair the IK ever reported.

    That body yaw is :class:`TorsoYawEstimator`'s, not the raw HMD yaw, so a glance leaves the
    hands alone. The estimator's other output, :attr:`waist_yaw_delta_rad`, is the torso turn
    to hand to the waist -- the mapping itself never spins the hands or the torso goal, because
    the robot's own waist does that turn in the world.

    ``direct_hmd_yaw=True`` instead uses the HMD yaw immediately, matching direct
    waist-yaw teleop. HMD translation is the body-origin proxy; roll/pitch are ignored.
    A rigid operator turn leaves both body-relative hand goals unchanged. Looking
    aside without turning the body is not distinguishable from an intended waist turn.
    """

    def __init__(
        self,
        delta_scale: float = 1.0,
        body_relative: bool = True,
        estimator: "TorsoYawEstimator | None" = None,
        separation_scale: float | None = None,
        direct_hmd_yaw: bool = False,
    ) -> None:
        if not math.isfinite(float(delta_scale)) or not float(delta_scale) > 0.0:
            raise ValueError("delta_scale must be > 0")
        self.delta_scale = float(delta_scale)
        self.separation_scale = self.delta_scale if separation_scale is None else float(separation_scale)
        if not math.isfinite(self.separation_scale) or self.separation_scale <= 0:
            raise ValueError("separation_scale must be finite and positive")
        self.body_relative = bool(body_relative)
        self.direct_hmd_yaw = bool(direct_hmd_yaw)
        if self.direct_hmd_yaw and (not self.body_relative or estimator is not None):
            raise ValueError("direct_hmd_yaw requires body_relative and no estimator")
        self._direct_frame_yaw = 0.
        if estimator is None and self.body_relative and not self.direct_hmd_yaw:
            estimator = TorsoYawEstimator()
        self.estimator = estimator
        self._operator: UpperBodyTargets | None = None
        self._robot: UpperBodyTargets | None = None
        self._zero_body: dict[str, tuple[np.ndarray, np.ndarray]] | None = None
        self.head_yaw_rad = 0.0

    @property
    def calibrated(self) -> bool:
        return self._operator is not None

    @property
    def body_frame(self) -> bool:
        """Whether :meth:`map` measures the hands against the operator's body or the world."""
        return self._zero_body is not None

    @property
    def frame_yaw_rad(self) -> float:
        """Yaw of the frame the hands are measured in: the estimator's, else the calibration's."""
        if self.direct_hmd_yaw:
            return self._direct_frame_yaw
        return self.head_yaw_rad if self.estimator is None else self.estimator.frame_yaw_rad

    @property
    def waist_yaw_delta_rad(self) -> float:
        """World yaw the operator's torso has turned by; 0 without a body-frame estimator."""
        return 0.0 if self.estimator is None else self.estimator.waist_yaw_delta_rad

    def calibrate(self, operator: UpperBodyTargets, robot: UpperBodyTargets) -> None:
        self._operator = operator
        self._robot = robot
        self.head_yaw_rad = 0.0 if operator.head is None else _yaw_rad(operator.head.wxyz)
        self._direct_frame_yaw = self.head_yaw_rad
        self._zero_body = (
            _body_frames(operator) if self.body_relative and operator.head is not None else None
        )
        if self.estimator is not None and operator.head is not None:
            self.estimator.calibrate(self.head_yaw_rad, hand_pair_bearing(operator))

    def map(self, operator: UpperBodyTargets, dt: float = 1.0 / 30.0) -> UpperBodyTargets:
        """One stream frame, ``dt`` seconds after the last one (the estimator's only clock)."""
        if self._operator is None or self._robot is None:
            raise RuntimeError("calibrate() before map()")
        if self.direct_hmd_yaw:
            if operator.head is None:
                raise ValueError("direct HMD body frame requires a head pose")
            self._direct_frame_yaw = _yaw_rad(operator.head.wxyz)
        if self.estimator is not None and operator.head is not None:
            self.estimator.update(
                _yaw_rad(operator.head.wxyz), hand_pair_bearing(operator), dt
            )
        if self._zero_body is not None and operator.head is not None:
            return self._map_body(operator)
        back = _yaw_wxyz(-self.head_yaw_rad)
        forward = _yaw_wxyz(self.head_yaw_rad)
        unyaw = _matrix(back)
        hands = {}
        for name in ("left", "right"):
            now, zero = getattr(operator, name), getattr(self._operator, name)
            robot0 = getattr(self._robot, name)
            moved = multiply_wxyz(now.wxyz, conjugate_wxyz(zero.wxyz))
            hands[name] = Pose(
                robot0.position + unyaw @ (self.delta_scale * (now.position - zero.position)),
                multiply_wxyz(multiply_wxyz(multiply_wxyz(back, moved), forward), robot0.wxyz),
            )
        torso = self._robot.torso if self._robot.torso is not None else self._robot.head
        return self._pair_targets(hands, torso)

    def _map_body(self, operator: UpperBodyTargets) -> UpperBodyTargets:
        now = _body_frames(operator, self.frame_yaw_rad)
        hands = {}
        for name in ("left", "right"):
            robot0 = getattr(self._robot, name)
            offset, rotation = now[name]
            zero_offset, zero_rotation = self._zero_body[name]
            hands[name] = Pose(
                robot0.position + self.delta_scale * (offset - zero_offset),
                multiply_wxyz(
                    multiply_wxyz(rotation, conjugate_wxyz(zero_rotation)), robot0.wxyz
                ),
            )
        # No spin of the hands or the torso goal: the operator's turn goes to the waist as a
        # joint command (see :attr:`waist_yaw_delta_rad`), and the robot's own torso then
        # carries the hands the way the operator's does. Spinning the targets *as well* asks
        # the arms to do the turn twice, which is what folded the arms in the 2026-09-07 run.
        torso = self._robot.torso if self._robot.torso is not None else self._robot.head
        return self._pair_targets(hands, torso)

    def _pair_targets(self, hands: dict, torso: Pose) -> UpperBodyTargets:
        # Common travel uses delta_scale, relative travel uses separation_scale. The
        # calibrated robot separation remains unchanged; only the operator's delta scales.
        left_delta = hands["left"].position - self._robot.left.position
        right_delta = hands["right"].position - self._robot.right.position
        correction = (left_delta - right_delta) * .5 * (self.separation_scale / self.delta_scale - 1)
        return UpperBodyTargets(left=hands["left"].translated(correction),
                                right=hands["right"].translated(-correction), torso=torso)


@dataclass
class StartGate:
    """How far the goals are from the measured hands, and whether that is close enough."""

    pos_m: float = 0.15
    ori_deg: float = 45.0

    def distances(self, targets: UpperBodyTargets, measured: UpperBodyTargets) -> dict:
        result = {}
        for name in ("left", "right"):
            goal, hand = getattr(targets, name), getattr(measured, name)
            result[f"{name}_m"] = float(np.linalg.norm(goal.position - hand.position))
            result[f"{name}_deg"] = _angle_deg(goal.wxyz, hand.wxyz)
        return result

    def ok(self, distances: dict) -> bool:
        return all(
            distances[f"{name}_m"] <= self.pos_m and distances[f"{name}_deg"] <= self.ori_deg
            for name in ("left", "right")
        )
