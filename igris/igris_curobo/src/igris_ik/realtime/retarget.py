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

Quaternions are wxyz, poses are in the robot's pelvis frame ``P``.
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


def _body_frames(targets: UpperBodyTargets) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Each hand as ``(offset from the HMD, rotation)``, both in the HMD-yaw frame."""
    back = _yaw_wxyz(-_yaw_rad(targets.head.wxyz))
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


class DeltaCalibration:
    """Map operator poses onto robot poses as deltas from one shared calibration frame.

    Positions and orientations are both relative: at the calibration frame the mapping is the
    identity on the robot's own pose, so an operator standing anywhere with any hand offset
    starts the session without moving the robot. The only absolute term is the HMD yaw, which
    anchors the operator's heading to the robot's -- roll and pitch of the head are dropped.

    ``delta_scale`` shrinks the operator's *position* delta (rotations are never scaled): the
    robot's arm is 0.485 m against a human's ~0.65 m, so half of a 2026-09-07 session's frames
    asked for reach it does not have. ``waist_yaw=False`` drops the head-yaw term from the
    torso goal, which a locked waist cannot follow anyway -- it only fails the head residual.

    ``body_relative`` (the default, and only with a head in the sample) measures each hand as
    its offset from the HMD in the HMD-yaw frame and takes the delta of *that*: an operator who
    turns his body carries his hands with him instead of sweeping them sideways. The world
    stream measured on 2026-09-07 drifted 15 deg of head yaw (45 deg peak), which put both raw
    hand deltas 0.21-0.27 m into +y and the robot's right hand inside 12 cm of its own midline
    on 64 % of frames -- the one self-collision pair the IK ever reported.
    """

    def __init__(
        self, delta_scale: float = 1.0, waist_yaw: bool = True, body_relative: bool = True
    ) -> None:
        if not float(delta_scale) > 0.0:
            raise ValueError("delta_scale must be > 0")
        self.delta_scale = float(delta_scale)
        self.waist_yaw = bool(waist_yaw)
        self.body_relative = bool(body_relative)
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

    def calibrate(self, operator: UpperBodyTargets, robot: UpperBodyTargets) -> None:
        self._operator = operator
        self._robot = robot
        self.head_yaw_rad = 0.0 if operator.head is None else _yaw_rad(operator.head.wxyz)
        self._zero_body = (
            _body_frames(operator) if self.body_relative and operator.head is not None else None
        )

    def map(self, operator: UpperBodyTargets) -> UpperBodyTargets:
        if self._operator is None or self._robot is None:
            raise RuntimeError("calibrate() before map()")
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
        if self.waist_yaw and operator.head is not None:
            turn = _yaw_rad(operator.head.wxyz) - self.head_yaw_rad
            torso = Pose(torso.position, multiply_wxyz(_yaw_wxyz(turn), torso.wxyz))
        return UpperBodyTargets(left=hands["left"], right=hands["right"], torso=torso)

    def _map_body(self, operator: UpperBodyTargets) -> UpperBodyTargets:
        now = _body_frames(operator)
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
        torso = self._robot.torso if self._robot.torso is not None else self._robot.head
        if self.waist_yaw:
            # The hands are body-relative, so the operator's own turn has to be added back --
            # about the robot's vertical axis through the pelvis origin, which is the origin
            # of the frame these targets are already in, so the position just rotates.
            spin = _yaw_wxyz(_yaw_rad(operator.head.wxyz) - self.head_yaw_rad)
            turn = _matrix(spin)
            hands = {
                name: Pose(turn @ pose.position, multiply_wxyz(spin, pose.wxyz))
                for name, pose in hands.items()
            }
            torso = Pose(torso.position, multiply_wxyz(spin, torso.wxyz))
        return UpperBodyTargets(left=hands["left"], right=hands["right"], torso=torso)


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
