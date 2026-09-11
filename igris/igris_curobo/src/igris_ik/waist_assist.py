"""Reach-dependent waist assistance for bimanual hand targets.

Where PyRoki solved the arms first and then re-solved with the waist unlocked, cuRobo runs a
single solve: the waist bias lives entirely in the rest posture handed to
:meth:`HandIK._solve_active` -- a yaw rest target that follows the hands with a weight far
above the arms', and a pitch rest target pinned to the seed until the reach ratio enters the
activation band. Waist roll, the legs and the neck are not in the active set at all, so they
follow the seed bit for bit.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Literal, Sequence

import numpy as np

from igris_ik._rigid import quaternion_multiply, rotate_vector, slerp_wxyz
from igris_ik.configuration import RobotConfiguration
from igris_ik.geometry import HandPoses, Pose
from igris_ik.hand_ik import HandIK, HandIKConfig
from igris_ik.ik import _configuration, _orientation_error
from igris_ik.result import SolveResult, WaistAssistDiagnostics
from igris_ik.workspace import FixedWaistWorkspace


_PALM_NORMAL_LOCAL = np.asarray([1.0, 0.0, 0.0], dtype=np.float64)


@dataclass(frozen=True)
class PalmFacingTargetResult:
    targets: HandPoses
    applied_weight: float
    separation_m: float
    max_angle_error_rad: float
    finger_alignment_error_rad: float


def _rotation_between(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    source_unit = source / np.linalg.norm(source)
    target_unit = target / np.linalg.norm(target)
    dot = float(np.clip(source_unit @ target_unit, -1.0, 1.0))
    if dot > 1.0 - 1e-12:
        return np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    if dot < -1.0 + 1e-12:
        basis = np.zeros(3, dtype=np.float64)
        basis[int(np.argmin(np.abs(source_unit)))] = 1.0
        axis = np.cross(source_unit, basis)
        axis /= np.linalg.norm(axis)
        return np.asarray([0.0, *axis], dtype=np.float64)
    cross = np.cross(source_unit, target_unit)
    quaternion = np.asarray([1.0 + dot, *cross], dtype=np.float64)
    return quaternion / np.linalg.norm(quaternion)


def _palm_angle_error(targets: HandPoses) -> float:
    direction = targets.right.position - targets.left.position
    separation = float(np.linalg.norm(direction))
    if separation < 1e-12:
        return math.pi
    direction /= separation
    left_normal = rotate_vector(targets.left.wxyz, _PALM_NORMAL_LOCAL)
    right_normal = rotate_vector(targets.right.wxyz, _PALM_NORMAL_LOCAL)
    return max(
        math.acos(float(np.clip(left_normal @ direction, -1.0, 1.0))),
        math.acos(float(np.clip(right_normal @ -direction, -1.0, 1.0))),
    )


def _finger_alignment_error(targets: HandPoses) -> float:
    left_fingers = rotate_vector(targets.left.wxyz, [0.0, 0.0, 1.0])
    right_fingers = rotate_vector(targets.right.wxyz, [0.0, 0.0, 1.0])
    return math.acos(float(np.clip(left_fingers @ right_fingers, -1.0, 1.0)))


def apply_palm_facing(
    targets: HandPoses,
    *,
    weight: float,
    min_separation_m: float,
) -> PalmFacingTargetResult:
    """Blend wrist targets toward mutually facing local ``+X`` palm normals."""

    if not isinstance(targets, HandPoses):
        raise ValueError("targets must be a HandPoses value")
    blend = float(weight)
    minimum = float(min_separation_m)
    if not math.isfinite(blend) or not 0.0 <= blend <= 1.0:
        raise ValueError("weight must be finite and in [0, 1]")
    if not math.isfinite(minimum) or minimum <= 0.0:
        raise ValueError("min_separation_m must be finite and positive")
    offset = targets.right.position - targets.left.position
    separation = float(np.linalg.norm(offset))
    if blend == 0.0 or separation < minimum:
        return PalmFacingTargetResult(
            targets=targets,
            applied_weight=0.0,
            separation_m=separation,
            max_angle_error_rad=_palm_angle_error(targets),
            finger_alignment_error_rad=_finger_alignment_error(targets),
        )

    direction = offset / separation

    def swing(pose: Pose, desired_normal: np.ndarray) -> Pose:
        current_normal = rotate_vector(pose.wxyz, _PALM_NORMAL_LOCAL)
        correction = _rotation_between(current_normal, desired_normal)
        return Pose(pose.position, quaternion_multiply(correction, pose.wxyz))

    left_swing = swing(targets.left, direction)
    right_swing = swing(targets.right, -direction)
    left_fingers = rotate_vector(left_swing.wxyz, [0.0, 0.0, 1.0])
    right_fingers = rotate_vector(right_swing.wxyz, [0.0, 0.0, 1.0])
    common_fingers = left_fingers + right_fingers
    common_fingers -= direction * float(common_fingers @ direction)
    if np.linalg.norm(common_fingers) < 1e-9:
        common_fingers = np.asarray([0.0, 0.0, -1.0], dtype=np.float64)
        common_fingers -= direction * float(common_fingers @ direction)
    if np.linalg.norm(common_fingers) < 1e-9:
        common_fingers = np.asarray([1.0, 0.0, 0.0], dtype=np.float64)
        common_fingers -= direction * float(common_fingers @ direction)
    common_fingers /= np.linalg.norm(common_fingers)

    def twist(pose: Pose, desired_normal: np.ndarray) -> Pose:
        current_fingers = rotate_vector(pose.wxyz, [0.0, 0.0, 1.0])
        angle = math.atan2(
            float(desired_normal @ np.cross(current_fingers, common_fingers)),
            float(np.clip(current_fingers @ common_fingers, -1.0, 1.0)),
        )
        half = angle / 2.0
        correction = np.asarray(
            [math.cos(half), *(desired_normal * math.sin(half))],
            dtype=np.float64,
        )
        return Pose(pose.position, quaternion_multiply(correction, pose.wxyz))

    left_facing = twist(left_swing, direction)
    right_facing = twist(right_swing, -direction)

    adjusted = HandPoses(
        left=Pose(
            targets.left.position,
            slerp_wxyz(targets.left.wxyz, left_facing.wxyz, blend),
        ),
        right=Pose(
            targets.right.position,
            slerp_wxyz(targets.right.wxyz, right_facing.wxyz, blend),
        ),
    )
    return PalmFacingTargetResult(
        targets=adjusted,
        applied_weight=blend,
        separation_m=separation,
        max_angle_error_rad=_palm_angle_error(adjusted),
        finger_alignment_error_rad=_finger_alignment_error(adjusted),
    )


@dataclass(frozen=True)
class WaistAssistConfig(HandIKConfig):
    """Policy and rest weights for waist-assisted bimanual IK."""

    joint_set: Literal["arms", "wrists", "arms_waist_yaw", "arms_waist_yaw_pitch"] = "arms_waist_yaw"
    pitch_activation_start: float = 0.75
    pitch_activation_full: float = 0.90
    yaw_follow_gain: float = 0.35
    yaw_rest_weight: float = 1.0
    # Re-measured at the shipped solver (HandIKConfig.rest_weight 1.0, lbfgs_ik.yml local),
    # 40 consecutive solves per point: 20.0 (the PyRoki default) drifts the seed pitch 0.0068 rad
    # below the activation band, past the 0.005 rad the policy promises; 50.0 holds it at 0.0027.
    # The earlier upper bound ("above ~80 the band stops recruiting pitch") no longer reproduces --
    # 80.0 measures 0.0017 below the band and a full 0.95 assistance at 0.88 reach -- so 50.0 now
    # stands on the lower bound alone, which test_pitch_waits_until_arm_reach_band re-validates.
    # Full activation blends to pitch_rest_weight_active regardless, so only the gate sharpens.
    pitch_rest_weight_locked: float = 50.0
    pitch_rest_weight_active: float = 0.05
    palm_facing_min_separation_m: float = 0.12
    shoulder_roll_rest_weight: float = 0.5
    enable_waist_pitch: bool = False

    def __post_init__(self) -> None:
        if self.enable_waist_pitch:
            object.__setattr__(self, "joint_set", "arms_waist_yaw_pitch")
        super().__post_init__()

    def pitch_assistance(self, reach_ratio: float) -> float:
        """Return a smooth pitch blend in ``[0, 1]`` for a reach ratio."""

        if not self.enable_waist_pitch:
            return 0.0

        span = self.pitch_activation_full - self.pitch_activation_start
        if span <= 0.0:
            raise ValueError("pitch activation start must be below full")
        normalized = min(
            1.0,
            max(0.0, (float(reach_ratio) - self.pitch_activation_start) / span),
        )
        return normalized * normalized * (3.0 - 2.0 * normalized)


class WaistAssistedBimanualIK(HandIK):
    """Solve both hands with reach-dependent waist yaw/pitch assistance."""

    def __init__(self, config: WaistAssistConfig = WaistAssistConfig()) -> None:
        if not isinstance(config, WaistAssistConfig):
            raise ValueError("config must be a WaistAssistConfig")
        super().__init__(config)
        self.config = config
        self.workspace = FixedWaistWorkspace.igris_default()
        names = self.joint_map.active_names
        self._yaw_index = names.index("waist_yaw")
        # Membership, not the policy flag: with joint_set="arms_waist_yaw_pitch" and the
        # assist disabled the pitch is still a solved joint, and only the locked rest
        # weight below keeps it on the seed.
        self._pitch_index = names.index("waist_pitch") if "waist_pitch" in names else None
        # Every active joint is a waist or an arm joint, so the arm weight covers the rest.
        arm_weight = config.null_space_weight["arm"]
        self._base_weights = [
            config.shoulder_roll_rest_weight
            if name in ("l_shoulder_roll", "r_shoulder_roll")
            else arm_weight
            for name in names
        ]
        self._base_weights[self._yaw_index] = config.yaw_rest_weight

    def warmup(self, q_sdk: RobotConfiguration | Sequence[float]) -> None:
        """Compile both solvers' CUDA graphs and pin their rest-posture target."""
        with self._lock:
            configuration = _configuration(q_sdk)
            hands = self.forward(configuration)
            self.reset()
            self.solve(configuration, hands)   # global
            self.solve(configuration, hands)   # local
            self.reset()

    def _reach_ratio(self, targets: HandPoses) -> float:
        ratios = []
        for side, target in (("left", targets.left), ("right", targets.right)):
            arm = self.workspace.sides[side]
            ratios.append(
                float(np.linalg.norm(target.position - arm.shoulder_xyz_m))
                / arm.max_radius_m
            )
        return max(ratios)

    def _yaw_reference(
        self, configuration: RobotConfiguration, targets: HandPoses
    ) -> float:
        current = self.forward_upper_body(configuration)
        deltas = []
        for source, target in (
            (current.left, targets.left),
            (current.right, targets.right),
        ):
            source_xy = source.position[:2] - current.torso.position[:2]
            target_xy = target.position[:2] - current.torso.position[:2]
            delta = math.atan2(target_xy[1], target_xy[0]) - math.atan2(
                source_xy[1], source_xy[0]
            )
            deltas.append(math.atan2(math.sin(delta), math.cos(delta)))
        # The IGRIS waist-yaw joint is positive in the opposite direction to
        # the pelvis-frame XY polar angle used above.
        return float(configuration.q_sdk[0] - self.config.yaw_follow_gain * np.mean(deltas))

    def _rest_bias(
        self,
        configuration: RobotConfiguration,
        targets: HandPoses,
        pitch_assistance: float,
    ) -> tuple[np.ndarray, list[float]]:
        """The default posture, with the waist entries aimed where the assist wants them."""
        rest = self._rest_target.copy()
        weights = list(self._base_weights)
        rest[self._yaw_index] = self._yaw_reference(configuration, targets)
        if self._pitch_index is not None:
            rest[self._pitch_index] = configuration.q_sdk[2]
            weights[self._pitch_index] = (
                self.config.pitch_rest_weight_locked * (1.0 - pitch_assistance)
                + self.config.pitch_rest_weight_active * pitch_assistance
            )
        return rest, weights

    def solve(
        self,
        q_sdk: RobotConfiguration | Sequence[float],
        targets: HandPoses,
        *,
        palm_facing_weight: float = 0.0,
    ) -> SolveResult:
        if not isinstance(targets, HandPoses):
            raise ValueError("targets must be a HandPoses value")
        requested_palm_weight = float(palm_facing_weight)
        if not math.isfinite(requested_palm_weight) or not 0.0 <= requested_palm_weight <= 1.0:
            raise ValueError("palm_facing_weight must be finite and in [0, 1]")
        with self._lock:
            started = time.perf_counter()
            configuration = _configuration(q_sdk)
            palm_targets = apply_palm_facing(
                targets,
                weight=requested_palm_weight,
                min_separation_m=self.config.palm_facing_min_separation_m,
            )
            effective_targets = palm_targets.targets
            reach_ratio = self._reach_ratio(effective_targets)
            pitch_assistance = self.config.pitch_assistance(reach_ratio)
            rest, weights = self._rest_bias(
                configuration, effective_targets, pitch_assistance
            )
            q_active, collision_free, used_global = self._solve_active(
                configuration,
                effective_targets.left,
                effective_targets.right,
                rest_active=rest,
                rest_dof_weights=weights,
            )
            q_out = self.joint_map.active_to_sdk(q_active, configuration.q_sdk)

            poses = self.model.forward_full(q_out)
            actual = HandPoses(
                left=Pose(*poses["l_hand_root"]), right=Pose(*poses["r_hand_root"])
            )
            left_p = float(np.linalg.norm(actual.left.position - effective_targets.left.position))
            right_p = float(np.linalg.norm(actual.right.position - effective_targets.right.position))
            left_o = _orientation_error(actual.left.wxyz, effective_targets.left.wxyz)
            right_o = _orientation_error(actual.right.wxyz, effective_targets.right.wxyz)

            reasons: list[str] = []
            if self._check_position and max(left_p, right_p) > self.config.max_hand_position_error_m:
                reasons.append("hand_position_residual")
            if (
                self._check_orientation
                and max(left_o, right_o) > self.config.max_hand_orientation_error_rad
            ):
                reasons.append("hand_orientation_residual")
            if not collision_free:
                reasons.append("self_collision")
            self._local_failures = 0 if not reasons or used_global else self._local_failures + 1

            diagnostics = WaistAssistDiagnostics(
                solve_time_s=time.perf_counter() - started,
                left_position_error_m=left_p, right_position_error_m=right_p,
                left_orientation_error_rad=left_o, right_orientation_error_rad=right_o,
                used_global=used_global,
                max_reach_ratio=reach_ratio,
                pitch_assistance=pitch_assistance,
                waist_yaw_rad=float(q_out[0]),
                waist_pitch_rad=float(q_out[2]),
                palm_facing_weight=palm_targets.applied_weight,
                palm_angle_error_rad=_palm_angle_error(actual),
                finger_alignment_error_rad=_finger_alignment_error(actual),
                hand_separation_m=float(
                    np.linalg.norm(actual.right.position - actual.left.position)
                ),
            )
            return SolveResult(
                configuration=RobotConfiguration.from_sdk(q_out), success=not reasons,
                collision_free=collision_free, reasons=tuple(reasons), diagnostics=diagnostics,
            )
