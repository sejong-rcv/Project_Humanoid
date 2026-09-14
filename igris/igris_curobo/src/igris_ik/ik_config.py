"""Immutable solver configuration for the cuRobo upper-body IK."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from types import MappingProxyType
from typing import Literal, Mapping

from igris_ik.constants import DEFAULT_SELF_COLLISION_BUFFER_M

WAIST_JOINTS = ("waist_yaw", "waist_roll", "waist_pitch")


def _frozen(mapping: Mapping) -> Mapping:
    return MappingProxyType(dict(mapping))


@dataclass(frozen=True)
class IKConfig:
    """Owned, read-only tuning of the IGRIS-C upper-body IK stack."""

    waist_mode: Literal["ik", "fixed"] = "ik"
    base_link: Literal["base_link", "torso"] = "base_link"
    # "fixed" locks neck_yaw/neck_pitch at the package default pose, so the head rides rigidly
    # on the torso and an HMD rotation has to come out of the three waist axes.
    neck_mode: Literal["ik", "fixed"] = "fixed"
    # Which link the third keypoint (the HMD) drives. "torso" is the link right above the
    # waist, and only its orientation is asked for -- a human torso is not the robot's length,
    # so its position is never a goal. "head" is the older behaviour and is what neck_mode="ik"
    # needs, since a free neck lets the head turn without the torso.
    third_keypoint: Literal["head", "torso"] = "torso"
    # the packaged URDF's own limits less a 2 deg margin (yaw +-90, pitch -50..+16.5, roll +-18).
    # The earlier narrow set (yaw +-45) saturated waist yaw at 0.77 rad on a 1.0 rad torso turn and
    # paid for it with 6.8 mm of hand error and 0.475 rad of arm wind-up; at +-88 the same turn
    # reaches 0.99 rad with 0.085 rad of arm wind-up, and a sim WALK_LOW +-1.0 rad yaw sweep held
    # balance and tracking.
    waist_limits_deg: Mapping[str, tuple[float, float]] = field(
        default_factory=lambda: _frozen(
            {"waist_yaw": (-88.0, 88.0), "waist_pitch": (-48.0, 14.5), "waist_roll": (-16.0, 16.0)}
        )
    )
    # arm 0.15 biased the hands ~5 mm off target in steady state (34.5% -> 1.5% failures at 0.08);
    # 0.05 and below let waist yaw bleed into a head-only look and break solve-to-solve continuity.
    # None resolves per neck_mode in __post_init__ (waist pitch/roll 1.0 for "ik", 0.2 for "fixed").
    null_space_weight: Mapping[str, float] | None = None
    elbow_position_weight: float = 0.0  # optional body observation task; zero keeps the legacy model
    elbow_out_weight: float = 0.0  # robot posture preference when no human elbow observations exist
    elbow_out_offset_m: float = 0.06  # preferred elbow distance outward from its shoulder
    rest_weight: float = 5.0  # 10.0 biased hands ~7 mm off target; 3.0 broke solve-to-solve continuity
    hand_axes_weight: tuple[float, float, float, float, float, float] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    # None resolves per third_keypoint/neck_mode in __post_init__; (x, y, z, roll, pitch, yaw).
    head_axes_weight: tuple[float, float, float, float, float, float] | None = None
    # None resolves per third_keypoint in __post_init__: orientation-only in "torso" mode,
    # the torso_yaw_weight hint in "head" mode.
    torso_axes_weight: tuple[float, float, float, float, float, float] | None = None
    # Yaw-only HMD acceptance; pitch/roll costs can still prefer an upright torso.
    torso_yaw_only: bool = False
    torso_yaw_weight: float = 0.0   # "head" mode only: UpperBodyTargets.torso_yaw hint weight
    max_hand_position_error_m: float = 0.008
    max_hand_orientation_error_rad: float = 0.08
    max_head_orientation_error_rad: float = 0.087
    control_dt_s: float = 1.0 / 90.0
    velocity_limit_rad_s: Mapping[str, float] = field(
        default_factory=lambda: _frozen({"arm": 4.0, "waist": 1.5, "neck": 3.0})
    )
    global_num_seeds: int = 32
    local_num_iters: int | None = 100  # p95 8.4 ms at 90 Hz; cuRobo default 200 measures 13.7 ms
    local_acceleration_weight: float = 0.01
    local_joint_limit_weight: float = 10000.0
    recovery_after_frames: int = 5
    self_collision_check: bool = True
    self_collision_buffer_m: float = DEFAULT_SELF_COLLISION_BUFFER_M
    self_collision_cost_margin_m: float = 0.0  # extra pair clearance for optimizer cost only
    scene_model: str | dict | None = None
    device: str = "cuda:0"

    def __post_init__(self) -> None:
        if self.base_link not in ("base_link", "torso"):
            raise ValueError("base_link must be base_link or torso")
        if self.base_link == "torso" and (self.waist_mode != "fixed" or self.neck_mode != "fixed"):
            raise ValueError("torso-root IK requires fixed waist and neck")
        if not math.isfinite(self.local_acceleration_weight) or self.local_acceleration_weight < 0:
            raise ValueError("local_acceleration_weight must be finite and non-negative")
        if not math.isfinite(self.local_joint_limit_weight) or self.local_joint_limit_weight <= 0:
            raise ValueError("local_joint_limit_weight must be finite and positive")
        if not math.isfinite(self.self_collision_cost_margin_m) or self.self_collision_cost_margin_m < 0:
            raise ValueError("self_collision_cost_margin_m must be finite and non-negative")
        if not math.isfinite(self.elbow_position_weight) or self.elbow_position_weight < 0:
            raise ValueError("elbow_position_weight must be finite and non-negative")
        for name in ("elbow_out_weight", "elbow_out_offset_m"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.waist_mode not in ("ik", "fixed"):
            raise ValueError("waist_mode must be 'ik' or 'fixed'")
        if self.neck_mode not in ("ik", "fixed"):
            raise ValueError("neck_mode must be 'ik' or 'fixed'")
        if self.third_keypoint not in ("head", "torso"):
            raise ValueError("third_keypoint must be 'head' or 'torso'")
        if type(self.torso_yaw_only) is not bool or (self.torso_yaw_only and self.third_keypoint != "torso"):
            raise ValueError("torso_yaw_only requires a boolean and third_keypoint='torso'")
        neck_fixed = self.neck_mode == "fixed"
        if self.third_keypoint == "torso" and not neck_fixed:
            # A free neck moves the head independently of the torso, so an HMD orientation
            # cannot stand in for both: pick which link it drives.
            raise ValueError("third_keypoint='torso' requires neck_mode='fixed' (use 'head' with a neck IK)")
        torso_third = self.third_keypoint == "torso"
        if self.head_axes_weight is None:
            # In "torso" mode the head carries no goal at all. Otherwise: a locked neck makes
            # the head goal the torso goal, so roll counts too; with the neck free only the
            # head forward axis (yaw/pitch) is worth asking for.
            object.__setattr__(
                self,
                "head_axes_weight",
                (0.0,) * 6
                if torso_third
                else (0.0, 0.0, 0.0, 1.0, 1.0, 1.0) if neck_fixed else (0.0, 0.0, 0.0, 0.0, 1.0, 1.0),
            )
        if self.torso_axes_weight is None:
            object.__setattr__(
                self,
                "torso_axes_weight",
                (0.0, 0.0, 0.0, 1.0, 1.0, 1.0)
                if torso_third
                else (0.0, 0.0, 0.0, 0.0, 0.0, float(self.torso_yaw_weight)),
            )
        if self.null_space_weight is None:
            # Waist pitch/roll at 1.0 fight the head goal once the neck cannot absorb it, and
            # the fight shows up as head orientation residual; 0.2 keeps them damped but honest.
            waist_pr = 0.2 if neck_fixed else 1.0
            object.__setattr__(
                self,
                "null_space_weight",
                {"waist_yaw": 0.1, "waist_pitch": waist_pr, "waist_roll": waist_pr,
                 "arm": 0.08, "neck": 0.05},
            )
        object.__setattr__(self, "waist_limits_deg", _frozen(self.waist_limits_deg))
        object.__setattr__(self, "null_space_weight", _frozen(self.null_space_weight))
        object.__setattr__(self, "velocity_limit_rad_s", _frozen(self.velocity_limit_rad_s))
        if set(self.waist_limits_deg) != set(WAIST_JOINTS):
            raise ValueError(f"waist_limits_deg must have keys {WAIST_JOINTS}")
        for name, (lower, upper) in self.waist_limits_deg.items():
            if not (math.isfinite(lower) and math.isfinite(upper) and lower < upper):
                raise ValueError(f"waist limit for {name} must satisfy lower < upper")
        for key in ("waist_yaw", "waist_pitch", "waist_roll", "arm", "neck"):
            if key not in self.null_space_weight or self.null_space_weight[key] < 0.0:
                raise ValueError(f"null_space_weight[{key}] must be >= 0")
        for key in ("arm", "waist", "neck"):
            if key not in self.velocity_limit_rad_s or self.velocity_limit_rad_s[key] <= 0.0:
                raise ValueError(f"velocity_limit_rad_s[{key}] must be > 0")
        for name in ("hand_axes_weight", "head_axes_weight", "torso_axes_weight"):
            weights = getattr(self, name)
            if len(weights) != 6 or any(w < 0.0 for w in weights):
                raise ValueError(f"{name} must be 6 non-negative values")
        if not (math.isfinite(self.control_dt_s) and self.control_dt_s > 0.0):
            raise ValueError("control_dt_s must be > 0")
        if self.global_num_seeds < 1 or self.recovery_after_frames < 0:
            raise ValueError("global_num_seeds >= 1 and recovery_after_frames >= 0 required")
        if self.torso_yaw_weight < 0.0 or self.self_collision_buffer_m < 0.0:
            raise ValueError("weights and buffers must be >= 0")
        if not (self.rest_weight > 0.0):
            # 0 would leave cuRobo's cspace target term switched off, so the rest-posture pin
            # applied in ik.py would silently do nothing and the redundant upper body would
            # pick an arbitrary waist/neck split from solve to solve.
            raise ValueError("rest_weight must be > 0: the rest-posture pin needs a positive weight")
