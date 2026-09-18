"""Authoritative IGRIS-C 31-axis joint layout.

This module is intentionally transport- and solver-neutral.  Applications may
convert the immutable index tuples to NumPy arrays, but the axis order lives in
``igris_core`` so planners and executors cannot silently diverge.
"""

from __future__ import annotations

from types import MappingProxyType


JOINT_COUNT = 31
ALL_INDICES = tuple(range(JOINT_COUNT))

SDK_JOINT_NAMES = (
    "Waist_Yaw", "Waist_Roll", "Waist_Pitch",
    "Hip_Pitch_L", "Hip_Roll_L", "Hip_Yaw_L", "Knee_Pitch_L", "Ankle_Pitch_L", "Ankle_Roll_L",
    "Hip_Pitch_R", "Hip_Roll_R", "Hip_Yaw_R", "Knee_Pitch_R", "Ankle_Pitch_R", "Ankle_Roll_R",
    "Shoulder_Pitch_L", "Shoulder_Roll_L", "Shoulder_Yaw_L", "Elbow_Pitch_L",
    "Wrist_Yaw_L", "Wrist_Roll_L", "Wrist_Pitch_L",
    "Shoulder_Pitch_R", "Shoulder_Roll_R", "Shoulder_Yaw_R", "Elbow_Pitch_R",
    "Wrist_Yaw_R", "Wrist_Roll_R", "Wrist_Pitch_R", "Neck_Yaw", "Neck_Pitch",
)

URDF_JOINT_NAMES = (
    "waist_yaw", "waist_roll", "waist_pitch",
    "l_hip_pitch", "l_hip_roll", "l_hip_yaw", "l_knee_pitch", "l_ankle_pitch", "l_ankle_roll",
    "r_hip_pitch", "r_hip_roll", "r_hip_yaw", "r_knee_pitch", "r_ankle_pitch", "r_ankle_roll",
    "l_shoulder_pitch", "l_shoulder_roll", "l_shoulder_yaw", "l_elbow_pitch",
    "l_wrist_yaw", "l_wrist_roll", "l_wrist_pitch",
    "r_shoulder_pitch", "r_shoulder_roll", "r_shoulder_yaw", "r_elbow_pitch",
    "r_wrist_yaw", "r_wrist_roll", "r_wrist_pitch", "neck_yaw", "neck_pitch",
)

LEFT_ARM_INDICES = tuple(range(15, 22))
RIGHT_ARM_INDICES = tuple(range(22, 29))
ARM_INDICES = LEFT_ARM_INDICES + RIGHT_ARM_INDICES
WRIST_INDICES = (19, 20, 21, 26, 27, 28)
WAIST_INDICES = (0, 1, 2)
UPPER_BODY_INDICES = WAIST_INDICES + ARM_INDICES
UPPER_BODY_FIXED_INDICES = tuple(
    index for index in range(JOINT_COUNT) if index not in UPPER_BODY_INDICES
)
LOWER_BODY_INDICES = tuple(range(3, 15))
NECK_INDICES = (29, 30)
FIXED_WITH_ARMS_ACTIVE_INDICES = tuple(
    index for index in range(JOINT_COUNT) if index not in ARM_INDICES
)

JOINT_GROUPS = MappingProxyType({
    "all": ALL_INDICES,
    "left_arm": LEFT_ARM_INDICES,
    "right_arm": RIGHT_ARM_INDICES,
    "arms": ARM_INDICES,
    "wrists": WRIST_INDICES,
    "waist": WAIST_INDICES,
    "upper_body": UPPER_BODY_INDICES,
    "lower_body": LOWER_BODY_INDICES,
    "neck": NECK_INDICES,
})

# ``URDF_JOINT_NAMES`` is the canonical public spelling because PyRoki and the
# packaged URDF use it.  The longer left/right spelling remains accepted for
# callers of the first shoulder example, and SDK names are accepted for code
# that already works in manufacturer order.
JOINT_NAME_TO_INDEX = MappingProxyType(
    {
        **{name: index for index, name in enumerate(URDF_JOINT_NAMES)},
        **{name: index for index, name in enumerate(SDK_JOINT_NAMES)},
        **{
            name.replace("l_", "left_", 1): index
            for index, name in enumerate(URDF_JOINT_NAMES)
            if name.startswith("l_")
        },
        **{
            name.replace("r_", "right_", 1): index
            for index, name in enumerate(URDF_JOINT_NAMES)
            if name.startswith("r_")
        },
    }
)


def joint_indices(group: str) -> tuple[int, ...]:
    """Return the immutable SDK-order indices for a named control group."""

    if not isinstance(group, str):
        raise TypeError("joint group must be a string")
    try:
        return JOINT_GROUPS[group]
    except KeyError as exc:
        raise ValueError(f"unknown joint group: {group!r}") from exc


def joint_index(name: str) -> int:
    """Return an SDK-order index for a canonical or compatibility name."""

    if not isinstance(name, str):
        raise TypeError("joint name must be a string")
    try:
        return JOINT_NAME_TO_INDEX[name]
    except KeyError as exc:
        raise ValueError(f"unknown joint: {name!r}") from exc


if len(SDK_JOINT_NAMES) != JOINT_COUNT or len(URDF_JOINT_NAMES) != JOINT_COUNT:
    raise RuntimeError("IGRIS-C joint layout must contain exactly 31 axes")
if len(set(SDK_JOINT_NAMES)) != JOINT_COUNT or len(set(URDF_JOINT_NAMES)) != JOINT_COUNT:
    raise RuntimeError("IGRIS-C joint names must be unique")


__all__ = [
    "ARM_INDICES",
    "ALL_INDICES",
    "FIXED_WITH_ARMS_ACTIVE_INDICES",
    "JOINT_COUNT",
    "JOINT_GROUPS",
    "JOINT_NAME_TO_INDEX",
    "LEFT_ARM_INDICES",
    "LOWER_BODY_INDICES",
    "NECK_INDICES",
    "RIGHT_ARM_INDICES",
    "SDK_JOINT_NAMES",
    "UPPER_BODY_FIXED_INDICES",
    "UPPER_BODY_INDICES",
    "URDF_JOINT_NAMES",
    "WAIST_INDICES",
    "WRIST_INDICES",
    "joint_indices",
    "joint_index",
]
