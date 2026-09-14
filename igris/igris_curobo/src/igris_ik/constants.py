"""Authoritative IGRIS-C body-joint names and SDK index groups."""

from __future__ import annotations

import numpy as np

# Added to each collision sphere: two links have a combined 5 mm sphere clearance.
# This is a runtime policy, not a guarantee of CAD/physical surface clearance.
DEFAULT_SELF_COLLISION_BUFFER_M = 0.0025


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

LEFT_ARM_SDK_INDICES = np.arange(15, 22, dtype=np.int32)
RIGHT_ARM_SDK_INDICES = np.arange(22, 29, dtype=np.int32)
ARM_SDK_INDICES = np.arange(15, 29, dtype=np.int32)
WRIST_SDK_INDICES = np.asarray([19, 20, 21, 26, 27, 28], dtype=np.int32)
WAIST_SDK_INDICES = np.arange(0, 3, dtype=np.int32)
UPPER_BODY_SDK_INDICES = np.concatenate((WAIST_SDK_INDICES, ARM_SDK_INDICES))
UPPER_BODY_FIXED_SDK_INDICES = np.asarray(
    [index for index in range(31) if index not in set(UPPER_BODY_SDK_INDICES)],
    dtype=np.int32,
)
FIXED_SDK_INDICES = np.asarray(
    [index for index in range(31) if index not in set(ARM_SDK_INDICES)],
    dtype=np.int32,
)
for _indices in (
    LEFT_ARM_SDK_INDICES,
    RIGHT_ARM_SDK_INDICES,
    ARM_SDK_INDICES,
    WRIST_SDK_INDICES,
    WAIST_SDK_INDICES,
    UPPER_BODY_SDK_INDICES,
    UPPER_BODY_FIXED_SDK_INDICES,
    FIXED_SDK_INDICES,
):
    _indices.setflags(write=False)
