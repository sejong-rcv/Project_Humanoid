"""Manufacturer-provided IG17 limits and stiff real gains.

The values in this module are copied from the deployed controller profile
(``position_min``/``position_max`` and ``kp_stiff_real``/``kd_stiff_real``).
Keeping them in the SDK-neutral package makes the command path deterministic
and avoids requiring the controller's YAML tree at runtime.
"""

from __future__ import annotations

from types import MappingProxyType

from ..core.joints import JOINT_COUNT, SDK_JOINT_NAMES, URDF_JOINT_NAMES


MANUFACTURER_KP = (
    100.0, 100.0, 100.0,
    500.0, 200.0, 50.0, 500.0, 300.0, 300.0,
    500.0, 200.0, 50.0, 500.0, 300.0, 300.0,
    50.0, 50.0, 50.0, 50.0, 15.0, 15.0, 15.0,
    50.0, 50.0, 50.0, 50.0, 15.0, 15.0, 15.0,
    5.0, 10.0,
)

MANUFACTURER_KD = (
    14.0, 18.0, 18.0,
    15.0, 17.0, 2.5, 6.5, 2.5, 2.5,
    15.0, 17.0, 2.5, 6.5, 2.5, 2.5,
    2.5, 6.0, 1.5, 3.0, 0.1, 0.1, 0.1,
    2.5, 6.0, 1.5, 3.0, 0.1, 0.1, 0.1,
    0.1, 0.1,
)


# Stable bimanual arm gains selected from the 2026-09-12 right-arm trial.
# These are an application preset layered on top of the manufacturer's
# profile; keep ``MANUFACTURER_KP``/``MANUFACTURER_KD`` unchanged so the
# deployed values remain available for comparison and diagnostics.  The
# wrist settings are the current bilateral wrist trial values: yaw/roll
# Kp=90, Kd=3 and pitch Kp=400, Kd=3.
STABLE_ARM_GAINS = MappingProxyType({
    "l_shoulder_pitch": MappingProxyType({"kp": 200.0, "kd": 5.0}),
    "l_shoulder_roll": MappingProxyType({"kp": 150.0, "kd": 5.0}),
    "l_shoulder_yaw": MappingProxyType({"kp": 150.0, "kd": 5.0}),
    "l_elbow_pitch": MappingProxyType({"kp": 250.0, "kd": 5.0}),
    "l_wrist_yaw": MappingProxyType({"kp": 90.0, "kd": 3.0}),
    "l_wrist_roll": MappingProxyType({"kp": 90.0, "kd": 3.0}),
    "l_wrist_pitch": MappingProxyType({"kp": 400.0, "kd": 3.0}),
    "r_shoulder_pitch": MappingProxyType({"kp": 200.0, "kd": 5.0}),
    "r_shoulder_roll": MappingProxyType({"kp": 150.0, "kd": 5.0}),
    "r_shoulder_yaw": MappingProxyType({"kp": 150.0, "kd": 5.0}),
    "r_elbow_pitch": MappingProxyType({"kp": 250.0, "kd": 5.0}),
    "r_wrist_yaw": MappingProxyType({"kp": 90.0, "kd": 3.0}),
    "r_wrist_roll": MappingProxyType({"kp": 90.0, "kd": 3.0}),
    "r_wrist_pitch": MappingProxyType({"kp": 400.0, "kd": 3.0}),
})

# The manufacturer default for both neck axes is Kp=200, Kd=3.  The 2026-09-13
# isolated four-direction trial also used this pair and observed no measurable
# settled oscillation.
STABLE_NECK_GAINS = MappingProxyType({
    "neck_yaw": MappingProxyType({"kp": 200.0, "kd": 3.0}),
    "neck_pitch": MappingProxyType({"kp": 200.0, "kd": 3.0}),
})

# Complete application preset for the checked-in default profiles.  All
# axes absent from this mapping come directly from MANUFACTURER_KP/KD.
STABLE_DEFAULT_GAINS = MappingProxyType({
    **STABLE_ARM_GAINS,
    **STABLE_NECK_GAINS,
})


# These are joint-space limits from the controller's deployed profile.  The
# LowCmd motor limits are intentionally kept separately below; PyRoki checks
# the joint-space values used by IK/VLA targets.
JOINT_POSITION_MIN = (
    -1.570, -0.310, -0.870,
    -2.000, -0.330, -1.570, 0.000, -0.700, -0.350,
    -2.000, -2.300, -1.570, 0.000, -0.700, -0.350,
    -3.141, -0.170, -1.570, -2.000, -1.570, -1.221, -0.650,
    -3.141, -3.140, -1.570, -2.000, -1.570, -0.870, -0.650,
    -1.221, -0.520,
)

JOINT_POSITION_MAX = (
    1.570, 0.310, 0.280,
    0.480, 2.300, 1.570, 2.280, 0.698, 0.349,
    0.480, 0.330, 1.570, 2.280, 0.698, 0.349,
    1.047, 3.140, 1.570, 0.000, 1.570, 0.870, 0.650,
    1.047, 0.170, 1.570, 0.000, 1.570, 1.221, 0.650,
    1.221, 0.520,
)

MOTOR_POSITION_MIN = (
    -1.570, -0.340, -0.340,
    -2.000, -0.330, -1.570, 0.000, -0.630, -0.617,
    -2.000, -2.300, -1.570, 0.000, -0.630, -0.617,
    -3.141, -0.170, -1.570, -2.000, -1.570, -0.980, -0.980,
    -3.141, -3.140, -1.570, -2.000, -1.570, -0.750, -0.750,
    -1.221, -0.520,
)

MOTOR_POSITION_MAX = (
    1.570, 0.870, 0.870,
    0.480, 2.300, 1.570, 2.280, 0.609, 0.523,
    0.480, 0.330, 1.570, 2.280, 0.609, 0.523,
    1.047, 3.140, 1.570, 0.000, 1.570, 0.750, 0.750,
    1.047, 0.170, 1.570, 0.000, 1.570, 0.980, 0.980,
    1.221, 0.520,
)


def _validate_profile() -> None:
    arrays = (
        MANUFACTURER_KP,
        MANUFACTURER_KD,
        JOINT_POSITION_MIN,
        JOINT_POSITION_MAX,
        MOTOR_POSITION_MIN,
        MOTOR_POSITION_MAX,
    )
    if any(len(values) != JOINT_COUNT for values in arrays):
        raise RuntimeError("IG17 manufacturer profile must contain 31 values")
    if any(lower >= upper for lower, upper in zip(JOINT_POSITION_MIN, JOINT_POSITION_MAX)):
        raise RuntimeError("invalid IG17 joint position limits")
    if any(lower >= upper for lower, upper in zip(MOTOR_POSITION_MIN, MOTOR_POSITION_MAX)):
        raise RuntimeError("invalid IG17 motor position limits")
    if any(value <= 0.0 for value in MANUFACTURER_KP + MANUFACTURER_KD):
        raise RuntimeError("IG17 manufacturer gains must be positive")


_validate_profile()

MANUFACTURER_GAIN_PROFILE = MappingProxyType(
    {
        "kp": MANUFACTURER_KP,
        "kd": MANUFACTURER_KD,
        "joint_names": URDF_JOINT_NAMES,
        "sdk_joint_names": SDK_JOINT_NAMES,
    }
)

# Keep the scalar controller limits available as one read-only profile for
# planners and diagnostics.  The motion path still selects the relevant
# joint-space or motor-space pair from ``kinematic_modes`` for each axis.
MANUFACTURER_LIMIT_PROFILE = MappingProxyType(
    {
        "joint_position_min": JOINT_POSITION_MIN,
        "joint_position_max": JOINT_POSITION_MAX,
        "motor_position_min": MOTOR_POSITION_MIN,
        "motor_position_max": MOTOR_POSITION_MAX,
        "joint_names": URDF_JOINT_NAMES,
        "sdk_joint_names": SDK_JOINT_NAMES,
    }
)


__all__ = [
    "JOINT_POSITION_MAX",
    "JOINT_POSITION_MIN",
    "MANUFACTURER_GAIN_PROFILE",
    "MANUFACTURER_LIMIT_PROFILE",
    "MANUFACTURER_KD",
    "MANUFACTURER_KP",
    "STABLE_ARM_GAINS",
    "STABLE_DEFAULT_GAINS",
    "STABLE_NECK_GAINS",
    "MOTOR_POSITION_MAX",
    "MOTOR_POSITION_MIN",
]
