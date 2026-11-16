"""Application-level hand control built on :mod:`igris_core.hand`.

``DynamixelHand`` is intentionally a raw bus wrapper.  ``HandController`` is
the small semantic layer applications should use: it names the six joints,
accepts degrees for poses, and applies the safe configure/torque sequence.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
import math
from typing import Any

from .device import (
    DEFAULT_BAUD_RATE,
    DEFAULT_DEVICE,
    DynamixelHand,
    HandParameterError,
    HandRebootError,
    HandSafetyError,
    MAX_CURRENT_MA,
    TORQUE_ON_BY_GOAL_UPDATE,
)


DEFAULT_HAND_JOINTS = {
    "left_mcp": 4,
    "left_thumb_cmc": 5,
    "left_thumb_ip": 6,
    "right_mcp": 1,
    "right_thumb_cmc": 2,
    "right_thumb_ip": 3,
}

DEFAULT_MCP_JOINTS = ("left_mcp", "right_mcp")

# The RCV-hand URDF models each MCP directly at the Dynamixel horn.  Increasing
# raw motor counts follows +q on the left MCP and -q on the mirrored right MCP.
DEFAULT_MCP_URDF_JOINTS = {
    "left_mcp": "l_hand_dof_joint_mcp",
    "right_mcp": "r_hand_dof_joint_mcp",
}
DEFAULT_MCP_AXIS_SIGNS = {"left_mcp": 1, "right_mcp": -1}

# Igris-c no-load Mode-5 measurements from the 2026-09-15 repeatability run.
# Positive/negative refer to Goal Position - Present Position in raw counts.
DEFAULT_MCP_FREE_CURRENT_MA = {
    "left_mcp": {"positive": 17.842, "negative": 15.148, "hold": 4.769},
    "right_mcp": {"positive": 1.125, "negative": 13.333, "hold": 8.852},
}
DEFAULT_MCP_TORQUE_CONSTANT_NM_PER_A = 1.15

# Default bilateral palm-clamp planning case.  The arms provide the normal
# force; the MCP current remains an independent compliance/contact parameter.
DEFAULT_BOX_CLAMP_MASS_KG = 2.0
DEFAULT_BOX_CLAMP_FRICTION_COEFFICIENT = 0.5
DEFAULT_BOX_CLAMP_SAFETY_FACTOR = 2.0
TWO_KG_MCP_TRIAL_CURRENT_MA = 600

DEFAULT_HAND_POSE_DEG = {
    "left_mcp": 136.0,
    "left_thumb_cmc": 270.0,
    "left_thumb_ip": 260.0,
    "right_mcp": 60.0,
    "right_thumb_cmc": 310.0,
    "right_thumb_ip": 140.0,
}


def _validate_joint_map(joints: Mapping[str, int]) -> dict[str, int]:
    if not isinstance(joints, Mapping) or not joints:
        raise HandParameterError("joints must be a non-empty mapping")
    normalized: dict[str, int] = {}
    for name, motor_id in joints.items():
        if not isinstance(name, str) or not name.strip():
            raise HandParameterError("joint names must be non-empty strings")
        if type(motor_id) is not int or not 0 < motor_id <= 253:
            raise HandParameterError(
                f"motor ID for {name!r} must be an integer in [1, 253]"
            )
        if motor_id in normalized.values():
            raise HandParameterError("each motor ID may have only one joint name")
        normalized[name] = motor_id
    return normalized


@dataclass(frozen=True)
class HandConfig:
    """Semantic configuration for one six-joint hand bus."""

    device: str = DEFAULT_DEVICE
    baud_rate: int = DEFAULT_BAUD_RATE
    joints: Mapping[str, int] = field(
        default_factory=lambda: dict(DEFAULT_HAND_JOINTS)
    )
    operating_mode: int = 5
    current_limit_mA: int = 500
    goal_current_mA: int = 500
    counts_per_rev: int = 4096
    target_pose_deg: Mapping[str, float] = field(
        default_factory=lambda: dict(DEFAULT_HAND_POSE_DEG)
    )
    mcp_urdf_joints: Mapping[str, str] = field(
        default_factory=lambda: dict(DEFAULT_MCP_URDF_JOINTS)
    )
    mcp_axis_signs: Mapping[str, int] = field(
        default_factory=lambda: dict(DEFAULT_MCP_AXIS_SIGNS)
    )
    mcp_free_current_mA: Mapping[str, Mapping[str, float]] = field(
        default_factory=lambda: {
            name: dict(values) for name, values in DEFAULT_MCP_FREE_CURRENT_MA.items()
        }
    )
    mcp_torque_constant_Nm_per_A: float = DEFAULT_MCP_TORQUE_CONSTANT_NM_PER_A
    mcp_direction_deadband_counts: int = 2

    def __post_init__(self) -> None:
        joints = _validate_joint_map(self.joints)
        if not isinstance(self.device, str) or not self.device.strip():
            raise HandParameterError("device must be a non-empty string")
        if type(self.baud_rate) is not int or self.baud_rate <= 0:
            raise HandParameterError("baud_rate must be a positive integer")
        if type(self.counts_per_rev) is not int or self.counts_per_rev <= 0:
            raise HandParameterError("counts_per_rev must be a positive integer")
        if not isinstance(self.target_pose_deg, Mapping):
            raise HandParameterError("target_pose_deg must be a mapping")
        unknown = set(self.target_pose_deg) - set(joints)
        if unknown:
            raise HandParameterError(
                f"target pose contains unknown joints: {sorted(unknown)}"
            )
        for name, degrees in self.target_pose_deg.items():
            if type(degrees) not in (int, float) or not math.isfinite(float(degrees)):
                raise HandParameterError(
                    f"target pose value for {name!r} must be finite"
                )
        mcp_names = set(DEFAULT_MCP_JOINTS)
        if set(self.mcp_urdf_joints) != mcp_names:
            raise HandParameterError("mcp_urdf_joints must define both MCP joints")
        if any(
            not isinstance(value, str) or not value.strip()
            for value in self.mcp_urdf_joints.values()
        ):
            raise HandParameterError("MCP URDF joint names must be non-empty strings")
        if set(self.mcp_axis_signs) != mcp_names or any(
            sign not in (-1, 1) for sign in self.mcp_axis_signs.values()
        ):
            raise HandParameterError("MCP axis signs must be either -1 or 1")
        if set(self.mcp_free_current_mA) != mcp_names:
            raise HandParameterError("mcp_free_current_mA must define both MCP joints")
        free_current: dict[str, dict[str, float]] = {}
        for name, values in self.mcp_free_current_mA.items():
            if not isinstance(values, Mapping) or set(values) != {
                "positive",
                "negative",
                "hold",
            }:
                raise HandParameterError(
                    f"MCP free current for {name!r} must define positive, negative, hold"
                )
            free_current[name] = {}
            for direction, value in values.items():
                if type(value) not in (int, float) or not math.isfinite(float(value)):
                    raise HandParameterError("MCP free-current values must be finite")
                free_current[name][direction] = float(value)
        if (
            type(self.mcp_torque_constant_Nm_per_A) not in (int, float)
            or not math.isfinite(float(self.mcp_torque_constant_Nm_per_A))
            or self.mcp_torque_constant_Nm_per_A <= 0
        ):
            raise HandParameterError("MCP torque constant must be positive")
        if (
            type(self.mcp_direction_deadband_counts) is not int
            or self.mcp_direction_deadband_counts < 0
        ):
            raise HandParameterError("MCP direction deadband must be non-negative")
        object.__setattr__(self, "joints", joints)
        object.__setattr__(self, "target_pose_deg", dict(self.target_pose_deg))
        object.__setattr__(self, "mcp_urdf_joints", dict(self.mcp_urdf_joints))
        object.__setattr__(self, "mcp_axis_signs", dict(self.mcp_axis_signs))
        object.__setattr__(self, "mcp_free_current_mA", free_current)
        object.__setattr__(
            self,
            "mcp_torque_constant_Nm_per_A",
            float(self.mcp_torque_constant_Nm_per_A),
        )


class HandController:
    """Semantic V1 controller for the custom hand.

    The controller hides motor IDs and raw position counts from application
    code.  ``activate()`` performs the explicit safety-checked configure and
    pose sequence, placing the pose after Torque ON when the motor's Drive
    Mode requires it.  Recovery never enables torque by itself.
    """

    def __init__(
        self,
        config: HandConfig | None = None,
        *,
        bus: DynamixelHand | Any | None = None,
    ) -> None:
        self.config = HandConfig() if config is None else config
        if not isinstance(self.config, HandConfig):
            raise TypeError("config must be a HandConfig")
        self._bus = (
            bus
            if bus is not None
            else DynamixelHand(
                device=self.config.device,
                baud_rate=self.config.baud_rate,
                motor_ids=tuple(self.config.joints.values()),
            )
        )
        self._joint_to_id = dict(self.config.joints)
        self._id_to_joint = {
            motor_id: name for name, motor_id in self._joint_to_id.items()
        }
        self._last_mcp_goal_position: dict[str, int] = {}
        self._last_mcp_present_position: dict[str, int] = {}

    @classmethod
    def over_ssh(
        cls,
        config: HandConfig | None = None,
        **transport_kwargs: Any,
    ) -> "HandController":
        """Build a controller whose bus is the robot-PC SSH transport.

        The import stays local so importing the semantic controller does not
        start SSH or add any I/O side effects.
        """

        from .remote import SshHandTransport

        return cls(config=config, bus=SshHandTransport(**transport_kwargs))

    @property
    def is_open(self) -> bool:
        return bool(self._bus.is_open)

    @property
    def state(self) -> dict[str, Any]:
        return self.read_state()

    def __enter__(self) -> "HandController":
        self.connect()
        return self

    def __exit__(self, exc_type, exc, traceback) -> bool:
        self.close()
        return False

    def connect(self) -> None:
        self._bus.connect()

    def close(self) -> None:
        self._bus.close()

    def read_state(self) -> dict[str, Any]:
        raw = self._bus.state
        motors = raw.get("motors", {})
        joints: dict[str, dict[str, Any]] = {}
        for name, motor_id in self._joint_to_id.items():
            if motor_id not in motors:
                raise HandSafetyError(f"state is missing motor ID {motor_id}")
            joint = {"joint": name, **motors[motor_id]}
            if name in DEFAULT_MCP_JOINTS:
                joint.update(self._estimate_mcp_torque(name, joint))
            joints[name] = joint
        return {
            **raw,
            "joints": joints,
            "ready": not bool(raw.get("hardware_error_ids")),
        }

    def _estimate_mcp_torque(
        self,
        name: str,
        joint: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Estimate actuator torque about the corresponding RCV-hand URDF axis."""

        result: dict[str, Any] = {
            "urdf_joint": self.config.mcp_urdf_joints[name],
            "urdf_axis_sign": self.config.mcp_axis_signs[name],
            "torque_estimate_kind": "current_based_actuator_about_urdf_axis",
            "estimated_joint_torque_Nm": None,
        }
        required = ("goal_position", "present_position", "present_current_mA")
        if any(type(joint.get(key)) not in (int, float) for key in required):
            result["torque_estimate_unavailable_reason"] = "missing_telemetry"
            return result

        goal_position = int(joint["goal_position"])
        present_position = int(joint["present_position"])
        position_error = goal_position - present_position
        direction = self._mcp_motion_direction(name, goal_position, present_position)
        result["free_current_direction"] = direction
        result["position_error_counts"] = position_error
        if not joint.get("torque_enabled"):
            result["torque_estimate_unavailable_reason"] = "torque_off"
            return result

        free_current_mA = self.config.mcp_free_current_mA[name][direction]
        external_current_mA = float(joint["present_current_mA"]) - free_current_mA
        torque_Nm = (
            self.config.mcp_axis_signs[name]
            * self.config.mcp_torque_constant_Nm_per_A
            * external_current_mA
            / 1000.0
        )
        result.update(
            {
                "free_current_mA": free_current_mA,
                "load_current_mA": round(external_current_mA, 3),
                "estimated_joint_torque_Nm": round(torque_Nm, 6),
            }
        )
        return result

    def _mcp_motion_direction(
        self,
        name: str,
        goal_position: int,
        present_position: int,
    ) -> str:
        """Classify motion from consecutive state samples for bias selection."""

        previous_goal = self._last_mcp_goal_position.get(name)
        previous_present = self._last_mcp_present_position.get(name)
        self._last_mcp_goal_position[name] = goal_position
        self._last_mcp_present_position[name] = present_position
        deadband = self.config.mcp_direction_deadband_counts
        goal_delta = 0 if previous_goal is None else goal_position - previous_goal
        present_delta = (
            0 if previous_present is None else present_position - previous_present
        )
        delta = goal_delta if abs(goal_delta) > deadband else present_delta
        if delta > deadband:
            return "positive"
        if delta < -deadband:
            return "negative"
        return "hold"

    def friction_clamp_requirement(
        self,
        *,
        mass_kg: float = DEFAULT_BOX_CLAMP_MASS_KG,
        friction_coefficient: float = DEFAULT_BOX_CLAMP_FRICTION_COEFFICIENT,
        safety_factor: float = DEFAULT_BOX_CLAMP_SAFETY_FACTOR,
    ) -> dict[str, float]:
        """Return the normal force required at each side of a two-hand clamp."""

        values = (mass_kg, friction_coefficient, safety_factor)
        if any(
            type(value) not in (int, float)
            or not math.isfinite(float(value))
            or value <= 0
            for value in values
        ):
            raise HandParameterError(
                "clamp mass, friction, and safety must be positive"
            )
        required_vertical_force_N = float(mass_kg) * 9.80665 * float(safety_factor)
        normal_force_per_hand_N = required_vertical_force_N / (
            2.0 * float(friction_coefficient)
        )
        return {
            "required_vertical_force_N": round(required_vertical_force_N, 3),
            "required_normal_force_per_hand_N": round(normal_force_per_hand_N, 3),
        }

    def mcp_friction_clamp_budget(
        self,
        *,
        mass_kg: float = DEFAULT_BOX_CLAMP_MASS_KG,
        friction_coefficient: float = DEFAULT_BOX_CLAMP_FRICTION_COEFFICIENT,
        contact_moment_arm_m: float,
        safety_factor: float = DEFAULT_BOX_CLAMP_SAFETY_FACTOR,
        current_limit_mA: int = 100,
    ) -> dict[str, float | bool]:
        """Estimate a clamp budget when each MCP supplies the normal force.

        For a palm clamp driven by the robot arms, use
        :meth:`friction_clamp_requirement`; MCP torque is then only hand-state
        telemetry.  Here the contact moment arm is the perpendicular distance
        from the MCP axis to the box contact.
        """

        requirement = self.friction_clamp_requirement(
            mass_kg=mass_kg,
            friction_coefficient=friction_coefficient,
            safety_factor=safety_factor,
        )
        if (
            type(contact_moment_arm_m) not in (int, float)
            or not math.isfinite(float(contact_moment_arm_m))
            or contact_moment_arm_m <= 0
        ):
            raise HandParameterError("MCP contact moment arm must be positive")
        if (
            type(current_limit_mA) is not int
            or not 1 <= current_limit_mA <= MAX_CURRENT_MA
        ):
            raise HandParameterError(
                f"MCP budget current must be in [1, {MAX_CURRENT_MA}] mA"
            )

        normal_force_per_hand_N = (
            float(mass_kg)
            * 9.80665
            * float(safety_factor)
            / (2.0 * float(friction_coefficient))
        )
        required_torque_per_hand_Nm = (
            normal_force_per_hand_N * float(contact_moment_arm_m)
        )
        required_current_per_hand_mA = (
            required_torque_per_hand_Nm
            / self.config.mcp_torque_constant_Nm_per_A
            * 1000.0
        )
        available_torque_per_hand_Nm = (
            self.config.mcp_torque_constant_Nm_per_A * current_limit_mA / 1000.0
        )
        available_normal_force_per_hand_N = (
            available_torque_per_hand_Nm / float(contact_moment_arm_m)
        )
        maximum_supported_mass_kg = (
            2.0
            * float(friction_coefficient)
            * available_normal_force_per_hand_N
            / (9.80665 * float(safety_factor))
        )
        return {
            **requirement,
            "required_mcp_torque_per_hand_Nm": round(required_torque_per_hand_Nm, 6),
            "required_motor_current_per_hand_mA": round(
                required_current_per_hand_mA, 3
            ),
            "available_mcp_torque_per_hand_Nm": round(
                available_torque_per_hand_Nm, 6
            ),
            "available_normal_force_per_hand_N": round(
                available_normal_force_per_hand_N, 3
            ),
            "maximum_supported_mass_kg": round(maximum_supported_mass_kg, 6),
            "torque_margin_ratio": round(
                available_torque_per_hand_Nm / required_torque_per_hand_Nm, 6
            ),
            "meets_requirement": (
                available_torque_per_hand_Nm >= required_torque_per_hand_Nm
            ),
        }

    def status(self) -> dict[str, Any]:
        """Alias for ``read_state()`` for applications using status polling."""

        return self.read_state()

    def error_ids(self, state: Mapping[str, Any] | None = None) -> tuple[int, ...]:
        """Return hardware-error IDs from a supplied or freshly read state."""

        return self._state_error_ids(self.read_state() if state is None else state)

    def _require_torque_off(self) -> None:
        state = self.read_state()
        if state["hardware_error_ids"]:
            raise HandSafetyError(
                "cannot configure the hand while hardware errors remain: "
                f"ids={state['hardware_error_ids']}"
            )
        enabled = [
            name
            for name, joint in state["joints"].items()
            if joint.get("torque_enabled")
        ]
        if enabled:
            raise HandSafetyError(
                f"Torque must be OFF before configuring the hand: joints={enabled}"
            )

    def _validate_ids(self, ids: Iterable[int] | int | None) -> tuple[int, ...]:
        """Normalize a motor selection against this controller's mapping."""

        if ids is None:
            selected = tuple(self._joint_to_id.values())
        elif isinstance(ids, int):
            selected = (ids,)
        else:
            selected = tuple(int(motor_id) for motor_id in ids)
        if not selected:
            raise HandParameterError("at least one motor ID is required")
        if len(set(selected)) != len(selected):
            raise HandParameterError("motor IDs must not contain duplicates")
        unknown = set(selected) - set(self._id_to_joint)
        if unknown:
            raise HandParameterError(
                f"motor IDs are not managed by this hand: {sorted(unknown)}"
            )
        return selected

    @staticmethod
    def _state_error_ids(state: Mapping[str, Any]) -> tuple[int, ...]:
        """Get faulted IDs from a state snapshot, with a motor-map fallback."""

        reported = state.get("hardware_error_ids")
        reported_ids: tuple[int, ...] = ()
        if isinstance(reported, Iterable) and not isinstance(reported, (str, bytes)):
            reported_ids = tuple(dict.fromkeys(int(motor_id) for motor_id in reported))
        motors = state.get("motors", {})
        if not isinstance(motors, Mapping):
            return reported_ids
        motor_ids = tuple(
            int(motor_id)
            for motor_id, motor in motors.items()
            if isinstance(motor, Mapping) and motor.get("hardware_error_status", 0)
        )
        return tuple(dict.fromkeys((*reported_ids, *motor_ids)))

    @staticmethod
    def _state_error_details(
        state: Mapping[str, Any],
        error_ids: Iterable[int],
    ) -> dict[int, dict[str, Any]]:
        motors = state.get("motors", {})
        if not isinstance(motors, Mapping):
            return {}
        details: dict[int, dict[str, Any]] = {}
        for motor_id in error_ids:
            motor = motors.get(motor_id, motors.get(str(motor_id)))
            if not isinstance(motor, Mapping):
                continue
            flags = motor.get("hardware_error_flags", [])
            details[int(motor_id)] = {
                "status": int(motor.get("hardware_error_status", 0)),
                "flags": (
                    list(flags)
                    if isinstance(flags, Iterable)
                    and not isinstance(flags, (str, bytes))
                    else []
                ),
            }
        return details

    def off(self, ids: Iterable[int] | int | None = None) -> dict[int, bool]:
        selected = self._validate_ids(ids)
        return self._bus.torque(False, ids=selected)

    def on(self, ids: Iterable[int] | int | None = None) -> dict[int, bool]:
        selected = self._validate_ids(ids)
        state = self.read_state()
        error_ids = set(state["hardware_error_ids"]) & set(selected)
        if error_ids:
            raise HandSafetyError(
                "cannot enable torque while hardware errors remain: "
                f"ids={sorted(error_ids)}"
            )
        return self._bus.torque(True, ids=selected)

    def enable_mcp_compliance(
        self,
        *,
        current_limit_mA: int = 100,
        arming_current_mA: int = 20,
    ) -> dict[str, Any]:
        """Hold both MCPs at their current positions with limited current.

        This is a current-limited Mode-5 hold, intended as the first passive
        compliance step. Thumb torque is disabled. The lower arming current
        limits any response to a stale goal before the freshly sampled MCP
        positions are written after Torque ON.
        """

        if (
            type(current_limit_mA) is not int
            or not 1 <= current_limit_mA <= TWO_KG_MCP_TRIAL_CURRENT_MA
        ):
            raise HandParameterError(
                "MCP compliance current limit must be in "
                f"[1, {TWO_KG_MCP_TRIAL_CURRENT_MA}] mA"
            )
        if (
            type(arming_current_mA) is not int
            or not 1 <= arming_current_mA <= current_limit_mA
        ):
            raise HandParameterError(
                "MCP arming current must be in [1, current_limit_mA] mA"
            )

        selected = tuple(self._joint_to_id[name] for name in DEFAULT_MCP_JOINTS)
        before = self.read_state()
        if before["hardware_error_ids"]:
            raise HandSafetyError(
                "cannot enable MCP compliance while hardware errors remain: "
                f"ids={before['hardware_error_ids']}"
            )
        hold_positions = {
            motor_id: int(before["joints"][name]["present_position"])
            for name, motor_id in zip(DEFAULT_MCP_JOINTS, selected)
        }

        try:
            self.off()
            self._bus.operating_mode(5, ids=selected)
            self._bus.current_limit(current_limit_mA, ids=selected)
            self._bus.goal_current(arming_current_mA, ids=selected)
            # Protect Drive Mode configurations that accept goal writes while
            # torque is off, then repeat immediately after Torque ON for the
            # common Drive Mode 0 configuration that ignores the first write.
            self._bus.goal_position(hold_positions, ids=selected)
            self.on(ids=selected)
            self._bus.goal_position(hold_positions, ids=selected)
            self._bus.goal_current(current_limit_mA, ids=selected)
            after = self.read_state()

            for name, motor_id in zip(DEFAULT_MCP_JOINTS, selected):
                joint = after["joints"][name]
                if not joint["torque_enabled"]:
                    raise HandSafetyError(f"MCP Torque ON read-back failed: {name}")
                if joint["operating_mode"] != 5:
                    raise HandSafetyError(f"MCP operating-mode read-back failed: {name}")
                if joint["current_limit_mA"] != current_limit_mA:
                    raise HandSafetyError(f"MCP current-limit read-back failed: {name}")
                if joint["goal_current_mA"] != current_limit_mA:
                    raise HandSafetyError(f"MCP goal-current read-back failed: {name}")
                if joint["goal_position"] != hold_positions[motor_id]:
                    raise HandSafetyError(f"MCP goal-position read-back failed: {name}")
            enabled_non_mcp = [
                name
                for name, joint in after["joints"].items()
                if name not in DEFAULT_MCP_JOINTS and joint["torque_enabled"]
            ]
            if enabled_non_mcp:
                raise HandSafetyError(
                    f"non-MCP torque remained enabled: {enabled_non_mcp}"
                )
        except BaseException:
            self.off()
            raise

        return {
            "mode": "mcp_current_limited_hold",
            "joints": list(DEFAULT_MCP_JOINTS),
            "ids": list(selected),
            "hold_positions_raw": hold_positions,
            "current_limit_mA": current_limit_mA,
            "arming_current_mA": arming_current_mA,
            "state": after,
        }

    def disable_mcp_compliance(self) -> dict[str, Any]:
        """Disable MCP torque and restore the configured current values."""

        selected = tuple(self._joint_to_id[name] for name in DEFAULT_MCP_JOINTS)
        self.off(ids=selected)
        self._bus.current_limit(self.config.current_limit_mA, ids=selected)
        self._bus.goal_current(self.config.goal_current_mA, ids=selected)
        state = self.read_state()
        if any(state["joints"][name]["torque_enabled"] for name in DEFAULT_MCP_JOINTS):
            raise HandSafetyError("MCP Torque OFF read-back failed")
        return {
            "mode": "mcp_compliance_off",
            "joints": list(DEFAULT_MCP_JOINTS),
            "ids": list(selected),
            "state": state,
        }

    def configure(
        self,
        *,
        operating_mode: int | None = None,
        current_limit_mA: int | None = None,
        goal_current_mA: int | None = None,
    ) -> dict[str, Any]:
        """Apply checked parameters while Torque is OFF."""

        self._require_torque_off()
        if operating_mode is not None:
            self._bus.operating_mode(operating_mode)
        if current_limit_mA is not None:
            self._bus.current_limit(current_limit_mA)
        if goal_current_mA is not None:
            self._bus.goal_current(goal_current_mA)
        return self.read_state()

    def set_pose(
        self,
        pose_deg: Mapping[str, float],
        *,
        unit: str = "deg",
    ) -> dict[str, int]:
        """Set named joint goals and return the raw counts that were written."""

        if not isinstance(pose_deg, Mapping) or not pose_deg:
            raise HandParameterError("pose must be a non-empty joint mapping")
        unknown = set(pose_deg) - set(self._joint_to_id)
        if unknown:
            raise HandParameterError(f"pose contains unknown joints: {sorted(unknown)}")
        if unit not in {"deg", "raw"}:
            raise HandParameterError("pose unit must be 'deg' or 'raw'")
        raw_targets: dict[int, int] = {}
        named_targets: dict[str, int] = {}
        for name, value in pose_deg.items():
            if unit == "deg":
                if type(value) not in (int, float) or not math.isfinite(float(value)):
                    raise HandParameterError(
                        f"pose value for {name!r} must be finite degrees"
                    )
                raw = int(round(float(value) * self.config.counts_per_rev / 360.0))
            else:
                if type(value) is not int:
                    raise HandParameterError(
                        f"raw pose value for {name!r} must be an integer"
                    )
                raw = value
            motor_id = self._joint_to_id[name]
            raw_targets[motor_id] = raw
            named_targets[name] = raw
        self._bus.goal_position(raw_targets, ids=tuple(raw_targets))
        return named_targets

    def activate(
        self,
        pose_deg: Mapping[str, float] | None = None,
        *,
        operating_mode: int | None = None,
        current_limit_mA: int | None = None,
        goal_current_mA: int | None = None,
    ) -> dict[str, Any]:
        """Configure the hand and enable torque after a fresh error check.

        XC330 Drive Mode determines whether Goal Position can be written while
        Torque is OFF; the sequence adapts to the reported mode.
        """

        self.off()
        configured = self.configure(
            operating_mode=(
                self.config.operating_mode
                if operating_mode is None
                else operating_mode
            ),
            current_limit_mA=(
                self.config.current_limit_mA
                if current_limit_mA is None
                else current_limit_mA
            ),
            goal_current_mA=(
                self.config.goal_current_mA
                if goal_current_mA is None
                else goal_current_mA
            ),
        )
        target_pose = self.config.target_pose_deg if pose_deg is None else pose_deg

        # XC330 Drive Mode bit 3 controls whether a goal update is accepted
        # while Torque is OFF.  With the common value 0, writing Goal Position
        # before Torque ON is acknowledged but ignored, so apply the pose only
        # after the explicit safety-checked Torque ON.  Older/fake backends may
        # omit drive_mode; retain the original OFF -> pose -> ON sequence for
        # those backends rather than guessing their device semantics.
        motors = configured.get("motors", {})
        drive_modes = [
            motor.get("drive_mode")
            for motor in motors.values()
            if isinstance(motor, Mapping)
        ]
        known_drive_modes = bool(drive_modes) and all(
            type(mode) is int for mode in drive_modes
        )
        pose_after_torque = known_drive_modes and any(
            not (mode & TORQUE_ON_BY_GOAL_UPDATE) for mode in drive_modes
        )
        if pose_after_torque:
            torque = self.on()
            pose_raw = self.set_pose(target_pose)
        else:
            pose_raw = self.set_pose(target_pose)
            torque = self.on()
        return {
            "state": self.read_state(),
            "torque": torque,
            "pose_raw": pose_raw,
            "pose_after_torque": pose_after_torque,
        }

    def recover(self, ids: Iterable[int] | int | None = None) -> dict[str, Any]:
        """Recover IDs selected from a fresh state snapshot.

        With no explicit IDs only motors that currently report a hardware
        error are rebooted.  An explicit selection remains a deliberate
        override, but the returned report still includes the state errors
        observed before and after the operation.  Recovery never enables
        torque.
        """

        before = self.read_state()
        error_ids_before = self._state_error_ids(before)
        error_details_before = self._state_error_details(before, error_ids_before)
        selected = (
            self._validate_ids(ids)
            if ids is not None
            else error_ids_before
        )
        if not selected:
            return {
                "action": "none",
                "reboot": {
                    "requested_ids": [],
                    "rebooted_ids": [],
                    "remaining_errors": {},
                },
                "error_ids_before": [],
                "error_details_before": {},
                "recovered_ids": [],
                "remaining_error_ids": list(error_ids_before),
                "state": before,
            }

        try:
            result = self._bus.reboot(ids=selected)
        except HandRebootError as exc:
            # Preserve the typed reboot failure while adding the freshest
            # state evidence when the bus can still be read.
            try:
                failed_state = self.read_state()
            except Exception as state_exc:
                raise exc from state_exc
            remaining = self._state_error_ids(failed_state)
            raise HandRebootError(
                f"hand recovery failed for ids={list(selected)}; "
                f"remaining_error_ids={list(remaining)}: {exc}"
            ) from exc

        after = self.read_state()
        remaining_error_ids = self._state_error_ids(after)
        selected_remaining = sorted(set(selected) & set(remaining_error_ids))
        if selected_remaining:
            raise HandRebootError(
                "hand recovery left hardware errors on selected IDs: "
                f"ids={selected_remaining}"
            )
        recovered_ids = [
            motor_id
            for motor_id in selected
            if motor_id in error_ids_before and motor_id not in remaining_error_ids
        ]
        return {
            "action": "reboot",
            "reboot": result,
            "error_ids_before": list(error_ids_before),
            "error_details_before": error_details_before,
            "recovered_ids": recovered_ids,
            "remaining_error_ids": list(remaining_error_ids),
            "state": after,
        }


__all__ = [
    "DEFAULT_HAND_JOINTS",
    "DEFAULT_HAND_POSE_DEG",
    "HandConfig",
    "HandController",
]
