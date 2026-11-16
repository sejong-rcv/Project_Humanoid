"""High-level lifecycle and bounded first-motion implementation."""

import copy
import math
from collections.abc import Mapping
import numbers
import time

from .backend import BackendCapabilities, ExecutionProfile
from .config import load_config
from .joints import (
    ALL_INDICES,
    JOINT_COUNT,
    JOINT_NAME_TO_INDEX,
    URDF_JOINT_NAMES,
    joint_index,
    joint_indices,
)
from ..robot_spec.limits import (
    JOINT_POSITION_MAX,
    JOINT_POSITION_MIN,
    MANUFACTURER_KD,
    MANUFACTURER_KP,
    MOTOR_POSITION_MAX,
    MOTOR_POSITION_MIN,
)
from ..safety.layers import (
    JointLimitSafetyLayer,
    NoSafetyLayer,
    SafetyLayer,
    SafetyViolation,
    make_safety_layer,
)
from ..safety.safe_set import ManufacturerSafeSet


# All 31 body axes are accepted.  ``joint_index`` also accepts the legacy
# left_/right_ compatibility spellings and the manufacturer's SDK names.
_SUPPORTED_JOINTS = JOINT_NAME_TO_INDEX
_DURATION_FACTORS = {"s": 1.0, "ms": 1e-3}
_PREPARE_MODES = {
    "low": "LOW",
    "walk_low": "WALK_LOW",
}
_PARALLEL_GROUP_AXES = (
    (0, 1, 2),
    (7, 8),
    (13, 14),
    (19, 20, 21),
    (26, 27, 28),
)


def _limits_for_axis(axis, kinematic_modes):
    """Return the controller limit space for one SDK axis."""

    for group, axes in enumerate(_PARALLEL_GROUP_AXES):
        if axis in axes and kinematic_modes[group] == 0:  # MS
            return MOTOR_POSITION_MIN[axis], MOTOR_POSITION_MAX[axis]
    return JOINT_POSITION_MIN[axis], JOINT_POSITION_MAX[axis]


def _limits_for_modes(kinematic_modes):
    lower = []
    upper = []
    for axis in range(JOINT_COUNT):
        axis_lower, axis_upper = _limits_for_axis(axis, kinematic_modes)
        lower.append(axis_lower)
        upper.append(axis_upper)
    return tuple(lower), tuple(upper)


def _uses_motor_space(axis, kinematic_modes):
    """Return whether one parallel-link axis is commanded in motor space."""

    for group, axes in enumerate(_PARALLEL_GROUP_AXES):
        if axis in axes:
            return kinematic_modes[group] == 0
    # Serial axes have identical joint/motor coordinates and the controller's
    # final motor feedback remains the authoritative applied position.
    return True


def _initial_command_position(state, kinematic_modes):
    """Compose a start command without retargeting frozen motor-space axes.

    The controller's final ``command_q`` is the reference to preserve for
    serial joints and MS parallel-link groups.  A PJS parallel-link group is
    the exception: ``command_q`` is already in final motor space, while the
    incoming LowCmd value must remain in joint space, so use fresh joint
    feedback for those axes.
    """

    command = _finite_vector(state.get("command_q"), "controller command q")
    joint = _finite_vector(state.get("joint_q"), "joint q")
    return [
        joint[axis]
        if any(axis in axes and kinematic_modes[group] == 1
               for group, axes in enumerate(_PARALLEL_GROUP_AXES))
        else command[axis]
        for axis in range(JOINT_COUNT)
    ]


def _finite_vector(value, name, *, positive=False):
    if isinstance(value, (str, bytes)):
        value = None
    try:
        values = list(value)
    except (TypeError, ValueError):
        values = []
    if (len(values) != JOINT_COUNT or any(not _finite_real(item) for item in values)):
        raise RuntimeError(f"{name} must contain 31 finite values")
    result = [float(item) for item in values]
    if positive and any(item <= 0 for item in result):
        raise RuntimeError(f"{name} must contain positive values")
    return result


def _finite_real(value):
    return (
        not isinstance(value, bool)
        and isinstance(value, numbers.Real)
        and math.isfinite(float(value))
    )


def _require_safe(
    state,
    *,
    mode=None,
    profile=ExecutionProfile.REAL,
    allow_other_writer=False,
):
    if not state.get("fresh") and not state.get("lowstate_stale_warning_only"):
        error = RuntimeError(f"fresh telemetry required; ages_s={state.get('ages_s', {})}")
        # Freeze the actual rejecting snapshot before context cleanup stops DDS
        # threads. Reading status again in an outer handler loses that evidence.
        error.telemetry_diagnostics = copy.deepcopy({
            "captured_at_monotonic_s": time.monotonic(),
            "mode": state.get("mode"),
            "ages_s": state.get("ages_s", {}),
            "status_error": state.get("status_error"),
            "lowstate": state.get("lowstate_diagnostics"),
        })
        raise error
    if profile is ExecutionProfile.REAL and not state.get("real"):
        raise RuntimeError("REAL robot telemetry required")
    if profile is ExecutionProfile.SIM and state.get("real"):
        raise RuntimeError("SIM telemetry required")
    if not state.get("initialized"):
        raise RuntimeError("robot must already be initialized")
    if not state.get("torque_on"):
        raise RuntimeError("torque must already be ON")
    if state.get("estop") is not False:
        raise RuntimeError("E-stop must be clear")
    if state.get("other_writer") and not allow_other_writer:
        raise RuntimeError("another LowCmd writer is active")
    if mode is not None and state.get("mode") != mode:
        raise RuntimeError(f"robot must be in {mode}")


_BACKEND_FOR_PROFILE = {
    ExecutionProfile.REAL: "cyclonedds",
    ExecutionProfile.SIM: "manufacturer_sim",
}
_BACKENDS_FOR_PROFILE = {
    ExecutionProfile.REAL: {"cyclonedds"},
    ExecutionProfile.SIM: {"manufacturer_sim"},
}


def _normalise_execution_profile(value):
    if isinstance(value, ExecutionProfile):
        return value
    if not isinstance(value, str):
        raise TypeError("execution_profile must be 'real' or 'sim'")
    try:
        return ExecutionProfile(value)
    except ValueError as exc:
        raise ValueError("execution_profile must be 'real' or 'sim'") from exc


def _resolve_execution(loaded, execution_profile, backend_kind):
    configured = loaded["execution"]
    if execution_profile is None:
        profile = ExecutionProfile(configured["profile"])
        selected_backend = configured["backend"]
    else:
        profile = _normalise_execution_profile(execution_profile)
        selected_backend = _BACKEND_FOR_PROFILE[profile]
    if backend_kind is not None:
        if not isinstance(backend_kind, str):
            raise TypeError(
                "backend_kind must be 'cyclonedds' or 'manufacturer_sim'"
            )
        selected_backend = backend_kind
    expected_backends = _BACKENDS_FOR_PROFILE[profile]
    if selected_backend not in {
        backend for values in _BACKENDS_FOR_PROFILE.values() for backend in values
    }:
        raise ValueError(
            "backend_kind must be 'cyclonedds' or 'manufacturer_sim'"
        )
    if selected_backend not in expected_backends:
        raise ValueError(
            f"execution profile {profile.value!r} requires backend in "
            f"{sorted(expected_backends)!r}"
        )
    return profile, selected_backend


def _backend_capabilities(backend, requested_profile):
    capabilities = getattr(backend, "capabilities", None)
    if capabilities is None:
        # Compatibility for existing injected test doubles and third-party
        # adapters predating the explicit backend contract. This fallback is
        # deliberately real-only so a legacy backend can never enter sim mode.
        capabilities = BackendCapabilities(ExecutionProfile.REAL)
    try:
        backend_profile = _normalise_execution_profile(capabilities.profile)
    except AttributeError as exc:
        raise TypeError("backend capabilities must declare a profile") from exc
    if backend_profile is not requested_profile:
        raise ValueError(
            f"backend profile {backend_profile.value!r} does not match requested "
            f"profile {requested_profile.value!r}"
        )
    services_emulated = getattr(capabilities, "services_emulated", False)
    supports_lowcmd = getattr(capabilities, "supports_lowcmd", True)
    if not isinstance(services_emulated, bool) or not isinstance(supports_lowcmd, bool):
        raise TypeError("backend capability flags must be bool")
    return BackendCapabilities(
        backend_profile,
        services_emulated=services_emulated,
        supports_lowcmd=supports_lowcmd,
    )


def _normalise_gains(value):
    """Validate per-axis gain overrides in any accepted joint spelling."""
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError("gains must map joint names to {kp, kd} values")
    result = {}
    # A compact TOML form is useful for a full controller profile:
    # ``[motion.gains] kp=[...31...] kd=[...31...]``.  Per-joint tables remain
    # supported and may be mixed with one compact array.
    compact = {}
    for gain_name in ("kp", "kd"):
        if gain_name not in value:
            continue
        raw = value[gain_name]
        if (
            not isinstance(raw, (list, tuple))
            or len(raw) != JOINT_COUNT
            or any(not _finite_real(item) or float(item) <= 0 for item in raw)
        ):
            raise ValueError(f"gains.{gain_name} must contain 31 positive finite values")
        compact[gain_name] = [float(item) for item in raw]
    if compact:
        for axis, canonical in enumerate(URDF_JOINT_NAMES):
            result[canonical] = {
                gain_name: values[axis] for gain_name, values in compact.items()
            }
    for joint, pair in value.items():
        if joint in {"kp", "kd"}:
            continue
        try:
            axis = joint_index(joint)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"gain override is not supported for {joint!r}") from exc
        canonical = URDF_JOINT_NAMES[axis]
        if not isinstance(pair, Mapping):
            raise TypeError(f"gains[{joint!r}] must be a mapping")
        unknown = set(pair) - {"kp", "kd"}
        if unknown:
            raise ValueError(f"unknown gain key(s) for {joint}: {sorted(unknown)}")
        if not pair:
            raise ValueError(f"gains[{joint!r}] cannot be empty")
        result.setdefault(canonical, {})
        for name, item in pair.items():
            if not _finite_real(item) or float(item) <= 0:
                raise ValueError(f"gains[{joint!r}].{name} must be a positive finite number")
            result[canonical][name] = float(item)
    return result


def _merge_gains(base, override):
    result = {joint: dict(pair) for joint, pair in (base or {}).items()}
    for joint, pair in (override or {}).items():
        result.setdefault(joint, {}).update(pair)
    return result


def _normalise_duration_unit(value):
    if value is None:
        return "s"
    if not isinstance(value, str) or value not in _DURATION_FACTORS:
        raise ValueError("duration_unit must be 's' or 'ms'")
    return value


def _normalise_gain_profile(value):
    if value is None:
        return "live"
    if not isinstance(value, str) or value not in {"live", "manufacturer"}:
        raise ValueError("gain_profile must be 'live' or 'manufacturer'")
    return value


def _normalise_guard_mode(value):
    if value is None:
        return "strict"
    if not isinstance(value, str) or value not in {"strict", "research"}:
        raise ValueError("guard_mode must be 'strict' or 'research'")
    return value


def _normalise_research_abort_multiplier(value):
    selected = 2.0 if value is None else value
    if not _finite_real(selected) or float(selected) < 1.0:
        raise ValueError("research_abort_multiplier must be a finite number >= 1")
    return float(selected)


def _normalise_safe_set_coefficient(value):
    selected = 0.95 if value is None else value
    if not _finite_real(selected) or not 0.0 < float(selected) <= 1.0:
        raise ValueError("safe_set_coefficient must be a finite number in (0, 1]")
    return float(selected)


def _normalise_boundary_policy(value):
    if value is None:
        return "reject"
    if not isinstance(value, str) or value not in {"reject", "truncate", "project"}:
        raise ValueError("boundary_policy must be 'reject', 'truncate' or 'project'")
    return value


def _normalise_owned_joints(value, *, default):
    """Return a sorted SDK-axis tuple for a control ownership scope.

    A scope can be a named joint group (``arms``, ``neck``), one joint name,
    or a sequence containing either.  Keeping the expansion here makes the
    WALK_LOW overlay explicit while preserving the existing full-body LOW API.
    """

    selected = default if value is None else value
    if isinstance(selected, str):
        selected = [selected]
    if not isinstance(selected, (list, tuple, set, frozenset)) or not selected:
        raise ValueError("owned_joints must be a non-empty group or joint-name sequence")
    result = set()
    for item in selected:
        if type(item) is int:
            if item < 0 or item >= JOINT_COUNT:
                raise ValueError(f"owned joint axis must be in 0..{JOINT_COUNT - 1}")
            result.add(item)
            continue
        if not isinstance(item, str) or not item.strip():
            raise ValueError("owned_joints entries must be non-empty strings")
        try:
            result.update(joint_indices(item))
            continue
        except (TypeError, ValueError):
            pass
        try:
            result.add(joint_index(item))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"unknown owned joint group or joint: {item!r}") from exc
    return tuple(sorted(result))


def _normalise_kinematic_modes(value):
    if value is None:
        return (0, 0, 0, 0, 0)
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 5
        or any(not isinstance(item, (int, bool)) or int(item) not in (0, 1) for item in value)
    ):
        raise ValueError("kinematic_modes must contain five 0/1 values")
    return tuple(int(item) for item in value)


def _normalise_fixed_axis_drift_limits(value):
    """Return optional per-axis fixed-drift limits keyed by SDK axis."""

    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(
            "fixed_axis_drift_limits must be a mapping of joint names to radians"
        )
    result = {}
    for joint, limit in value.items():
        try:
            axis = joint_index(joint)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"fixed_axis_drift_limits has unsupported joint: {joint!r}"
            ) from exc
        if not _finite_real(limit) or float(limit) <= 0.0:
            raise ValueError(
                "fixed_axis_drift_limits values must be positive finite numbers"
            )
        result[axis] = float(limit)
    return result


def _normalise_positive(value, name, *, default):
    selected = default if value is None else value
    if not _finite_real(selected) or float(selected) <= 0.0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(selected)


def _normalise_nonnegative_or_none(value, name):
    if value is None:
        return None
    if not _finite_real(value) or float(value) <= 0.0:
        raise ValueError(f"{name} must be positive or None")
    return float(value)


def _normalise_exit_policy(value):
    """Validate how a completed motion session returns authority.

    ``hold`` preserves the original LOW-mode behavior: request the vendor's
    Joint Position Hold service.  ``release_overlay`` is deliberately limited
    to WALK_LOW, where a separately verified walking-policy LowCmd stream owns
    every non-arm axis and can safely resume the complete frame after the arm
    overlay publisher disappears.
    """

    if value is None:
        return "hold"
    if not isinstance(value, str) or value not in {"hold", "release_overlay"}:
        raise ValueError("exit_policy must be 'hold' or 'release_overlay'")
    return value


class Robot:
    """IGRIS-C connection whose context entry is observation-only.

    ``Robot`` owns the lifecycle policy while the selected backend owns the
    transport-specific message objects. Supplying a backend remains supported
    for offline tests and custom transports.
    """

    def __init__(self, name="IG17", *, namespace=None, domain_id=None,
                 cyclonedds_xml=None, status_url=None, websocket_url=None,
                 service_timeout_ms=None, backend=None, config=None, gains=None,
                 execution_profile=None, backend_kind=None,
                 duration_unit=None, gain_profile=None, safety=None,
                 safety_collision_margin_m=None, safe_set_coefficient=None,
                 guard_mode=None, research_abort_multiplier=None,
                 boundary_policy=None,
                 kinematic_modes=None,
                 max_velocity_rad_s=None, max_session_excursion_rad=None,
                 minimum_motion_duration_s=None, tracking_error_limit_rad=None,
                 fixed_axis_drift_limit_rad=None, fixed_axis_drift_limits=None,
                 walk_low_owned_joints=None,
                 walk_low_max_velocity_rad_s=None,
                 walk_low_minimum_motion_duration_s=None,
                 record_path=None,
                 record_metadata=None, record_queue_size=4096):
        if name != "IG17":
            raise ValueError("the initial API supports only IG17")
        loaded = load_config(config)
        self._execution_profile, self.backend_kind = _resolve_execution(
            loaded, execution_profile, backend_kind
        )
        robot_config = loaded.get("robot", {})
        simulator_config = loaded.get("simulator", {})
        endpoint_config = (
            simulator_config
            if self._execution_profile is ExecutionProfile.SIM
            else robot_config
        )
        motion_config = loaded.get("motion", {})
        configured_gains = _normalise_gains(motion_config.get("gains"))
        self._gain_overrides = _merge_gains(
            configured_gains, _normalise_gains(gains))
        self.duration_unit = _normalise_duration_unit(
            duration_unit if duration_unit is not None
            else motion_config.get("duration_unit", "s"))
        self.gain_profile = _normalise_gain_profile(
            gain_profile if gain_profile is not None
            else motion_config.get("gain_profile", "live")
        )
        self.guard_mode = _normalise_guard_mode(
            guard_mode if guard_mode is not None
            else motion_config.get("guard_mode", "strict")
        )
        self.research_abort_multiplier = _normalise_research_abort_multiplier(
            research_abort_multiplier if research_abort_multiplier is not None
            else motion_config.get("research_abort_multiplier")
        )
        self.kinematic_modes = _normalise_kinematic_modes(
            kinematic_modes if kinematic_modes is not None
            else motion_config.get("kinematic_modes")
        )
        self.safety_collision_margin_m = float(
            safety_collision_margin_m
            if safety_collision_margin_m is not None
            else motion_config.get("safety_collision_margin_m", 0.005)
        )
        if not math.isfinite(self.safety_collision_margin_m) or self.safety_collision_margin_m < 0.0:
            raise ValueError("safety_collision_margin_m must be finite and non-negative")
        self.safe_set_coefficient = _normalise_safe_set_coefficient(
            safe_set_coefficient if safe_set_coefficient is not None
            else motion_config.get("safe_set_coefficient")
        )
        self.boundary_policy = _normalise_boundary_policy(
            boundary_policy if boundary_policy is not None
            else motion_config.get("boundary_policy")
        )
        self.max_velocity_rad_s = _normalise_positive(
            max_velocity_rad_s
            if max_velocity_rad_s is not None
            else motion_config.get("max_velocity_rad_s"),
            "max_velocity_rad_s",
            default=0.5,
        )
        self.max_session_excursion_rad = _normalise_nonnegative_or_none(
            max_session_excursion_rad
            if max_session_excursion_rad is not None
            else motion_config.get("max_session_excursion_rad"),
            "max_session_excursion_rad",
        )
        self.minimum_motion_duration_s = _normalise_positive(
            minimum_motion_duration_s
            if minimum_motion_duration_s is not None
            else motion_config.get("minimum_motion_duration_s"),
            "minimum_motion_duration_s",
            default=3.0,
        )
        self.tracking_error_limit_rad = _normalise_positive(
            tracking_error_limit_rad
            if tracking_error_limit_rad is not None
            else motion_config.get("tracking_error_limit_rad"),
            "tracking_error_limit_rad",
            default=0.15,
        )
        self.fixed_axis_drift_limit_rad = _normalise_positive(
            fixed_axis_drift_limit_rad
            if fixed_axis_drift_limit_rad is not None
            else motion_config.get("fixed_axis_drift_limit_rad"),
            "fixed_axis_drift_limit_rad",
            default=0.05,
        )
        self.fixed_axis_drift_limits = _normalise_fixed_axis_drift_limits(
            fixed_axis_drift_limits
            if fixed_axis_drift_limits is not None
            else motion_config.get("fixed_axis_drift_limits")
        )
        self.walk_low_owned_joints = _normalise_owned_joints(
            walk_low_owned_joints
            if walk_low_owned_joints is not None
            else motion_config.get("walk_low_owned_joints"),
            default=("arms",),
        )
        self.walk_low_max_velocity_rad_s = _normalise_positive(
            walk_low_max_velocity_rad_s
            if walk_low_max_velocity_rad_s is not None
            else motion_config.get("walk_low_max_velocity_rad_s"),
            "walk_low_max_velocity_rad_s",
            default=self.max_velocity_rad_s,
        )
        self.walk_low_minimum_motion_duration_s = _normalise_positive(
            walk_low_minimum_motion_duration_s
            if walk_low_minimum_motion_duration_s is not None
            else motion_config.get("walk_low_minimum_motion_duration_s"),
            "walk_low_minimum_motion_duration_s",
            default=self.minimum_motion_duration_s,
        )
        configured_safety = motion_config.get("safety", "limits")
        if safety is None:
            safety = configured_safety
        if isinstance(safety, str):
            if safety not in {"none", "limits", "pyroki"}:
                raise ValueError("safety must be 'none', 'limits' or 'pyroki'")
            if safety == "pyroki" and self.kinematic_modes != (1, 1, 1, 1, 1):
                raise ValueError(
                    "safety='pyroki' requires kinematic_modes=[1, 1, 1, 1, 1] "
                    "because PyRoki checks joint-space targets"
                )
            self.safety_name = safety
            self._safety_layer = NoSafetyLayer() if safety == "none" else None
        else:
            if not all(callable(getattr(safety, name, None)) for name in ("warmup", "check", "validate")):
                raise TypeError("safety layer must provide warmup(), check(), and validate()")
            self.safety_name = type(safety).__name__
            self._safety_layer = safety
        self.name = name
        self.namespace = namespace or endpoint_config.get("namespace") or "igris_c_IG17"
        self.domain_id = int(
            domain_id if domain_id is not None
            else endpoint_config.get("domain_id", 0)
        )
        self.cyclonedds_xml = (
            cyclonedds_xml
            if cyclonedds_xml is not None
            else endpoint_config.get("cyclonedds_xml")
        )
        self.status_url = (
            status_url
            if status_url is not None
            else websocket_url
            if websocket_url is not None
            else robot_config.get("status_url")
        )
        self.service_timeout_ms = int(
            service_timeout_ms
            if service_timeout_ms is not None
            else robot_config.get("service_timeout_ms", 5000)
        )
        self.stale_after_s = float(robot_config.get("stale_after_s", 0.25))
        self.robotstate_stale_after_s = float(robot_config.get("robotstate_stale_after_s", self.stale_after_s))
        self.status_stale_after_s = float(robot_config.get("status_stale_after_s", self.stale_after_s))
        self.writer_quiet_s = float(robot_config.get("writer_quiet_s", 3.0))
        if backend is None:
            backend_options = {
                "record_path": record_path,
                "record_metadata": record_metadata,
                "record_queue_size": record_queue_size,
            }
            if self._execution_profile is ExecutionProfile.REAL:
                from ..transport.cyclone.backend import CycloneDdsBackend
                backend_class = CycloneDdsBackend
                backend = backend_class(
                    namespace=self.namespace,
                    domain_id=self.domain_id,
                    cyclonedds_xml=self.cyclonedds_xml,
                    status_url=self.status_url,
                    service_timeout_ms=self.service_timeout_ms,
                    stale_after_s=self.stale_after_s,
                    lowstate_stale_policy=robot_config.get("lowstate_stale_policy", "fault"),
                    lowstate_disconnect_after_s=robot_config.get("lowstate_disconnect_after_s",2.0),
                    robotstate_stale_after_s=self.robotstate_stale_after_s,
                    status_stale_after_s=self.status_stale_after_s,
                    writer_quiet_s=self.writer_quiet_s,
                    **backend_options,
                )
            else:
                if not simulator_config:
                    raise ValueError(
                        "simulator configuration is required for the sim profile"
                    )
                # Task 4 supplies this implementation. Import only after the
                # validated sim profile is explicitly selected so real/status
                # construction remains free of simulator dependencies.
                from ..simulation.backend import ManufacturerSimBackend
                backend = ManufacturerSimBackend(
                    config=copy.deepcopy(simulator_config),
                    **backend_options,
                )
        self._capabilities = _backend_capabilities(
            backend, self._execution_profile
        )
        self._backend = backend
        self._connected = False
        self._prepared = False
        self._prepared_mode = None
        self._needs_hold = False
        self._error_exit_without_hold = False
        self._hold_done = False
        self._bootstrapped = False
        self._last_initialize_actions = []
        self._last_motion_warnings = []
        self._last_motion_result = None

    def __enter__(self):
        self._backend.connect()
        self._connected = True
        return self

    def __exit__(self, exc_type, exc, traceback):
        try:
            if self._needs_hold and not self._hold_done:
                if exc_type is not None and self._error_exit_without_hold:
                    self._stop_publishing_once()
                else:
                    self._hold_once()
        finally:
            self._backend.close()
            self._connected = False
        return False

    def status(self):
        state = copy.deepcopy(self._backend.snapshot())
        state.update(robot=self.name, namespace=self.namespace,
                     domain_id=self.domain_id, prepared=self._prepared,
                     prepared_mode=self._prepared_mode,
                     profile=self._execution_profile.value,
                     environment=state.get("environment"),
                     services_emulated=self._capabilities.services_emulated,
                     backend_kind=self.backend_kind,
                     bootstrapped=self._bootstrapped,
                     initialization_actions=list(self._last_initialize_actions),
                     duration_unit=self.duration_unit,
                     gain_profile=self.gain_profile,
                     kinematic_modes=list(self.kinematic_modes),
                     safety=self.safety_name,
                     safety_collision_margin_m=self.safety_collision_margin_m,
                     safe_set_coefficient=self.safe_set_coefficient,
                     boundary_policy=self.boundary_policy,
                     guard_mode=self.guard_mode,
                     research_abort_multiplier=self.research_abort_multiplier,
                     max_velocity_rad_s=self.max_velocity_rad_s,
                     max_session_excursion_rad=self.max_session_excursion_rad,
                     minimum_motion_duration_s=self.minimum_motion_duration_s,
                     tracking_error_limit_rad=self.tracking_error_limit_rad,
                     tracking_error_abort_limit_rad=(
                         self.tracking_error_limit_rad
                         * (self.research_abort_multiplier
                            if self.guard_mode == "research" else 1.0)
                     ),
                     fixed_axis_drift_limit_rad=self.fixed_axis_drift_limit_rad,
                     fixed_axis_drift_abort_limit_rad=(
                         self.fixed_axis_drift_limit_rad
                         * (self.research_abort_multiplier
                            if self.guard_mode == "research" else 1.0)
                     ),
                     fixed_axis_drift_limits={
                         URDF_JOINT_NAMES[axis]: limit
                         for axis, limit in self.fixed_axis_drift_limits.items()
                     },
                     fixed_axis_drift_abort_limits={
                         URDF_JOINT_NAMES[axis]: limit * (
                             self.research_abort_multiplier
                             if self.guard_mode == "research" else 1.0
                         )
                         for axis, limit in self.fixed_axis_drift_limits.items()
                     },
                     walk_low_owned_joints=[
                         URDF_JOINT_NAMES[axis]
                         for axis in self.walk_low_owned_joints
                     ],
                     walk_low_max_velocity_rad_s=self.walk_low_max_velocity_rad_s,
                     walk_low_minimum_motion_duration_s=(
                         self.walk_low_minimum_motion_duration_s
                     ),
                     last_motion_warnings=copy.deepcopy(self._last_motion_warnings),
                     last_motion_result=copy.deepcopy(self._last_motion_result),
                     gain_overrides=copy.deepcopy(self._gain_overrides),
                     backend=type(self._backend).__name__)
        return state

    def recording_health(self):
        """Return recorder counters without changing the robot lifecycle."""

        method = getattr(self._backend, "recording_health", None)
        return {"enabled": False} if method is None else copy.deepcopy(method())

    def _service(self, name):
        """Call one explicit SDK service and return its response details."""
        if not self._connected:
            raise RuntimeError("Robot context is not connected")
        self._backend.command(name)
        response = getattr(self._backend, "last_response", None)
        return copy.deepcopy(response)

    def initialize_bms_and_motors(self):
        return self._service("init")

    def initialize_bms(self):
        return self._service("init_bms")

    def initialize_motors(self):
        return self._service("init_motors")

    def initialize_hand(self):
        return self._service("init_hand")

    def torque_on(self):
        return self._service("torque_on")

    def torque_off(self):
        return self._service("torque_off")

    def go_home(self):
        return self._service("home")

    def set_low_level_mode(self):
        return self._service("low")

    def set_walkmode_standby(self):
        return self._service("standby")

    def set_low_level_walkmode(self):
        return self._service("walk")

    def set_high_level_mode(self):
        return self._service("high")

    def set_high_level_walkmode(self):
        return self._service("high_walk")

    def motion_stop(self):
        return self._service("stop")

    def hold_position(self):
        return self._service("hold")

    def initialize(self):
        """Idempotently run the power-on sequence through a verified HOME.

        The sequence intentionally stops in the vendor's
        ``HIGH_MOTION_STANDBY`` state.  Selecting LOW or LOW-Level Walkmode
        remains a separate call because the latter requires the hoist and the
        walking policy to be arranged before authority is transferred.
        No LowCmd publisher is created by this method. If a step is already
        confirmed by fresh telemetry, it is skipped; this avoids treating the
        vendor's ``already initialized``/``already at HOME`` responses as a
        fresh failure on every call.
        """

        if not self._connected:
            raise RuntimeError("Robot context is not connected")
        if self._prepared or self._needs_hold:
            raise RuntimeError("cannot initialize while a motion session is active")

        state = self._require_initialization_observation()
        self._last_initialize_actions = []
        if self._home_confirmed(state):
            self._bootstrapped = True
            self._last_initialize_actions.append("already_ready")
            return self.status()
        if state.get("mode") in {
            "LOW", "WALK_LOW", "HIGH_MOTION_ACTIVE",
            "WALK_HIGH_MOTION_ACTIVE", "WHOLE_BODY_CONTROL",
            "WALK_HIGH_MOTION_STANDBY",
        }:
            raise RuntimeError(
                f"cannot initialize while controller is active in {state['mode']}"
            )

        self._backend.require_quiet(self.writer_quiet_s)
        state = self._require_initialization_observation()
        if self._home_confirmed(state):
            self._bootstrapped = True
            self._last_initialize_actions.append("already_ready")
            return self.status()
        if state.get("mode") in {
            "LOW", "WALK_LOW", "HIGH_MOTION_ACTIVE",
            "WALK_HIGH_MOTION_ACTIVE", "WHOLE_BODY_CONTROL",
            "WALK_HIGH_MOTION_STANDBY",
        }:
            raise RuntimeError(
                f"cannot initialize while controller is active in {state['mode']}"
            )

        self._bootstrapped = False
        self._ensure_initialized()
        self._ensure_torque_on()
        self._ensure_home()
        final_state = self._backend.snapshot()
        _require_safe(final_state, profile=self._execution_profile)
        if not self._home_confirmed(final_state):
            raise RuntimeError("HOME completion was not confirmed after initialization")
        self._bootstrapped = True
        return self.status()

    def _require_initialization_observation(self):
        state = self._backend.snapshot()
        if not state.get("fresh"):
            raise RuntimeError("fresh telemetry required before initialization")
        if self._execution_profile is ExecutionProfile.REAL and not state.get("real"):
            raise RuntimeError("REAL robot telemetry required before initialization")
        if self._execution_profile is ExecutionProfile.SIM and state.get("real"):
            raise RuntimeError("SIM telemetry required before initialization")
        if state.get("estop") is not False:
            raise RuntimeError("E-stop must be clear before initialization")
        if state.get("other_writer"):
            raise RuntimeError("another LowCmd writer is active")
        return state

    @staticmethod
    def _home_confirmed(state):
        return (
            state.get("fresh")
            and state.get("initialized") is True
            and state.get("torque_on") is True
            and state.get("estop") is False
            and state.get("mode") in {
                "HIGH_MOTION_STANDBY", "WALK_HIGH_MOTION_STANDBY",
            }
            and state.get("home_progress") == 1
            and state.get("need_to_go_home") is False
        )

    def _ensure_initialized(self):
        state = self._backend.snapshot()
        if state.get("initialized") is True:
            self._last_initialize_actions.append("init:skipped")
            return
        try:
            self._backend.command("init")
        except RuntimeError:
            # Some controller revisions report a negative acknowledgement when
            # the transition completed concurrently. Only accept it if fresh
            # telemetry now proves the requested state.
            state = self._backend.snapshot()
            if not (state.get("fresh") and state.get("initialized") is True):
                raise
            self._last_initialize_actions.append("init:already_done")
            return
        self._wait_for_state(
            lambda value: value.get("fresh") and value.get("initialized") is True,
            "BMS+모터 초기화 telemetry",
        )
        self._last_initialize_actions.append("init")

    def _ensure_torque_on(self):
        state = self._backend.snapshot()
        if state.get("torque_on") is True:
            self._last_initialize_actions.append("torque_on:skipped")
            return
        try:
            self._backend.command("torque_on")
        except RuntimeError:
            state = self._backend.snapshot()
            if not (
                state.get("fresh")
                and state.get("initialized") is True
                and state.get("torque_on") is True
                and state.get("estop") is False
            ):
                raise
            self._wait_for_state(
                lambda value: (
                    value.get("fresh")
                    and value.get("torque_on") is True
                    and value.get("mode") in {
                        "IDLE", "STOP", "HIGH_MOTION_STANDBY",
                        "WALK_HIGH_MOTION_STANDBY",
                    }
                ),
                "post-Torque RobotState",
            )
            self._settle_after_torque()
            self._last_initialize_actions.append("torque_on:already_done")
            return
        self._wait_for_state(
            lambda value: (
                value.get("fresh")
                and value.get("initialized") is True
                and value.get("torque_on") is True
                and value.get("estop") is False
            ),
            "Torque ON telemetry",
        )
        # The web status torque bit can become true before RobotState leaves
        # NOT_READY.  Do not send a control-mode request until a post-torque
        # controller state has arrived.
        self._wait_for_state(
            lambda value: (
                value.get("fresh")
                and value.get("torque_on") is True
                and value.get("mode") in {
                    "IDLE", "STOP", "HIGH_MOTION_STANDBY",
                    "WALK_HIGH_MOTION_STANDBY",
                }
            ),
            "post-Torque RobotState",
        )
        self._settle_after_torque()
        self._last_initialize_actions.append("torque_on")

    def _settle_after_torque(self):
        # Successful IG17 startup traces wait about 1.1 s between the Torque
        # ON acknowledgement and HOME.  A status bit and IDLE RobotState can
        # arrive before the control service is ready for a motion preset.
        deadline = self._backend.clock() + 1.0
        sleeper = getattr(self._backend, "sleep_until", None)
        if sleeper is None:
            time.sleep(1.0)
        else:
            sleeper(deadline)
        self._require_initialization_observation()

    def _ensure_home(self):
        state = self._backend.snapshot()
        if self._home_confirmed(state):
            self._last_initialize_actions.append("home:skipped")
            return
        # Current IG17 service traces show HOME accepted directly from IDLE;
        # an explicit HIGH command acknowledges but does not change RobotState.
        if state.get("mode") not in {"IDLE", "STOP", "HIGH_MOTION_STANDBY"}:
            raise RuntimeError(
                f"HOME requires IDLE, STOP, or HIGH_MOTION_STANDBY; got {state.get('mode')}"
            )
        try:
            home_at = self._backend.command("home")
        except RuntimeError:
            if not self._home_confirmed(self._backend.snapshot()):
                raise
            self._last_initialize_actions.append("home:already_done")
            return
        self._backend.wait_home(after=home_at)
        self._last_initialize_actions.append("home")

    def _wait_for_state(self, predicate, label, *, timeout=None):
        timeout = (
            self.service_timeout_ms / 1000.0 + 3.0
            if timeout is None else float(timeout)
        )
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("initialization telemetry timeout must be positive")
        deadline = self._backend.clock() + timeout
        while self._backend.clock() < deadline:
            state = self._backend.snapshot()
            if predicate(state):
                return state
            next_tick = min(deadline, self._backend.clock() + 0.02)
            sleeper = getattr(self._backend, "sleep_until", None)
            if sleeper is None:
                time.sleep(max(0.0, next_tick - self._backend.clock()))
            else:
                sleeper(next_tick)
        raise RuntimeError(f"{label} 확인 timeout")

    def attach_low(self):
        """Attach to an operator-prepared LOW without HOME/torque/mode commands."""
        if not self._connected:
            raise RuntimeError("Robot context is not connected")
        if self._prepared:
            raise RuntimeError("robot already prepared")
        _require_safe(self._backend.snapshot(), mode="LOW", profile=self._execution_profile)
        self._backend.require_quiet(3)
        _require_safe(self._backend.snapshot(), mode="LOW", profile=self._execution_profile)
        self._prepared = True
        self._prepared_mode = "low"
        self._needs_hold = True
        self._hold_done = False

    def enter_low_current(self):
        """Explicit LOW transition without HOME; vendor may reject its prerequisites."""
        if not self._connected or self._prepared:
            raise RuntimeError('connected, unprepared Robot required')
        state=self._backend.snapshot()
        _require_safe(state, profile=self._execution_profile)
        if state.get('mode') == 'LOW':
            return self.attach_low()
        if state.get('mode') not in ('STOP','HIGH_MOTION_STANDBY'):
            raise RuntimeError('LOW transition requires STOP or HIGH_MOTION_STANDBY')
        self._backend.require_quiet(3)
        state=self._backend.snapshot()
        _require_safe(state, profile=self._execution_profile)
        if state.get('mode') not in ('STOP','HIGH_MOTION_STANDBY'):
            raise RuntimeError('mode changed while waiting for LOW transition')
        self._backend.command('low')
        self._backend.wait_low(2)
        self.attach_low()

    def prepare(self, *, mode="low"):
        if not self._connected:
            raise RuntimeError("Robot context is not connected")
        if mode not in _PREPARE_MODES:
            raise ValueError("mode must be 'low' or 'walk_low'")
        active_mode = _PREPARE_MODES[mode]
        before = self._backend.snapshot()
        _require_safe(
            before,
            profile=self._execution_profile,
            allow_other_writer=mode == "walk_low" and before.get("mode") == "WALK_LOW",
        )
        allowed_prepare_modes = (
            "STOP", "HIGH_MOTION_STANDBY", "WALK_HIGH_MOTION_STANDBY",
        )
        # A previous operator may have already entered WALK_LOW.  In that
        # case preparation is an attach operation: keep the active controller
        # mode and do not issue HOME/standby/walk commands again.
        if mode == "walk_low":
            allowed_prepare_modes += ("WALK_LOW",)
        already_active = mode == "walk_low" and before.get("mode") == active_mode
        if before.get("mode") not in allowed_prepare_modes:
            raise RuntimeError(
                "prepare requires STOP or HIGH_MOTION_STANDBY or "
                "WALK_HIGH_MOTION_STANDBY or WALK_LOW"
            )
        # Entering an already-running WALK_LOW policy is an attach operation.
        # Its LowCmd writer is expected to remain active, so waiting for a
        # quiet window would make the intended overlay impossible.  The
        # initial transition still requires quiet ownership before the vendor
        # mode change is requested.
        if not already_active:
            self._backend.require_quiet(3)
        before = self._backend.snapshot()
        _require_safe(
            before,
            profile=self._execution_profile,
            allow_other_writer=already_active and mode == "walk_low",
        )
        if already_active and before.get("mode") != active_mode:
            raise RuntimeError(f"robot left {active_mode} while attaching")
        if before.get("mode") not in allowed_prepare_modes:
            raise RuntimeError(
                "prepare requires STOP or HIGH_MOTION_STANDBY or "
                "WALK_HIGH_MOTION_STANDBY or WALK_LOW"
            )
        self._needs_hold = True
        self._hold_done = False
        try:
            if not already_active:
                # initialize() may already have established fresh, completed
                # HOME. Starting the preset again can leave the controller's
                # internal motion active after motionProgress has already
                # reported 1, so an immediate LOW request is rejected as
                # "Motion is currently in progress". Only request HOME when
                # telemetry does not already prove it complete.
                if not self._home_confirmed(before):
                    home_response_at = self._backend.command("home")
                    self._backend.wait_home(after=home_response_at)
                _require_safe(
                    self._backend.snapshot(),
                    profile=self._execution_profile,
                )
                if mode == "low":
                    self._backend.command("low")
                    self._backend.wait_low(2)
                else:
                    standby_response_at = self._backend.command("standby")
                    self._backend.wait_walk_standby(after=standby_response_at)
                    self._backend.command("walk")
                    self._backend.wait_walk_low(2)
            _require_safe(
                self._backend.snapshot(),
                mode=active_mode,
                profile=self._execution_profile,
                allow_other_writer=mode == "walk_low",
            )
        except BaseException:
            self._hold_once()
            raise
        self._prepared = True
        self._prepared_mode = mode
        return self.status()

    def _motion_safety_layer(self) -> SafetyLayer:
        if self._safety_layer is None:
            if self.safety_name == "pyroki":
                self._safety_layer = make_safety_layer(
                    "pyroki",
                    collision_margin_m=self.safety_collision_margin_m,
                )
            else:
                lower, upper = _limits_for_modes(self.kinematic_modes)
                self._safety_layer = JointLimitSafetyLayer(
                    lower=lower,
                    upper=upper,
                )
        return self._safety_layer

    def motion(self, *, gains=None, duration_unit=None, safety=None,
               tracking_error_gate=True, sender_gap_gate=True, boundary_policy=None,
               owned_joints=None, initial_position_source="command", hoist_leg_hold=False,
               exit_policy="hold"):
        """Create a guarded LowCmd session.

        ``sender_gap_gate=False`` records sender gaps in the motion trace
        without aborting on the 100 ms threshold. Fresh telemetry and all
        other guards remain required; this does not repair scheduling delays.

        ``initial_position_source="measured"`` starts in each axis's configured
        motor/joint feedback space. LOW captures all axes; WALK_LOW captures
        only owned axes and preserves the policy frame for every other axis.
        This does not disable PD control or trajectory/telemetry checks.

        ``safety`` defaults to the robot configuration.  Set it to
        ``"none"`` for an explicit no-op optional layer; manufacturer scalar
        and parallel-link command preflight checks remain mandatory.
        ``guard_mode="research"`` keeps those hard checks but records ordinary
        tracking/drift excursions as warnings until their derived absolute
        ceiling is reached.
        ``boundary_policy="truncate"`` is opt-in trajectory projection for
        safety reports that explicitly mark a collision boundary as recoverable.
        ``boundary_policy="project"`` also projects recoverable manufacturer
        limit/safe-set targets to the last valid interior point.  The default
        remains ``"reject"``.

        In ``WALK_LOW`` the default ownership is the configured arm scope.
        The latest policy frame is preserved for every non-owned axis and only
        the owned axes are overlaid by this session.  Pass ``owned_joints="all"``
        only when deliberately taking full-frame authority.

        ``exit_policy="release_overlay"`` is WALK_LOW-only.  It drops this
        process's arm-overlay publisher without sending the global Joint Hold
        service, but only after the backend confirms that an external policy
        LowCmd frame is still fresh.  The default remains ``"hold"``.
        """
        if not self._prepared or self._hold_done:
            raise RuntimeError(
                "call prepare(mode='low' or 'walk_low') before motion"
            )
        merged_gains = _merge_gains(self._gain_overrides, _normalise_gains(gains))
        selected_unit = _normalise_duration_unit(
            self.duration_unit if duration_unit is None else duration_unit)
        selected_boundary_policy = _normalise_boundary_policy(
            self.boundary_policy if boundary_policy is None else boundary_policy
        )
        selected_safety = self._motion_safety_layer() if safety is None else safety
        if isinstance(selected_safety, str):
            selected_safety = selected_safety.strip().lower()
            if selected_safety == "none":
                selected_safety = NoSafetyLayer()
            elif selected_safety == "limits":
                lower, upper = _limits_for_modes(self.kinematic_modes)
                selected_safety = JointLimitSafetyLayer(lower=lower, upper=upper)
            elif selected_safety == "pyroki":
                if self.kinematic_modes != (1, 1, 1, 1, 1):
                    raise ValueError(
                        "safety='pyroki' requires kinematic_modes=[1, 1, 1, 1, 1]"
                    )
                selected_safety = make_safety_layer(
                    selected_safety,
                    collision_margin_m=self.safety_collision_margin_m,
                )
            else:
                selected_safety = make_safety_layer(
                    selected_safety,
                    collision_margin_m=self.safety_collision_margin_m,
                )
        if not all(callable(getattr(selected_safety, name, None)) for name in ("warmup", "check", "validate")):
            raise TypeError("safety layer must provide warmup(), check(), and validate()")
        selected_owned_joints = _normalise_owned_joints(
            owned_joints,
            default=(
                self.walk_low_owned_joints
                if self._prepared_mode == "walk_low" else ALL_INDICES
            ),
        )
        return Motion(
            self,
            gains=merged_gains,
            duration_unit=selected_unit,
            gain_profile=self.gain_profile,
            guard_mode=self.guard_mode,
            research_abort_multiplier=self.research_abort_multiplier,
            safe_set_coefficient=self.safe_set_coefficient,
            boundary_policy=selected_boundary_policy,
            kinematic_modes=self.kinematic_modes,
            safety_layer=selected_safety,
            max_session_excursion_rad=self.max_session_excursion_rad,
            tracking_error_limit_rad=self.tracking_error_limit_rad,
            tracking_error_gate=tracking_error_gate,
            sender_gap_gate=sender_gap_gate,
            fixed_axis_drift_limit_rad=self.fixed_axis_drift_limit_rad,
            fixed_axis_drift_limits={
                URDF_JOINT_NAMES[axis]: limit
                for axis, limit in self.fixed_axis_drift_limits.items()
            },
            owned_joints=selected_owned_joints,
            max_velocity_rad_s=(
                self.walk_low_max_velocity_rad_s
                if self._prepared_mode == "walk_low"
                else self.max_velocity_rad_s
            ),
            minimum_motion_duration_s=(
                self.walk_low_minimum_motion_duration_s
                if self._prepared_mode == "walk_low"
                else self.minimum_motion_duration_s
            ),
            active_mode=_PREPARE_MODES[self._prepared_mode],
            initial_position_source=initial_position_source,
            hoist_leg_hold=hoist_leg_hold,
            exit_policy=_normalise_exit_policy(exit_policy),
        )

    def _stop_publishing_once(self):
        """Error-path withdrawal, not a claim about manufacturer watchdog behavior."""
        if self._hold_done:return
        self._backend.stop_publishing()
        self._hold_done=True
        self._needs_hold=False
        self._prepared=False
        self._prepared_mode=None

    def _hold_once(self):
        if self._hold_done:
            return
        self._hold_done = True
        try:
            self._backend.hold()
        finally:
            self._needs_hold = False
            self._prepared = False
            self._prepared_mode = None

    def _release_walk_low_overlay_once(self):
        """Return only the arm-overlay publisher to a live WALK_LOW policy.

        This is intentionally narrower than :meth:`hold_position`: no vendor
        control-mode service is sent.  It is valid only while a fresh external
        policy frame is observable; otherwise the caller remains on the normal
        hold path rather than silently leaving an unverified controller active.
        """

        if self._hold_done:
            return
        if not self._prepared or self._prepared_mode != "walk_low":
            raise RuntimeError("release_overlay requires prepared WALK_LOW")
        state = self._backend.snapshot()
        _require_safe(
            state,
            mode="WALK_LOW",
            profile=self._execution_profile,
            allow_other_writer=True,
        )
        age = state.get("external_lowcmd_age_s")
        if (
            not state.get("other_writer")
            or not isinstance(state.get("external_lowcmd"), Mapping)
            or not _finite_real(age)
            or float(age) > self.writer_quiet_s
        ):
            raise RuntimeError(
                "release_overlay requires a fresh external WALK_LOW policy frame"
            )
        release = getattr(self._backend, "release_overlay", None)
        if not callable(release):
            raise RuntimeError("backend does not support WALK_LOW overlay release")
        release()
        self._hold_done = True
        self._needs_hold = False
        self._prepared = False
        self._prepared_mode = None


from .motion import Motion
