"""High-level lifecycle and bounded first-motion implementation."""

import copy
import math
from collections.abc import Mapping
import numbers
import time

from .backend import BackendCapabilities, ExecutionProfile
from .config import load_config
from .joints import (
    JOINT_COUNT,
    JOINT_NAME_TO_INDEX,
    URDF_JOINT_NAMES,
    joint_index,
)
from .manufacturer import (
    JOINT_POSITION_MAX,
    JOINT_POSITION_MIN,
    MANUFACTURER_KD,
    MANUFACTURER_KP,
    MOTOR_POSITION_MAX,
    MOTOR_POSITION_MIN,
)
from .safety import JointLimitSafetyLayer, NoSafetyLayer, SafetyLayer, make_safety_layer
from .safe_set import ManufacturerSafeSet


# All 31 body axes are accepted.  ``joint_index`` also accepts the legacy
# left_/right_ compatibility spellings and the manufacturer's SDK names.
_SUPPORTED_JOINTS = JOINT_NAME_TO_INDEX
_DURATION_FACTORS = {"s": 1.0, "ms": 1e-3}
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


def _require_safe(state, *, mode=None, profile=ExecutionProfile.REAL):
    if not state.get("fresh"):
        raise RuntimeError("fresh telemetry required")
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
    if state.get("other_writer"):
        raise RuntimeError("another LowCmd writer is active")
    if mode is not None and state.get("mode") != mode:
        raise RuntimeError(f"robot must be in {mode}")


_BACKEND_FOR_PROFILE = {
    ExecutionProfile.REAL: "manufacturer_sdk",
    ExecutionProfile.SIM: "manufacturer_sim",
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
                "backend_kind must be 'manufacturer_sdk' or 'manufacturer_sim'"
            )
        selected_backend = backend_kind
    expected_backend = _BACKEND_FOR_PROFILE[profile]
    if selected_backend not in set(_BACKEND_FOR_PROFILE.values()):
        raise ValueError(
            "backend_kind must be 'manufacturer_sdk' or 'manufacturer_sim'"
        )
    if selected_backend != expected_backend:
        raise ValueError(
            f"execution profile {profile.value!r} requires backend "
            f"{expected_backend!r}"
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


class Robot:
    """IGRIS-C connection whose context entry is observation-only.

    ``Robot`` owns the lifecycle policy while :class:`SdkBackend` owns the
    manufacturer message objects.  Supplying a backend remains supported for
    offline tests and future transports.
    """

    def __init__(self, name="IG17", *, namespace=None, domain_id=None,
                 cyclonedds_xml=None, status_url=None, websocket_url=None,
                 service_timeout_ms=None, backend=None, config=None, gains=None,
                 execution_profile=None, backend_kind=None,
                 duration_unit=None, control_rate_hz=None,
                 gain_profile=None, safety=None,
                 safety_collision_margin_m=None, kinematic_modes=None,
                 max_velocity_rad_s=None, max_session_excursion_rad=None,
                 minimum_motion_duration_s=None, tracking_error_limit_rad=None,
                 fixed_axis_drift_limit_rad=None, record_path=None,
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
        self.control_rate_hz = _normalise_positive(
            control_rate_hz
            if control_rate_hz is not None
            else motion_config.get("control_rate_hz"),
            "control_rate_hz",
            default=100.0,
        )
        self.gain_profile = _normalise_gain_profile(
            gain_profile if gain_profile is not None
            else motion_config.get("gain_profile", "live")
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
        self.writer_quiet_s = float(robot_config.get("writer_quiet_s", 3.0))
        if backend is None:
            backend_options = {
                "record_path": record_path,
                "record_metadata": record_metadata,
                "record_queue_size": record_queue_size,
            }
            if self._execution_profile is ExecutionProfile.REAL:
                from .sdk_backend import SdkBackend
                backend = SdkBackend(
                    namespace=self.namespace,
                    domain_id=self.domain_id,
                    cyclonedds_xml=self.cyclonedds_xml,
                    status_url=self.status_url,
                    service_timeout_ms=self.service_timeout_ms,
                    stale_after_s=self.stale_after_s,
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
                from .sim_backend import ManufacturerSimBackend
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
        self._needs_hold = False
        self._hold_done = False
        self._bootstrapped = False
        self._last_initialize_actions = []

    def __enter__(self):
        self._backend.connect()
        self._connected = True
        return self

    def __exit__(self, exc_type, exc, traceback):
        try:
            if self._needs_hold and not self._hold_done:
                self._hold_once()
        finally:
            self._backend.close()
            self._connected = False
        return False

    def status(self):
        state = copy.deepcopy(self._backend.snapshot())
        state.update(robot=self.name, namespace=self.namespace,
                     domain_id=self.domain_id, prepared=self._prepared,
                     profile=self._execution_profile.value,
                     environment=state.get("environment"),
                     services_emulated=self._capabilities.services_emulated,
                     backend_kind=self.backend_kind,
                     bootstrapped=self._bootstrapped,
                     initialization_actions=list(self._last_initialize_actions),
                     duration_unit=self.duration_unit,
                     control_rate_hz=self.control_rate_hz,
                     gain_profile=self.gain_profile,
                     kinematic_modes=list(self.kinematic_modes),
                     safety=self.safety_name,
                     safety_collision_margin_m=self.safety_collision_margin_m,
                     max_velocity_rad_s=self.max_velocity_rad_s,
                     max_session_excursion_rad=self.max_session_excursion_rad,
                     minimum_motion_duration_s=self.minimum_motion_duration_s,
                     tracking_error_limit_rad=self.tracking_error_limit_rad,
                     fixed_axis_drift_limit_rad=self.fixed_axis_drift_limit_rad,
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

    def prepare(self, *, mode="low"):
        if not self._connected:
            raise RuntimeError("Robot context is not connected")
        if mode != "low":
            raise ValueError("the initial API supports only mode='low'")
        before = self._backend.snapshot()
        _require_safe(before, profile=self._execution_profile)
        if before.get("mode") not in ("STOP", "HIGH_MOTION_STANDBY"):
            raise RuntimeError("prepare requires STOP or HIGH_MOTION_STANDBY")
        self._backend.require_quiet(3)
        before = self._backend.snapshot()
        _require_safe(before, profile=self._execution_profile)
        if before.get("mode") not in ("STOP", "HIGH_MOTION_STANDBY"):
            raise RuntimeError("prepare requires STOP or HIGH_MOTION_STANDBY")
        self._needs_hold = True
        self._hold_done = False
        try:
            # initialize() may already have established fresh, completed HOME.
            # Starting the preset again can leave the controller's internal
            # motion active after motionProgress has already reported 1, so an
            # immediate LOW request is rejected as "Motion is currently in
            # progress". Only request HOME when telemetry does not already
            # prove it complete.
            if not self._home_confirmed(before):
                home_response_at = self._backend.command("home")
                self._backend.wait_home(after=home_response_at)
            _require_safe(
                self._backend.snapshot(), mode="HIGH_MOTION_STANDBY",
                profile=self._execution_profile,
            )
            self._backend.command("low")
            self._backend.wait_low(2)
            _require_safe(
                self._backend.snapshot(), mode="LOW",
                profile=self._execution_profile,
            )
        except BaseException:
            self._hold_once()
            raise
        self._prepared = True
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
               tracking_error_gate=True):
        """Create a guarded LowCmd session.

        ``safety`` defaults to the robot configuration.  Set it to
        ``"none"`` for an explicit no-op optional layer; manufacturer scalar
        and parallel-link command preflight checks remain mandatory.
        """
        if not self._prepared or self._hold_done:
            raise RuntimeError("call prepare(mode='low') before motion")
        merged_gains = _merge_gains(self._gain_overrides, _normalise_gains(gains))
        selected_unit = _normalise_duration_unit(
            self.duration_unit if duration_unit is None else duration_unit)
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
        return Motion(
            self,
            gains=merged_gains,
            duration_unit=selected_unit,
            control_rate_hz=self.control_rate_hz,
            gain_profile=self.gain_profile,
            kinematic_modes=self.kinematic_modes,
            safety_layer=selected_safety,
            max_velocity_rad_s=self.max_velocity_rad_s,
            max_session_excursion_rad=self.max_session_excursion_rad,
            minimum_motion_duration_s=self.minimum_motion_duration_s,
            tracking_error_limit_rad=self.tracking_error_limit_rad,
            tracking_error_gate=tracking_error_gate,
            fixed_axis_drift_limit_rad=self.fixed_axis_drift_limit_rad,
        )

    def _hold_once(self):
        if self._hold_done:
            return
        self._hold_done = True
        try:
            self._backend.hold()
        finally:
            self._needs_hold = False
            self._prepared = False


class Motion:
    """A guarded 31-axis position session that returns authority with Hold."""

    @classmethod
    def walk_low(cls, backend, *, gains, safety, command_waist=True,
                 max_velocity_rad_s=0.5, tracking_error_limit_rad=0.5):
        """Attach to an existing WALK_LOW stream, without lifecycle services.

        Uses the supplied upper-body transport; its release must retain the
        last valid hold. The LOW lifecycle and its full-body session are unchanged.
        """
        from .walk_motion import WalkLowMotion
        return WalkLowMotion(backend, gains=gains, safety=safety,
            command_waist=command_waist, max_velocity_rad_s=max_velocity_rad_s,
            tracking_error_limit_rad=tracking_error_limit_rad)


    def __init__(
        self,
        robot,
        *,
        gains=None,
        duration_unit="s",
        control_rate_hz=100.0,
        gain_profile="live",
        kinematic_modes=(0, 0, 0, 0, 0),
        safety_layer=None,
        max_velocity_rad_s=0.5,
        max_session_excursion_rad=None,
        minimum_motion_duration_s=3.0,
        tracking_error_limit_rad=0.15,
        tracking_error_gate=True,
        fixed_axis_drift_limit_rad=0.05,
    ):
        self._robot = robot
        self._backend = robot._backend
        self._execution_profile = robot._execution_profile
        self._entered = False
        self._start_q = None
        self._current_q = None
        self._start_motor_q = None
        self._start_joint_q = None
        self._kp = None
        self._kd = None
        self._last_publish = None
        self._gain_overrides = gains or {}
        self._duration_unit = _normalise_duration_unit(duration_unit)
        self._control_rate_hz = _normalise_positive(
            control_rate_hz, "control_rate_hz", default=100.0
        )
        self._control_period_s = 1.0 / self._control_rate_hz
        self._gain_profile = _normalise_gain_profile(gain_profile)
        self._kinematic_modes = _normalise_kinematic_modes(kinematic_modes)
        default_lower, default_upper = _limits_for_modes(self._kinematic_modes)
        self._safety_layer = safety_layer or JointLimitSafetyLayer(
            lower=default_lower,
            upper=default_upper,
        )
        # Keep the manufacturer's pairwise parallel-link safe sets separate
        # from the optional FK/collision layer.  They are mandatory command
        # preflight checks for every configured kinematic mode.
        self._manufacturer_safe_set = ManufacturerSafeSet()
        self._max_velocity_rad_s = _normalise_positive(
            max_velocity_rad_s,
            "max_velocity_rad_s",
            default=0.5,
        )
        self._max_session_excursion_rad = _normalise_nonnegative_or_none(
            max_session_excursion_rad,
            "max_session_excursion_rad",
        )
        self._minimum_motion_duration_s = _normalise_positive(
            minimum_motion_duration_s,
            "minimum_motion_duration_s",
            default=3.0,
        )
        self._tracking_error_limit_rad = _normalise_positive(
            tracking_error_limit_rad, "tracking_error_limit_rad", default=0.15,
        )
        if not isinstance(tracking_error_gate, bool):
            raise TypeError("tracking_error_gate must be bool")
        self._tracking_error_gate = tracking_error_gate
        self._fixed_axis_drift_limit_rad = _normalise_positive(
            fixed_axis_drift_limit_rad, "fixed_axis_drift_limit_rad", default=0.05,
        )
        self._live_kp = None
        self._live_kd = None
        self._command_reference_q = None
        self._session_axes = set()
        self.trace = []
        self._segment_index = 0

    def __enter__(self):
        state = self._backend.snapshot()
        _require_safe(
            state, mode="LOW", profile=self._execution_profile
        )
        self._backend.require_quiet(3)
        state = self._backend.snapshot()
        _require_safe(
            state, mode="LOW", profile=self._execution_profile
        )
        if state.get("input_lowcmd_hz") != 0:
            raise RuntimeError("controller already reports LowCmd input")
        warmup_q = _initial_command_position(state, self._kinematic_modes)
        if self._gain_profile == "manufacturer":
            self._kp = list(MANUFACTURER_KP)
            self._kd = list(MANUFACTURER_KD)
        else:
            self._kp = list(_finite_vector(state.get("kp"), "kp", positive=True))
            self._kd = list(_finite_vector(state.get("kd"), "kd", positive=True))
        for joint, gain_pair in self._gain_overrides.items():
            axis = joint_index(joint)
            if "kp" in gain_pair:
                self._kp[axis] = gain_pair["kp"]
            if "kd" in gain_pair:
                self._kd[axis] = gain_pair["kd"]
        # Compile/validate the optional FK layer before acquiring the live
        # publisher.  A slow first JAX call therefore cannot create a partial
        # LowCmd session.
        warmup_report = self._safety_layer.warmup(warmup_q)
        if getattr(warmup_report, "accepted", True) is False:
            reasons = ", ".join(getattr(warmup_report, "reasons", ()))
            raise RuntimeError("safety warmup rejected current target" + (f": {reasons}" if reasons else ""))
        # A first PyRoki/JAX FK call can take about a second.  During that
        # time the controller may refresh its command target even though no
        # LowCmd writer is active.  Re-snapshot only after warm-up so the
        # fixed-axis drift guard compares against the command that will
        # actually be streamed, rather than a stale pre-warm-up value.
        state = self._backend.snapshot()
        _require_safe(
            state, mode="LOW", profile=self._execution_profile
        )
        if state.get("input_lowcmd_hz") != 0:
            raise RuntimeError("controller already reports LowCmd input")
        self._start_q = _initial_command_position(state, self._kinematic_modes)
        # The deployed controller can report its own saturated limit target one
        # encoder tick outside the decimal YAML limit (observed knee target near
        # zero). Snap only this acquired origin by at most 2 mrad; requested
        # motion endpoints still use the exact deployed limits below.
        for axis, value in enumerate(self._start_q):
            lower, upper = _limits_for_axis(axis, self._kinematic_modes)
            if lower - 0.002 <= value < lower:
                self._start_q[axis] = lower
            elif upper < value <= upper + 0.002:
                self._start_q[axis] = upper
        # Validate the measured command origin before acquiring authority.
        # Otherwise a stale/out-of-range controller target could become the
        # first LowCmd sample even when the requested endpoint is valid.
        self._validate_target(self._start_q)
        self._current_q = list(self._start_q)
        self._start_motor_q = _finite_vector(state.get("motor_q"), "motor q")
        self._start_joint_q = _finite_vector(state.get("joint_q"), "joint q")
        self._live_kp = _finite_vector(state.get("kp"), "kp", positive=True)
        self._live_kd = _finite_vector(state.get("kd"), "kd", positive=True)
        command_reference = state.get("command_q")
        self._command_reference_q = (
            None
            if command_reference is None
            else _finite_vector(command_reference, "controller command q")
        )
        if self._gain_profile != "manufacturer":
            self._kp = list(self._live_kp)
            self._kd = list(self._live_kd)
        for joint, gain_pair in self._gain_overrides.items():
            axis = joint_index(joint)
            if "kp" in gain_pair:
                self._kp[axis] = gain_pair["kp"]
            if "kd" in gain_pair:
                self._kd[axis] = gain_pair["kd"]
        self._backend.acquire()
        acquired = self._backend.snapshot()
        _require_safe(
            acquired, mode="LOW", profile=self._execution_profile
        )
        if self._command_reference_q is not None and acquired.get("command_q") is not None:
            acquired_command = _finite_vector(
                acquired.get("command_q"), "controller command q"
            )
            if max(
                abs(after - before)
                for after, before in zip(acquired_command, self._command_reference_q)
            ) > 1e-4:
                raise RuntimeError("controller command changed before first publish")
        self._check_live_gains(acquired)
        self._entered = True
        return self

    def __exit__(self, exc_type, exc, traceback):
        self._robot._hold_once()
        self._entered = False
        return False

    def move_by(self, changes, *, unit="rad", duration=3, duration_unit=None):
        self._require_entered()
        deltas = self._joint_values(changes, unit, "joint delta")
        target = list(self._current_q)
        for axis, delta in deltas.items():
            target[axis] += delta
        self._validate_target(target)
        self._stream(target, self._duration(
            duration, minimum=self._minimum_motion_duration_s,
            unit=duration_unit,
        ))

    def servo(self, targets, *, unit="rad", duration=3, duration_unit=None,
              rebase_from_state=False):
        """Servo to an absolute target over a smooth position trajectory.

        Values use canonical PyRoki/URDF joint names (or the compatibility
        aliases accepted by :func:`joint_index`).  The configured
        ``kinematic_modes`` determines whether each parallel-link group is
        interpreted as MS or PJS by the vendor controller.
        It is a position-target servo trajectory; it does not toggle torque.
        """
        self._require_entered()
        target = list(self._current_q)
        if hasattr(targets, "q_sdk"):
            targets = targets.q_sdk
        if isinstance(targets, Mapping):
            values = self._joint_values(targets, unit, "joint target")
        else:
            if unit != "rad":
                raise ValueError("a full 31-axis target vector must use unit='rad'")
            try:
                vector = list(targets)
            except TypeError as exc:
                raise ValueError(
                    "servo targets must be a joint mapping, IK result, or 31-axis vector"
                ) from exc
            if len(vector) != JOINT_COUNT or any(not _finite_real(value) for value in vector):
                raise ValueError("servo target vector must contain 31 finite values")
            values = {axis: float(value) for axis, value in enumerate(vector)}
        for axis, value in values.items():
            target[axis] = value
        self._validate_target(target)
        origin = None
        if rebase_from_state:
            state = self._backend.snapshot()
            _require_safe(
                state, mode="LOW", profile=self._execution_profile
            )
            motor_q = _finite_vector(state.get("motor_q"), "motor q")
            joint_q = _finite_vector(state.get("joint_q"), "joint q")
            origin = list(self._current_q)
            for axis in values:
                origin[axis] = (
                    motor_q[axis]
                    if _uses_motor_space(axis, self._kinematic_modes)
                    else joint_q[axis]
                )
        self._stream(target, self._duration(
            duration, minimum=self._minimum_motion_duration_s,
            unit=duration_unit,
        ), origin=origin)

    def wait(self, duration, *, duration_unit=None):
        self._require_entered()
        self._stream(self._current_q,
                     self._duration(duration, minimum=0.01, unit=duration_unit))

    def return_to_start(self, *, duration=3, duration_unit=None):
        self._require_entered()
        self._stream(self._start_q, self._duration(
            duration, minimum=self._minimum_motion_duration_s,
            unit=duration_unit,
        ))

    def _duration(self, value, *, minimum, unit=None):
        selected_unit = _normalise_duration_unit(
            self._duration_unit if unit is None else unit)
        if not _finite_real(value) or float(value) < 0:
            raise ValueError(f"duration must be a finite non-negative number in {selected_unit}")
        seconds = float(value) * _DURATION_FACTORS[selected_unit]
        if seconds < minimum:
            raise ValueError(f"duration must be at least {minimum:g} seconds")
        return seconds

    def _joint_values(self, values, unit, label):
        if not isinstance(values, Mapping) or not values:
            raise ValueError(
                "joint values must map one or more IGRIS-C joint names"
            )
        if unit not in ("rad", "deg"):
            raise ValueError("unit must be 'rad' or 'deg'")
        result = {}
        for joint, value in values.items():
            try:
                axis = joint_index(joint)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"unsupported joint: {joint!r}") from exc
            if not _finite_real(value):
                raise ValueError(f"{label} for {joint} must be finite")
            result[axis] = math.radians(value) if unit == "deg" else float(value)
        return result

    def _validate_target(self, target):
        if len(target) != JOINT_COUNT or any(not _finite_real(value) for value in target):
            raise ValueError("joint target must contain 31 finite values")
        for axis, value in enumerate(target):
            lower, upper = _limits_for_axis(axis, self._kinematic_modes)
            if value < lower - 1e-9:
                raise ValueError(
                    f"{URDF_JOINT_NAMES[axis]} target is below deployed limit"
                )
            if value > upper + 1e-9:
                raise ValueError(
                    f"{URDF_JOINT_NAMES[axis]} target exceeds deployed limit"
                )
            if (
                self._max_session_excursion_rad is not None
                and abs(value - self._start_q[axis]) > self._max_session_excursion_rad + 1e-12
            ):
                raise ValueError(
                    f"{URDF_JOINT_NAMES[axis]} session excursion exceeds configured limit"
                )
        reasons = self._manufacturer_safe_set.check(target, self._kinematic_modes)
        if reasons:
            raise ValueError("manufacturer safe-set rejected target: " + "; ".join(reasons))

    def _check_live_gains(self, state):
        live_kp = _finite_vector(state.get("kp"), "live kp", positive=True)
        live_kd = _finite_vector(state.get("kd"), "live kd", positive=True)
        # The controller telemetry is float32 while the Python configuration
        # is float64.  Compare numerically so 0.1 vs 0.10000000149011612 is
        # treated as serialization noise, while meaningful gain edits still
        # trip the guard.
        def matches(actual, expected):
            return all(
                math.isclose(value, reference, rel_tol=1e-7, abs_tol=1e-6)
                for value, reference in zip(actual, expected)
            )

        allowed_kp = (self._live_kp, self._kp) if (
            self._gain_profile == "live" or self._gain_overrides
        ) else (self._kp,)
        allowed_kd = (self._live_kd, self._kd) if (
            self._gain_profile == "live" or self._gain_overrides
        ) else (self._kd,)
        if not any(matches(live_kp, expected) for expected in allowed_kp):
            raise RuntimeError("motor gains changed during motion")
        if not any(matches(live_kd, expected) for expected in allowed_kd):
            raise RuntimeError("motor gains changed during motion")

    def _require_entered(self):
        if not self._entered:
            raise RuntimeError("Motion must be used as a context manager")

    def _stream(self, target, duration, *, origin=None):
        self._segment_index += 1
        segment = self._segment_index
        origin = list(self._current_q) if origin is None else list(origin)
        moving_axes = tuple(axis for axis in range(JOINT_COUNT)
                            if abs(target[axis] - origin[axis]) > 1e-12)
        max_path_velocity = 1.875
        for axis in moving_axes:
            required = max_path_velocity * abs(target[axis] - origin[axis]) / duration
            if required > self._max_velocity_rad_s + 1e-12:
                raise ValueError(
                    f"{URDF_JOINT_NAMES[axis]} trajectory exceeds "
                    f"{self._max_velocity_rad_s:g} rad/s velocity limit"
                )
        self._validate_target(target)
        self._session_axes.update(moving_axes)
        moving_axis_names = {axis: URDF_JOINT_NAMES[axis] for axis in moving_axes}
        # Once an axis has been commanded in this session, its command is
        # allowed to differ from the original snapshot (for example while
        # ``wait()`` holds the reached target). Every other axis remains frozen.
        fixed_indices = tuple(i for i in range(31) if i not in self._session_axes)
        started = self._backend.clock()
        deadline = started
        while True:
            self._backend.sleep_until(deadline)
            now = self._backend.clock()
            sender_gap_limit_s = max(0.05, 5.0 * self._control_period_s)
            if (
                self._last_publish is not None
                and now - self._last_publish > sender_gap_limit_s
            ):
                raise RuntimeError(
                    "LowCmd sender gap exceeded "
                    f"{sender_gap_limit_s * 1000:g} ms"
                )
            state = self._backend.snapshot()
            _require_safe(
                state, mode="LOW", profile=self._execution_profile
            )
            motor_q = _finite_vector(state.get("motor_q"), "motor q")
            joint_q = _finite_vector(state.get("joint_q"), "joint q")
            fixed_drift = max(
                abs(
                    (motor_q[i] - self._start_motor_q[i])
                    if _uses_motor_space(i, self._kinematic_modes)
                    else (joint_q[i] - self._start_joint_q[i])
                )
                for i in fixed_indices
            )
            if fixed_drift > self._fixed_axis_drift_limit_rad:
                raise RuntimeError(
                    "an uncommanded motor drifted beyond the configured limit"
                )
            elapsed = max(0.0, now - started)
            u = (
                1.0
                if now >= started + duration - 1e-12
                else elapsed / duration
            )
            blend = 10*u**3 - 15*u**4 + 6*u**5
            q = [a + blend*(b-a) for a, b in zip(origin, target)]
            # Check the exact sample that is about to be published.  The
            # quintic blend is monotonic, but keeping the guard at the final
            # publish boundary makes the manufacturer limit contract
            # explicit and protects future trajectory changes.
            self._validate_target(q)
            for axis in moving_axes:
                feedback_q = (
                    motor_q[axis]
                    if _uses_motor_space(axis, self._kinematic_modes)
                    else joint_q[axis]
                )
                if (
                    self._tracking_error_gate
                    and abs(feedback_q - q[axis]) > self._tracking_error_limit_rad
                ):
                    raise RuntimeError(
                        f"{moving_axis_names[axis]} tracking error exceeded "
                        f"{self._tracking_error_limit_rad:g} rad"
                    )
            safety_report = self._safety_layer.validate(q)
            if getattr(safety_report, "accepted", True) is False:
                reasons = ", ".join(getattr(safety_report, "reasons", ()))
                raise RuntimeError("safety layer rejected target" + (f": {reasons}" if reasons else ""))
            self._check_live_gains(state)
            self._backend.publish({
                "q": q,
                "dq": [0.0] * 31,
                "tau": [0.0] * 31,
                "kp": list(self._kp),
                "kd": list(self._kd),
                "kinematic_modes": list(self._kinematic_modes),
            })
            self._last_publish = self._backend.clock()
            self.trace.append({
                "segment": segment,
                "t": now - started,
                "q_cmd": list(q),
                "motor_q": list(motor_q),
                "joint_q": list(joint_q),
                "motor_dq": list(_finite_vector(state.get("motor_dq"), "motor dq")),
            })
            if u >= 1.0:
                break
            next_tick = math.floor(
                (elapsed + 1e-12) / self._control_period_s
            ) + 1
            next_deadline = started + next_tick * self._control_period_s
            while next_deadline <= now:
                next_tick += 1
                next_deadline = started + next_tick * self._control_period_s
            deadline = min(
                started + duration,
                next_deadline,
            )
        self._current_q = list(target)
