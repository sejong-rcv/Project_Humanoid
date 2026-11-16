"""Guarded motion session implementation."""

import copy
import math
import time
from collections.abc import Mapping

from .joints import ALL_INDICES, JOINT_COUNT, URDF_JOINT_NAMES, joint_index
from ..robot_spec.limits import MANUFACTURER_KD, MANUFACTURER_KP
from ..safety.safe_set import ManufacturerSafeSet
from ..safety.layers import JointLimitSafetyLayer, SafetyViolation
from .robot import (
    _DURATION_FACTORS,
    _PARALLEL_GROUP_AXES,
    _finite_real,
    _finite_vector,
    _initial_command_position,
    _limits_for_axis,
    _limits_for_modes,
    _normalise_boundary_policy,
    _normalise_duration_unit,
    _normalise_exit_policy,
    _normalise_fixed_axis_drift_limits,
    _normalise_gain_profile,
    _normalise_guard_mode,
    _normalise_kinematic_modes,
    _normalise_nonnegative_or_none,
    _normalise_owned_joints,
    _normalise_positive,
    _normalise_research_abort_multiplier,
    _normalise_safe_set_coefficient,
    _require_safe,
    _uses_motor_space,
)
class Motion:
    """A guarded 31-axis position session that returns authority with Hold.

    In ``research`` guard mode, the configured tracking and fixed-axis drift
    limits are warning thresholds.  Their multiplied absolute ceilings remain
    hard stops and every warning is retained in :attr:`warning_events`.
    """

    def __init__(
        self,
        robot,
        *,
        gains=None,
        duration_unit="s",
        gain_profile="live",
        guard_mode="strict",
        research_abort_multiplier=2.0,
        safe_set_coefficient=0.95,
        boundary_policy="reject",
        kinematic_modes=(0, 0, 0, 0, 0),
        safety_layer=None,
        max_velocity_rad_s=0.5,
        max_session_excursion_rad=None,
        minimum_motion_duration_s=3.0,
        tracking_error_limit_rad=0.15,
        tracking_error_gate=True,
        sender_gap_gate=True,
        fixed_axis_drift_limit_rad=0.05,
        fixed_axis_drift_limits=None,
        owned_joints=None,
        active_mode="LOW",
        initial_position_source="command",
        hoist_leg_hold=False,
        exit_policy="hold",
    ):
        self._robot = robot
        self._backend = robot._backend
        self._execution_profile = robot._execution_profile
        if active_mode not in {"LOW", "WALK_LOW"}:
            raise ValueError("active_mode must be 'LOW' or 'WALK_LOW'")
        self._active_mode = active_mode
        if initial_position_source not in ("command", "measured"):
            raise ValueError("initial_position_source must be command or measured")
        self._initial_position_source = initial_position_source
        self._owned_axes = set(
            _normalise_owned_joints(
                owned_joints,
                default=("arms",) if active_mode == "WALK_LOW" else ALL_INDICES,
            )
        )
        self._overlay_external_command = active_mode == "WALK_LOW"
        self._exit_policy = _normalise_exit_policy(exit_policy)
        if self._exit_policy == "release_overlay" and not self._overlay_external_command:
            raise ValueError("exit_policy='release_overlay' requires WALK_LOW")
        self._unchecked_hold_axes = set(range(3,15)) if hoist_leg_hold else set()
        # Hoisted operator experiment: uncommanded waist drift is diagnostic,
        # not an abort that unexpectedly hands authority to Joint Hold.
        self._warning_only_drift_axes = set(range(31)) if hoist_leg_hold else set()
        self._hoist_error_exit_without_hold = bool(hoist_leg_hold)
        if hoist_leg_hold and (active_mode != 'LOW' or initial_position_source != 'measured'
                               or self._owned_axes & self._unchecked_hold_axes):
            raise ValueError('hoist leg hold requires measured LOW and unowned legs')
        self._guard_mode = _normalise_guard_mode(guard_mode)
        self._research_abort_multiplier = _normalise_research_abort_multiplier(
            research_abort_multiplier
        )
        self._safe_set_coefficient = _normalise_safe_set_coefficient(
            safe_set_coefficient
        )
        self._boundary_policy = _normalise_boundary_policy(boundary_policy)
        self._entered = False
        self._truncated = False
        self._start_q = None
        self._current_q = None
        self._start_motor_q = None
        self._start_joint_q = None
        self._kp = None
        self._kd = None
        self._last_publish = None
        self._load_observer = None
        self._tow_load_filter = None
        self._last_sent_q = None
        self._load_observation_context = None
        self._load_observation_sequence = 0
        self.load_observation_errors = 0
        self._gain_overrides = gains or {}
        self._duration_unit = _normalise_duration_unit(duration_unit)
        self._gain_profile = _normalise_gain_profile(gain_profile)
        self._kinematic_modes = _normalise_kinematic_modes(kinematic_modes)
        default_lower, default_upper = _limits_for_modes(self._kinematic_modes)
        self._safety_layer = safety_layer or JointLimitSafetyLayer(
            lower=default_lower,
            upper=default_upper,
        )
        if hoist_leg_hold and not isinstance(self._safety_layer, JointLimitSafetyLayer):
            raise ValueError('hoist leg exclusion supports only the limit safety layer')
        # Keep the manufacturer's pairwise parallel-link safe sets separate
        # from the optional FK/collision layer.  They are mandatory command
        # preflight checks for every configured kinematic mode.
        self._manufacturer_safe_set = ManufacturerSafeSet(
            coefficient=self._safe_set_coefficient
        )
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
        if not isinstance(sender_gap_gate, bool):
            raise TypeError("sender_gap_gate must be bool")
        self._sender_gap_gate = sender_gap_gate
        self._fixed_axis_drift_limit_rad = _normalise_positive(
            fixed_axis_drift_limit_rad, "fixed_axis_drift_limit_rad", default=0.05,
        )
        self._fixed_axis_drift_limits = _normalise_fixed_axis_drift_limits(
            fixed_axis_drift_limits
        )
        self.warning_events = []
        self._active_warning_keys = set()
        self._live_kp = None
        self._live_kd = None
        self._command_reference_q = None
        self._session_axes = set()
        self.trace = []
        self._segment_index = 0
        self.last_result = None
        self._home_waist_reference = None

    def set_home_waist_reference(self, *, roll, pitch):
        """Latch caller-verified HOME PJS references before entering WALK_LOW.

        This does not move the robot or infer HOME from current feedback. Yaw
        ownership is unchanged. Roll/pitch remain unavailable to servo callers.
        """
        if self._entered or self._current_q is not None:
            raise RuntimeError("HOME waist reference must be set before motion entry")
        if self._active_mode != "WALK_LOW" or not getattr(self, '_manufacturer_internal_walk', False):
            raise ValueError("HOME waist reference requires manufacturer-internal WALK_LOW")
        if self._kinematic_modes[0] != 1:
            raise ValueError("HOME waist reference requires PJS waist coordinates")
        if any(not _finite_real(v) for v in (roll, pitch)):
            raise ValueError("HOME waist roll/pitch must be finite radians")
        if self._owned_axes & {1, 2}:
            raise ValueError("HOME-held roll/pitch cannot also be caller-owned")
        for axis, value in zip((1, 2), (roll, pitch)):
            lower, upper = _limits_for_axis(axis, self._kinematic_modes)
            if not lower <= value <= upper:
                raise ValueError("HOME waist reference outside manufacturer scalar limits")
        self._home_waist_reference = (float(roll), float(pitch))

    def _check_home_waist_entry(self, state):
        if self._home_waist_reference is None:
            return
        joint = _finite_vector(state.get("joint_q"), "joint q")
        for axis, target in zip((1, 2), self._home_waist_reference):
            tolerance = self._fixed_axis_drift_limits.get(axis, self._fixed_axis_drift_limit_rad)
            if abs(joint[axis] - target) > tolerance:
                raise RuntimeError(
                    f"HOME waist entry mismatch: {URDF_JOINT_NAMES[axis]} "
                    f"measured={joint[axis]:.6f} reference={target:.6f}; "
                    "restore posture with the manufacturer before attaching; no automatic HOME snap"
                )

    def _initial_position(self, state):
        self._check_home_waist_entry(state)
        if self._initial_position_source == "command":
            q = list(self._base_command(state)["q"])
        else:
            motor = _finite_vector(state.get("motor_q"), "motor q")
            joint = _finite_vector(state.get("joint_q"), "joint q")
            q = list(self._base_command(state)["q"]) if self._overlay_external_command else [0.0]*JOINT_COUNT
            # A measured WALK_LOW start may replace only this session's owned axes.
            axes = self._owned_axes if self._overlay_external_command else range(JOINT_COUNT)
            for i in axes:
                q[i] = motor[i] if _uses_motor_space(i, self._kinematic_modes) else joint[i]
        # Normalize only captured origins, both before warmup and after it.
        # Larger errors and all requested motion targets retain strict limits.
        for axis, value in enumerate(q):
            if axis in self._unchecked_hold_axes:
                continue
            lower, upper = _limits_for_axis(axis, self._kinematic_modes)
            if lower - 0.002 <= value < lower:
                q[axis] = lower
            elif upper < value <= upper + 0.002:
                q[axis] = upper
        return q

    def _base_command(self, state):
        """Return the most recent full command used for WALK_LOW overlay."""

        internal_walk = getattr(self, '_manufacturer_internal_walk', False)
        raw = state.get("external_lowcmd") if self._overlay_external_command and not internal_walk else None
        if isinstance(raw, Mapping) and isinstance(raw.get("command"), Mapping):
            raw = raw["command"]
        raw = raw if isinstance(raw, Mapping) else {}

        command_q = None if internal_walk else raw.get("q", state.get("command_q"))
        if command_q is None:
            command_q = _initial_command_position(state, self._kinematic_modes)
        q = _finite_vector(command_q, "base command q")
        if self._home_waist_reference is not None:
            q[1:3] = self._home_waist_reference
        kp = _finite_vector(raw.get("kp", state.get("kp")), "base kp", positive=True)
        kd = _finite_vector(raw.get("kd", state.get("kd")), "base kd", positive=True)
        modes = raw.get("kinematic_modes", state.get("kinematic_modes"))
        try:
            modes = list(_normalise_kinematic_modes(modes))
        except (TypeError, ValueError):
            modes = list(self._kinematic_modes)
        dq = raw.get("dq", [0.0] * JOINT_COUNT)
        tau = raw.get("tau", [0.0] * JOINT_COUNT)
        return {
            "q": q,
            "dq": _finite_vector(dq, "base dq"),
            "tau": _finite_vector(tau, "base tau"),
            "kp": kp,
            "kd": kd,
            "kinematic_modes": modes,
        }

    def _compose_command(self, state, q):
        """Overlay owned axes on the current policy frame."""

        base = self._base_command(state)
        command = {name: list(values) for name, values in base.items()}
        if self._overlay_external_command and not getattr(self, '_manufacturer_internal_walk', False):
            for axis in self._owned_axes:
                command["q"][axis] = float(q[axis])
                command["dq"][axis] = 0.0
                command["tau"][axis] = 0.0
                command["kp"][axis] = float(self._kp[axis])
                command["kd"][axis] = float(self._kd[axis])
            for group_index, axes in enumerate(_PARALLEL_GROUP_AXES):
                if any(axis in self._owned_axes for axis in axes):
                    command["kinematic_modes"][group_index] = self._kinematic_modes[group_index]
            return command
        command["q"] = list(q)
        command["kp"] = list(self._kp)
        command["kd"] = list(self._kd)
        command["dq"] = [0.0] * JOINT_COUNT
        command["tau"] = [0.0] * JOINT_COUNT
        command["kinematic_modes"] = list(self._kinematic_modes)
        return command

    def set_load_observer(self, observer):
        """Optional nonblocking sink; no command authority. None disables it.

        The sink receives detached prepublication data after publish returns (or
        raises), including local publication outcome. It must never do disk I/O
        or assessment here. Ordinary exceptions are counted and isolated from
        motion; process interrupts propagate.
        """
        self._load_observer = observer
        if hasattr(self._backend, 'load_observation_enabled'):
            self._backend.load_observation_enabled = observer is not None or self._tow_load_filter is not None

    def set_tow_load_filter(self, governor):
        """Opt-in final-sample arm governor; normal TOW3 provenance is required.

        The filter cannot change ownership, gains, command cadence or guards.
        Its result is checked by the same joint/PJS/collision path as any sample.
        """
        if governor is not None and not set(range(15,29)) <= self._owned_axes:
            raise ValueError('TOW3 load filter requires ownership of both arms')
        self._tow_load_filter = governor
        self._last_sent_q = None if self._current_q is None else list(self._current_q)
        if hasattr(self._backend, 'load_observation_enabled'):
            self._backend.load_observation_enabled = governor is not None or self._load_observer is not None

    def _capture_load_observation(self, command, state):
        self._load_observation_sequence += 1
        try:
            raw = copy.deepcopy(state.get('load_observation'))
            captured = self._backend.clock()
            captured_ns = time.monotonic_ns()
            if raw is not None:
                received = raw.get('receive_monotonic_s')
                accepted_age = None if received is None else captured - received
                raw['accepted_age_at_prepublication_s'] = accepted_age
                received_ns = raw.get('host_receive_monotonic_ns')
                raw['age_at_prepublication_s'] = (accepted_age if received_ns is None
                    else (captured_ns - received_ns) / 1e9)
            return dict(
                sequence=self._load_observation_sequence,
                prepublication_monotonic_ns=captured_ns,
                command={key: list(value) for key, value in command.items()},
                raw_state=raw, context=copy.deepcopy(self._load_observation_context),
                owned_axes=sorted(self._owned_axes), active_mode=self._active_mode,
                robot_mode=state.get('mode'), other_writer=state.get('other_writer'),
                observer_errors=self.load_observation_errors)
        except Exception:
            self.load_observation_errors += 1
            return None

    def _deliver_load_observation(self, observer, record, error, result):
        if record is None:
            return
        try:
            record['publication'] = dict(
                success=error is None and result is not False,
                error_type=None if error is None else type(error).__name__,
                returned_monotonic_ns=time.monotonic_ns(),
                meaning='backend publish return only; not receipt or application')
            observer(record)
        except Exception:
            self.load_observation_errors += 1

    def __enter__(self):
        self._robot._error_exit_without_hold=self._hoist_error_exit_without_hold
        state = self._backend.snapshot()
        _require_safe(
            state,
            mode=self._active_mode,
            profile=self._execution_profile,
            allow_other_writer=self._overlay_external_command,
        )
        if not self._overlay_external_command:
            self._backend.require_quiet(3)
        state = self._backend.snapshot()
        _require_safe(
            state,
            mode=self._active_mode,
            profile=self._execution_profile,
            allow_other_writer=self._overlay_external_command,
        )
        if not self._overlay_external_command and state.get("input_lowcmd_hz") != 0:
            raise RuntimeError("controller already reports LowCmd input")
        warmup_q = self._initial_position(state)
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
        warmup_report = self._safety_call("warmup", warmup_q)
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
            state,
            mode=self._active_mode,
            profile=self._execution_profile,
            allow_other_writer=self._overlay_external_command,
        )
        if not self._overlay_external_command and state.get("input_lowcmd_hz") != 0:
            raise RuntimeError("controller already reports LowCmd input")
        self._start_q = self._initial_position(state)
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
        try:
            self._backend.acquire(
                allow_other_writer=self._overlay_external_command
            )
        except TypeError as exc:
            # Preserve compatibility with injected pre-overlay test doubles.
            if "allow_other_writer" not in str(exc):
                raise
            self._backend.acquire()
        acquired = self._backend.snapshot()
        _require_safe(
            acquired,
            mode=self._active_mode,
            profile=self._execution_profile,
            allow_other_writer=self._overlay_external_command,
        )
        self._check_home_waist_entry(acquired)
        if (
            not self._overlay_external_command
            and self._command_reference_q is not None
            and acquired.get("command_q") is not None
        ):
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
        try:
            if exc_type is not None and self._hoist_error_exit_without_hold:
                self._robot._stop_publishing_once()
            elif self._exit_policy == "release_overlay":
                self._robot._release_walk_low_overlay_once()
            else:
                self._robot._hold_once()
        finally:
            self._robot._last_motion_warnings = copy.deepcopy(self.warning_events)
            self._robot._last_motion_result = copy.deepcopy(self.last_result)
            self._entered = False
        return False

    def move_by(self, changes, *, unit="rad", duration=3, duration_unit=None):
        self._require_entered()
        deltas = self._joint_values(changes, unit, "joint delta")
        self._assert_owned_axes(deltas)
        target = list(self._current_q)
        for axis, delta in deltas.items():
            target[axis] += delta
        requested_target = list(target)
        target, projection = self._prepare_target(target, origin=self._current_q)
        return self._stream(target, self._duration(
            duration, minimum=self._minimum_motion_duration_s,
            unit=duration_unit,
        ), requested_target=requested_target, initial_projection=projection)

    def servo(self, targets, *, unit="rad", duration=3, duration_unit=None,
              rebase_from_state=False, interpolation="quintic", velocity_limits=None):
        """Servo to an absolute target over a smooth position trajectory.

        Values use canonical PyRoki/URDF joint names (or the compatibility
        aliases accepted by :func:`joint_index`).  The configured
        ``kinematic_modes`` determines whether each parallel-link group is
        interpreted as MS or PJS by the vendor controller.
        It is a position-target servo trajectory; it does not toggle torque.

        ``linear`` is opt-in for externally rate/acceleration-conditioned
        streaming setpoints. It does not add a stop/start quintic per packet.
        ``velocity_limits`` supplies explicit per-owned-axis rad/s limits;
        unspecified axes retain the session limit. All publish guards remain.
        """
        self._require_entered()
        target = list(self._current_q)
        if hasattr(targets, "q_sdk"):
            targets = targets.q_sdk
        if isinstance(targets, Mapping):
            values = self._joint_values(targets, unit, "joint target")
        else:
            if self._overlay_external_command and self._owned_axes != set(ALL_INDICES):
                raise ValueError(
                    "WALK_LOW scoped servo requires a joint mapping; a full 31-axis "
                    "vector needs owned_joints='all'"
                )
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
        self._assert_owned_axes(values)
        for axis, value in values.items():
            target[axis] = value
        origin = None
        if rebase_from_state:
            state = self._backend.snapshot()
            _require_safe(
                state,
                mode=self._active_mode,
                profile=self._execution_profile,
                allow_other_writer=self._overlay_external_command,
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
        requested_target = list(target)
        target, projection = self._prepare_target(
            target, origin=self._current_q if origin is None else origin
        )
        return self._stream(target, self._duration(
            duration, minimum=self._minimum_motion_duration_s,
            unit=duration_unit,
        ), origin=origin, requested_target=requested_target,
        initial_projection=projection, interpolation=interpolation,
        velocity_limits=velocity_limits)

    def wait(self, duration, *, duration_unit=None):
        self._require_entered()
        return self._stream(self._current_q,
                            self._duration(duration, minimum=0.01, unit=duration_unit))

    def gains_snapshot(self, joints):
        """Return this session's commanded gains for explicitly owned joints."""
        self._require_entered()
        axes = self._joint_values(dict.fromkeys(joints, 0.), "rad", "gain joint")
        self._assert_owned_axes(axes)
        if set(axes)-self._owned_axes:
            raise ValueError("gain access requires owned joints")
        return {URDF_JOINT_NAMES[i]: {"kp": self._kp[i], "kd": self._kd[i]} for i in axes}

    def transition_gains(self, gains, *, duration=.5, stopped=lambda: False):
        """Ramp owned-axis PD gains while keeping position targets unchanged.

        Uses the existing publisher/guards. Cancellation retains the last ramp
        value; never automatically restores stiffness after a fault or stop.
        """
        self._require_entered()
        if not isinstance(gains, Mapping) or not gains:
            raise ValueError("gains must be a nonempty joint mapping")
        axes = self._joint_values(dict.fromkeys(gains, 0.), "rad", "gain joint")
        self._assert_owned_axes(axes)
        if set(axes)-self._owned_axes:
            raise ValueError("gain transition requires owned joints")
        targets = {}
        for name, pair in gains.items():
            if not isinstance(pair, Mapping) or set(pair) != {"kp", "kd"}:
                raise ValueError("each gain requires kp and kd")
            if any(not _finite_real(v) or v < 0 for v in pair.values()):
                raise ValueError("PD gains must be finite and nonnegative")
            targets[joint_index(name)] = (float(pair["kp"]), float(pair["kd"]))
        if not _finite_real(duration) or duration < .01:
            raise ValueError("gain transition duration must be at least 10ms")
        # Validate the streaming contract before modifying any commanded gain.
        self._duration(.01, minimum=self._minimum_motion_duration_s, unit="s")
        kp, kd = list(self._kp), list(self._kd)
        steps = math.ceil(duration/.01)
        for step in range(1, steps+1):
            if stopped(): return False
            now = self._backend.clock()
            recent = [(t, p, d) for t, p, d in getattr(self, "_gain_transition_history", []) if now-t <= 2.]
            recent.append((now, list(self._kp), list(self._kd)))
            self._gain_transition_history = recent[-256:]
            u = step/steps
            blend = u*u*(3-2*u)
            for axis, (p, d) in targets.items():
                self._kp[axis] = p if step == steps else kp[axis]+blend*(p-kp[axis])
                self._kd[axis] = d if step == steps else kd[axis]+blend*(d-kd[axis])
            held = {URDF_JOINT_NAMES[i]: self._current_q[i] for i in targets}
            result = self.servo(held, duration=.01, duration_unit="s", interpolation="linear")
            if result and result.get("boundary_projected"):
                raise RuntimeError("gain transition position target projected")
        return True

    def return_to_start(self, *, duration=3, duration_unit=None):
        self._require_entered()
        return self._stream(self._start_q, self._duration(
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

    def _assert_owned_axes(self, values):
        if not self._overlay_external_command and self._initial_position_source != "measured":
            return
        unauthorized = sorted(set(values) - self._owned_axes)
        if unauthorized:
            names = ", ".join(URDF_JOINT_NAMES[axis] for axis in unauthorized)
            raise ValueError(
                ("WALK_LOW command includes policy-owned joints: "
                 if self._overlay_external_command else "command includes non-owned joints: ") + names
            )

    def _validation_axes(self):
        axes = self._owned_axes if self._overlay_external_command else set(ALL_INDICES)
        if self._home_waist_reference is not None:
            axes = axes | {1, 2}
        return axes - self._unchecked_hold_axes

    def _target_rejection_reasons(self, target, *, active_axes=None):
        if len(target) != JOINT_COUNT or any(not _finite_real(value) for value in target):
            return ("joint target must contain 31 finite values",)
        active = set(self._validation_axes() if active_axes is None else active_axes) - self._unchecked_hold_axes
        reasons = []
        for axis in sorted(active):
            value = target[axis]
            lower, upper = _limits_for_axis(axis, self._kinematic_modes)
            if value < lower - 1e-9:
                reasons.append(f"{URDF_JOINT_NAMES[axis]} target is below deployed limit")
            elif value > upper + 1e-9:
                reasons.append(f"{URDF_JOINT_NAMES[axis]} target exceeds deployed limit")
            if (
                self._max_session_excursion_rad is not None
                and abs(value - self._start_q[axis]) > self._max_session_excursion_rad + 1e-12
            ):
                reasons.append(
                    f"{URDF_JOINT_NAMES[axis]} session excursion exceeds configured limit"
                )
        reasons.extend(
            self._manufacturer_safe_set.check(
                target,
                self._kinematic_modes,
                active_axes=active,
            )
        )
        return tuple(reasons)

    def _validate_target(self, target):
        reasons = self._target_rejection_reasons(target)
        if reasons:
            raise ValueError("target rejected: " + "; ".join(reasons))

    def _prepare_target(self, target, *, origin):
        """Validate or project a target according to the selected policy."""

        reasons = self._target_rejection_reasons(target)
        if not reasons:
            return list(target), None
        if self._boundary_policy != "project":
            raise ValueError("target rejected: " + "; ".join(reasons))
        origin = list(origin)
        origin_reasons = self._target_rejection_reasons(origin)
        if origin_reasons:
            raise ValueError(
                "cannot project from an invalid current target: "
                + "; ".join(origin_reasons)
            )
        low = 0.0
        high = 1.0
        best = list(origin)
        for _ in range(40):
            fraction = 0.5 * (low + high)
            candidate = [
                start + fraction * (stop - start)
                for start, stop in zip(origin, target)
            ]
            if self._target_rejection_reasons(candidate):
                high = fraction
            else:
                low = fraction
                best = candidate
        if low <= 1.0e-9:
            if self._hoist_error_exit_without_hold or getattr(self, '_manufacturer_internal_walk', False):
                # A validated origin remains usable when the boundary allows no progress.
                return origin, {"reason": "; ".join(reasons), "fraction": 0.0}
            raise ValueError(
                "target has no recoverable safe prefix: " + "; ".join(reasons)
            )
        return best, {
            "reason": "; ".join(reasons),
            "fraction": low,
        }

    def _check_live_gains(self, state):
        live_kp = _finite_vector(state.get("kp"), "live kp", positive=True)
        live_kd = _finite_vector(state.get("kd"), "live kd", positive=True)
        if self._overlay_external_command:
            # WALK_LOW intentionally coexists with a policy publisher.  Its
            # non-owned gains may change as the policy updates; the overlay
            # uses the freshest base frame and applies this session's gains
            # only on owned axes.  Finite telemetry is still mandatory.
            return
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
        # Only recently commanded ramp values may appear in delayed feedback.
        recent = getattr(self, "_gain_transition_history", [])
        if recent:
            now = self._backend.clock()
            recent = [(t, p, d) for t, p, d in recent if now-t <= 2.]
            self._gain_transition_history = recent
            allowed_kp += tuple(p for _, p, _ in recent)
            allowed_kd += tuple(d for _, _, d in recent)
        if not any(matches(live_kp, expected) for expected in allowed_kp):
            raise RuntimeError("motor gains changed during motion")
        if not any(matches(live_kd, expected) for expected in allowed_kd):
            raise RuntimeError("motor gains changed during motion")

    def _require_entered(self):
        if not self._entered:
            raise RuntimeError("Motion must be used as a context manager")
        if self._truncated:
            raise RuntimeError(
                "motion session ended after safety boundary truncation; prepare again"
            )

    def _research_abort_limit(self, warning_limit):
        """Return the hard ceiling used by the explicit research guard mode."""

        if self._guard_mode == "strict":
            return warning_limit
        return warning_limit * self._research_abort_multiplier

    def _note_warning(
        self,
        active_keys,
        *,
        kind,
        axis,
        value_rad,
        warning_limit_rad,
        abort_limit_rad,
        segment,
        t,
    ):
        key = (kind, axis)
        active_keys.add(key)
        if key in self._active_warning_keys:
            return
        self.warning_events.append({
            "kind": kind,
            "joint": URDF_JOINT_NAMES[axis],
            "axis": axis,
            "value_rad": float(value_rad),
            "warning_limit_rad": float(warning_limit_rad),
            "abort_limit_rad": float(abort_limit_rad),
            "segment": segment,
            "t": float(t),
        })

    @staticmethod
    def _safety_report_accepted(report):
        accepted = getattr(report, "accepted", True)
        try:
            return bool(accepted)
        except (TypeError, ValueError):
            return False

    def _safety_call(self, method_name, q):
        """Call a built-in limit layer with WALK_LOW ownership scoping."""

        method = getattr(self._safety_layer, method_name)
        if (self._overlay_external_command or self._unchecked_hold_axes) and isinstance(
            self._safety_layer, JointLimitSafetyLayer
        ):
            return method(q, active_axes=self._validation_axes())
        return method(q)

    @staticmethod
    def _safety_report_reasons(report):
        return tuple(str(reason) for reason in getattr(report, "reasons", ()))

    @classmethod
    def _safety_rejection_message(cls, report):
        reasons = ", ".join(cls._safety_report_reasons(report))
        return "safety layer rejected target" + (f": {reasons}" if reasons else "")

    @staticmethod
    def _safety_report_distance(report):
        distance = getattr(report, "min_collision_distance_m", None)
        return None if distance is None else float(distance)

    @staticmethod
    def _safety_report_can_truncate(report):
        """Return whether a rejected report identifies a recoverable boundary.

        New safety layers should set ``SafetyReport.boundary_recoverable`` for
        a geometric collision-margin rejection.  The finite-distance fallback
        keeps small third-party layers compatible while still refusing FK,
        NaN, freshness, and generic evaluation failures (which have no finite
        collision distance).
        """

        reasons = tuple(str(reason).lower() for reason in getattr(report, "reasons", ()))
        # A layer must never project through an evaluation or infrastructure
        # fault, even if a malformed third-party report also contains a finite
        # distance.  Only a geometric collision-margin report is recoverable.
        fault_tokens = (
            "fk",
            "nan",
            "non-finite",
            "telemetry",
            "fresh",
            "e-stop",
            "estop",
            "writer",
            "gain",
            "failed",
            "error",
        )
        if any(token in reason for reason in reasons for token in fault_tokens):
            return False
        distance = getattr(report, "min_collision_distance_m", None)
        try:
            finite_distance = distance is not None and math.isfinite(float(distance))
        except (TypeError, ValueError, OverflowError):
            finite_distance = False
        if getattr(report, "boundary_recoverable", False) is True:
            return distance is None or finite_distance
        return (
            finite_distance
            and any("collision" in reason for reason in reasons)
        )

    def _find_safe_boundary(self, safe_q, unsafe_q):
        """Find the last accepted point on a safe-prefix command segment."""

        low = 0.0
        high = 1.0
        boundary_q = list(safe_q)
        boundary_report = self._safety_call("check", boundary_q)
        if not self._safety_report_accepted(boundary_report):
            return None, boundary_report, low
        for _ in range(24):
            fraction = 0.5 * (low + high)
            candidate = [
                start + fraction * (stop - start)
                for start, stop in zip(safe_q, unsafe_q)
            ]
            try:
                self._validate_target(candidate)
            except ValueError:
                high = fraction
                continue
            report = self._safety_call("check", candidate)
            if self._safety_report_accepted(report):
                low = fraction
                boundary_q = candidate
                boundary_report = report
            else:
                if not self._safety_report_can_truncate(report):
                    raise SafetyViolation(self._safety_rejection_message(report))
                high = fraction
        return boundary_q, boundary_report, low

    def _set_motion_result(
        self,
        *,
        segment,
        requested_q,
        applied_q,
        projection_fraction,
        boundary_projected,
        reason=None,
        min_collision_distance_m=None,
    ):
        self.last_result = {
            "segment": int(segment),
            "boundary_policy": self._boundary_policy,
            "boundary_projected": bool(boundary_projected),
            "requested_target_q": list(requested_q),
            "applied_target_q": list(applied_q),
            "projection_fraction": float(projection_fraction),
            "min_collision_distance_m": (
                None
                if min_collision_distance_m is None
                else float(min_collision_distance_m)
            ),
            "reason": None if reason is None else str(reason),
        }
        observer = getattr(self, '_boundary_result_observer', None)
        if boundary_projected and observer is not None:
            observer(copy.deepcopy(self.last_result))
        return copy.deepcopy(self.last_result)

    def _stream(
        self,
        target,
        duration,
        *,
        origin=None,
        requested_target=None,
        initial_projection=None,
        interpolation="quintic",
        velocity_limits=None,
    ):
        if interpolation not in ("quintic", "linear"):
            raise ValueError("interpolation must be quintic or linear")
        if interpolation == "linear" and (duration < .01 or abs(duration*100-round(duration*100)) > 1e-8):
            raise ValueError("linear duration must be a positive multiple of 10 ms")
        axis_limits = {}
        if velocity_limits is not None:
            if interpolation != "linear":
                raise ValueError("axis velocity_limits require linear streaming")
            axis_limits = self._joint_values(velocity_limits, "rad", "velocity limit")
            self._assert_owned_axes(axis_limits)
            if any(value <= 0 for value in axis_limits.values()):
                raise ValueError("velocity limits must be positive finite rad/s")
        self._segment_index += 1
        segment = self._segment_index
        origin = list(self._current_q) if origin is None else list(origin)
        requested_target = list(target) if requested_target is None else list(requested_target)
        moving_axes = tuple(
            axis for axis in range(JOINT_COUNT)
            if axis in self._owned_axes
            and abs(target[axis] - origin[axis]) > 1e-12
        )
        max_path_velocity = 1.875 if interpolation == "quintic" else 1.0
        for axis in moving_axes:
            required = max_path_velocity * abs(target[axis] - origin[axis]) / duration
            axis_limit = axis_limits.get(axis, self._max_velocity_rad_s)
            if required > axis_limit + 1e-12:
                raise ValueError(
                    f"{URDF_JOINT_NAMES[axis]} trajectory exceeds "
                    f"{axis_limit:g} rad/s velocity limit"
                )
        self._validate_target(target)
        self._session_axes.update(moving_axes)
        moving_axis_names = {axis: URDF_JOINT_NAMES[axis] for axis in moving_axes}
        # Once an axis has been commanded in this session, its command is
        # allowed to differ from the original snapshot (for example while
        # ``wait()`` holds the reached target). Every other axis remains frozen.
        fixed_indices = (
            ()
            if self._overlay_external_command
            else tuple(i for i in range(31) if i not in self._session_axes and i not in self._unchecked_hold_axes)
        )
        steps = max(1, math.ceil(duration * 100))
        started = self._backend.clock()
        last_safe_q = None
        last_safe_u = 0.0
        last_safe_report = None
        load_filtered = False
        last_load_diagnostics = None
        for step in range(0 if interpolation == "quintic" else 1, steps + 1):
            deadline = started + min(duration, step / 100)
            before_wait = self._backend.clock()
            self._backend.sleep_until(deadline)
            now = self._backend.clock()
            sender_gap = None if self._last_publish is None else now - self._last_publish
            sender_gap_exceeded = sender_gap is not None and sender_gap > 0.1
            if self._sender_gap_gate and sender_gap_exceeded:
                raise RuntimeError(
                    "LowCmd sender gap exceeded 100 ms: "
                    f"gap={(now - self._last_publish)*1000:.3f} ms "
                    f"segment={segment} step={step}/{steps} "
                    f"before_wait_ms={(before_wait - self._last_publish)*1000:.3f} "
                    f"wait_ms={(now - before_wait)*1000:.3f} "
                    f"deadline_late_ms={max(0., now - deadline)*1000:.3f}"
                )
            state = self._backend.snapshot()
            _require_safe(
                state,
                mode=self._active_mode,
                profile=self._execution_profile,
                allow_other_writer=self._overlay_external_command,
            )
            motor_q = _finite_vector(state.get("motor_q"), "motor q")
            joint_q = _finite_vector(state.get("joint_q"), "joint q")
            drift_by_axis = {
                i: abs(
                    (motor_q[i] - self._start_motor_q[i])
                    if _uses_motor_space(i, self._kinematic_modes)
                    else (joint_q[i] - self._start_joint_q[i])
                )
                for i in fixed_indices
            }
            warning_keys = set()
            if drift_by_axis:
                drift_limits = {
                    axis: self._fixed_axis_drift_limits.get(
                        axis, self._fixed_axis_drift_limit_rad
                    )
                    for axis in fixed_indices
                }
                violations = [
                    (axis, drift, drift_limits[axis])
                    for axis, drift in drift_by_axis.items()
                    if drift > drift_limits[axis]
                ]
                if violations:
                    drift_axis, fixed_drift, fixed_drift_limit = max(
                        violations, key=lambda item: item[1] - item[2]
                    )
                    fixed_drift_abort_limit = self._research_abort_limit(
                        fixed_drift_limit
                    )
                    hard_violations = [v for v in violations if v[0] not in self._warning_only_drift_axes]
                    if self._guard_mode == "strict" and hard_violations:
                        drift_axis, fixed_drift, fixed_drift_limit = max(
                            hard_violations, key=lambda item: item[1]-item[2])
                        raise RuntimeError(
                            "an uncommanded motor drifted beyond the configured limit: "
                            f"{URDF_JOINT_NAMES[drift_axis]} drift={fixed_drift:.6f} rad "
                            f"limit={fixed_drift_limit:g} rad"
                        )
                    for axis, drift, limit in violations:
                        abort_limit = self._research_abort_limit(limit)
                        if drift > abort_limit and axis not in self._warning_only_drift_axes:
                            raise RuntimeError(
                                "an uncommanded motor drifted beyond the research "
                                "absolute limit: "
                                f"{URDF_JOINT_NAMES[axis]} drift={drift:.6f} rad "
                                f"limit={abort_limit:g} rad "
                                f"(warning={limit:g} rad)"
                            )
                        self._note_warning(
                            warning_keys,
                            kind="fixed_axis_drift",
                            axis=axis,
                            value_rad=drift,
                            warning_limit_rad=limit,
                            abort_limit_rad=abort_limit,
                            segment=segment,
                            t=now - started,
                        )
                drift_axis = max(drift_by_axis, key=drift_by_axis.__getitem__)
                fixed_drift = drift_by_axis[drift_axis]
                fixed_drift_limit = drift_limits[drift_axis]
                fixed_drift_abort_limit = self._research_abort_limit(
                    fixed_drift_limit
                )
            else:
                drift_axis = None
                fixed_drift = 0.0
                fixed_drift_limit = self._fixed_axis_drift_limit_rad
                fixed_drift_abort_limit = self._research_abort_limit(
                    fixed_drift_limit
                )
            u = min(1.0, step / steps)
            blend = 10*u**3 - 15*u**4 + 6*u**5 if interpolation == "quintic" else u
            trajectory_q = [a + blend*(b-a) for a, b in zip(origin, target)]
            if self._overlay_external_command:
                # Rebase every sample on the freshest policy frame so a gait
                # update cannot be overwritten by a stale session snapshot.
                q = self._base_command(state)["q"]
                for axis in self._owned_axes:
                    q[axis] = trajectory_q[axis]
            else:
                q = trajectory_q
            # The governor sees the exact fresh snapshot used by this tick.
            # It acts BEFORE existing final-sample position/collision checks.
            load_diagnostics = None
            if self._tow_load_filter is not None:
                previous = self._last_sent_q if self._last_sent_q is not None else self._current_q
                proposed = self._compose_command(state, q)
                filtered, load_diagnostics = self._tow_load_filter.apply(
                    proposed, state, list(previous), now=now, dt=.01,
                    context=self._load_observation_context,
                    velocity_caps=[axis_limits.get(i,self._max_velocity_rad_s) for i in range(15,29)])
                filtered = _finite_vector(filtered, 'load-filter position')
                if any(filtered[i] != q[i] for i in range(31) if i not in range(15,29)):
                    raise ValueError('load filter modified a non-arm axis')
                if load_diagnostics.get('active'):
                    for axis in range(15,29):
                        if abs(filtered[axis]-previous[axis]) > .01*axis_limits.get(axis,self._max_velocity_rad_s)+1e-10:
                            raise ValueError('load filter exceeded arm sample velocity limit')
                load_filtered = load_filtered or filtered != q
                q = filtered
                last_load_diagnostics = load_diagnostics
            # Check the exact sample that is about to be published.  The
            # quintic blend is monotonic, but keeping the guard at the final
            # publish boundary makes the manufacturer limit contract
            # explicit and protects future trajectory changes.
            self._validate_target(q)
            tracking_errors = {}
            tracking_error_abort_limit = self._research_abort_limit(
                self._tracking_error_limit_rad
            )
            for axis in moving_axes:
                feedback_q = (
                    motor_q[axis]
                    if _uses_motor_space(axis, self._kinematic_modes)
                    else joint_q[axis]
                )
                tracking_errors[axis] = abs(feedback_q - q[axis])
            if tracking_errors:
                tracking_error_axis = max(
                    tracking_errors, key=tracking_errors.__getitem__
                )
                tracking_error = tracking_errors[tracking_error_axis]
            else:
                tracking_error_axis = None
                tracking_error = 0.0
            tracking_warning = False
            if self._tracking_error_gate:
                for axis, error in tracking_errors.items():
                    if error <= self._tracking_error_limit_rad:
                        continue
                    tracking_warning = True
                    if self._guard_mode == "strict":
                        raise RuntimeError(
                            f"{moving_axis_names[axis]} tracking error exceeded "
                            f"{self._tracking_error_limit_rad:g} rad"
                        )
                    if error > tracking_error_abort_limit:
                        raise RuntimeError(
                            f"{moving_axis_names[axis]} tracking error exceeded "
                            "the research absolute limit: "
                            f"{error:.6f} rad limit={tracking_error_abort_limit:g} rad "
                            f"(warning={self._tracking_error_limit_rad:g} rad)"
                        )
                    self._note_warning(
                        warning_keys,
                        kind="tracking_error",
                        axis=axis,
                        value_rad=error,
                        warning_limit_rad=self._tracking_error_limit_rad,
                        abort_limit_rad=tracking_error_abort_limit,
                        segment=segment,
                        t=now - started,
                    )
            boundary_projected = False
            boundary_reason = None
            boundary_distance = None
            boundary_projection_fraction = 1.0
            if self._boundary_policy in {"truncate", "project"}:
                safety_report = self._safety_call("check", q)
                if not self._safety_report_accepted(safety_report):
                    boundary_reason = ", ".join(
                        self._safety_report_reasons(safety_report)
                    ) or "unspecified safety rejection"
                    boundary_distance = self._safety_report_distance(safety_report)
                    if (
                        last_safe_q is None
                        or not self._safety_report_can_truncate(safety_report)
                    ):
                        raise SafetyViolation(
                            self._safety_rejection_message(safety_report)
                        )
                    boundary_q, boundary_report, local_fraction = (
                        self._find_safe_boundary(last_safe_q, q)
                    )
                    if boundary_q is None:
                        raise SafetyViolation(
                            "safety boundary has no recoverable safe prefix: "
                            + boundary_reason
                        )
                    q = boundary_q
                    boundary_projected = True
                    boundary_projection_fraction = (
                        last_safe_u + local_fraction * (u - last_safe_u)
                    )
                    # The rejected sample was never published. Recompute the
                    # trace's tracking value for the safe boundary that is
                    # actually sent.
                    tracking_errors = {}
                    for axis in moving_axes:
                        feedback_q = (
                            motor_q[axis]
                            if _uses_motor_space(axis, self._kinematic_modes)
                            else joint_q[axis]
                        )
                        tracking_errors[axis] = abs(feedback_q - q[axis])
                    if tracking_errors:
                        tracking_error_axis = max(
                            tracking_errors, key=tracking_errors.__getitem__
                        )
                        tracking_error = tracking_errors[tracking_error_axis]
                    else:
                        tracking_error_axis = None
                        tracking_error = 0.0
                    tracking_warning = any(
                        error > self._tracking_error_limit_rad
                        for error in tracking_errors.values()
                    )
                    safety_report = boundary_report
            else:
                safety_report = self._safety_call("validate", q)
                if not self._safety_report_accepted(safety_report):
                    raise RuntimeError(self._safety_rejection_message(safety_report))
            self._check_live_gains(state)
            command = self._compose_command(state, q)
            observer = self._load_observer
            record = None if observer is None else self._capture_load_observation(command, state)
            try:
                publish_result = self._backend.publish(command)
            except BaseException as exc:
                if observer is not None:
                    self._deliver_load_observation(observer, record, exc, None)
                raise
            self._last_publish = self._backend.clock()
            if self._tow_load_filter is not None:
                # Never advance the reference on a failed local publication.
                if publish_result is False:
                    raise RuntimeError('LowCmd publication returned False')
                self._last_sent_q = list(q)
            if observer is not None:
                self._deliver_load_observation(observer, record, None, publish_result)
            self._active_warning_keys = warning_keys
            self.trace.append({
                "segment": segment,
                "interpolation": interpolation,
                "t": now - started,
                "sender_gap_s": sender_gap,
                "sender_gap_exceeded": sender_gap_exceeded,
                "sender_gap_gate": self._sender_gap_gate,
                "sender_wait_s": now - before_wait,
                "sender_deadline_late_s": max(0., now - deadline),
                "q_cmd": list(q),
                **({'tow_load_filter': load_diagnostics} if load_diagnostics is not None else {}),
                "motor_q": list(motor_q),
                "joint_q": list(joint_q),
                "motor_dq": list(_finite_vector(state.get("motor_dq"), "motor dq")),
                "fixed_axis_drift_rad": fixed_drift,
                "fixed_axis_drift_axis": (
                    None if drift_axis is None else URDF_JOINT_NAMES[drift_axis]
                ),
                "fixed_axis_drift_limit_rad": fixed_drift_limit,
                "fixed_axis_drift_abort_limit_rad": fixed_drift_abort_limit,
                "fixed_axis_drift_warning": bool(
                    any(key[0] == "fixed_axis_drift" for key in warning_keys)
                ),
                "tracking_error_rad": tracking_error,
                "tracking_error_axis": (
                    None
                    if tracking_error_axis is None
                    else URDF_JOINT_NAMES[tracking_error_axis]
                ),
                "tracking_error_limit_rad": self._tracking_error_limit_rad,
                "tracking_error_abort_limit_rad": tracking_error_abort_limit,
                "tracking_error_warning": tracking_warning,
                "guard_mode": self._guard_mode,
                "boundary_policy": self._boundary_policy,
                "boundary_projected": bool(
                    boundary_projected or initial_projection is not None
                ),
                "boundary_projection_fraction": (
                    boundary_projection_fraction
                    if boundary_projected
                    else 1.0
                    if initial_projection is None
                    else float(initial_projection["fraction"])
                ),
                "boundary_reason": (
                    boundary_reason
                    if boundary_reason is not None
                    else None
                    if initial_projection is None
                    else initial_projection["reason"]
                ),
                "boundary_min_collision_distance_m": (
                    self._safety_report_distance(safety_report)
                    if boundary_projected
                    else None
                ),
                "boundary_rejected_min_collision_distance_m": boundary_distance,
            })
            if boundary_projected:
                self._current_q = list(q)
                result = self._set_motion_result(
                    segment=segment,
                    requested_q=requested_target,
                    applied_q=q,
                    projection_fraction=boundary_projection_fraction,
                    boundary_projected=True,
                    reason=boundary_reason,
                    min_collision_distance_m=boundary_distance,
                )
                if self._hoist_error_exit_without_hold or getattr(self, '_manufacturer_internal_walk', False):
                    # Reject only the unsafe remainder. Keep the accepted
                    # boundary as the next segment origin, without mode change.
                    return result
                self._truncated = True
                if self._exit_policy == "release_overlay":
                    self._robot._release_walk_low_overlay_once()
                else:
                    self._robot._hold_once()
                return result
            last_safe_q = list(q)
            last_safe_u = u
            last_safe_report = safety_report
        applied_target = q if load_filtered else target
        self._current_q = list(applied_target)
        result = self._set_motion_result(
            segment=segment,
            requested_q=requested_target,
            applied_q=applied_target,
            projection_fraction=(
                1.0
                if initial_projection is None
                else float(initial_projection["fraction"])
            ),
            boundary_projected=initial_projection is not None,
            reason=(
                None
                if initial_projection is None
                else initial_projection["reason"]
            ),
            min_collision_distance_m=(
                None
                if last_safe_report is None
                else self._safety_report_distance(last_safe_report)
            ),
        )
        if self._tow_load_filter is not None:
            result['load_filtered'] = load_filtered
            result['tow_load_filter'] = last_load_diagnostics
            self.last_result = copy.deepcopy(result)
        return result
