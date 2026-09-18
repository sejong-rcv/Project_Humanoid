from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Callable

from .bimanual import BimanualBalancer
from .calibration import BaselineModel, TorqueCalibrationModel
from .config import BimanualConfig, ControllerConfig
from .controller import ComplianceController
from .hardware import DynamixelSDKAdapter
from .logging_io import CsvRowLogger
from .models import MotionDirection
from .profile import ComplianceProfile, JointProfile
from .units import position_rad_to_raw, raw_to_motor_state


OnSample = Callable[[dict[str, object]], None]


@dataclass
class _JointContext:
    profile: JointProfile
    config: ControllerConfig
    controller: ComplianceController
    motor_id: int
    target_rad: float
    target_raw: int
    safe_open_raw: int
    safe_closed_raw: int
    initial_position_raw: int
    contact_timestamp: float | None = None
    contact_detection_armed: bool = False
    first_contact_row: dict[str, object] | None = None
    last_row: dict[str, object] | None = None
    done: bool = False


def run_multi_joint_compliance(
    operation: ComplianceProfile,
    *,
    duration_s: float,
    hold_duration_s: float,
    forever: bool,
    external_torque_limit_Nm: float,
    current_limit_A: float,
    pwm_limit_raw: int,
    goal_pwm_raw: int,
    temperature_limit_C: float,
    maximum_travel_counts: int,
    maintain_compliance: bool,
    output: str | None,
    overwrite: bool,
    on_sample: OnSample | None = None,
    quiet: bool = True,
) -> dict[str, object]:
    """Run synchronized compliance on every active joint.

    Each joint keeps its own controller, calibration and safety envelope. Optional
    bimanual balance uses left/right MCP external loads only.
    """

    from .cli import (
        _check_contact_test_sample,
        _ensure_position_mode_ready,
        _open_adapter,
    )

    joints = operation.active_joints()
    contexts = [_build_joint_context(joint) for joint in joints]
    _validate_shared_bus(contexts)
    _validate_joint_limits(
        contexts,
        current_limit_A=current_limit_A,
        pwm_limit_raw=pwm_limit_raw,
        temperature_limit_C=temperature_limit_C,
        goal_pwm_raw=goal_pwm_raw,
        external_torque_limit_Nm=external_torque_limit_Nm,
        forever=forever,
        duration_s=duration_s,
        hold_duration_s=hold_duration_s,
        maximum_travel_counts=maximum_travel_counts,
    )

    motor_ids = [ctx.motor_id for ctx in contexts]
    bus_config = contexts[0].config
    adapter = _open_adapter(bus_config, motor_ids=motor_ids)
    row_logger: CsvRowLogger | None = None
    if output:
        from pathlib import Path

        path = Path(output)
        if path.exists() and not overwrite:
            adapter.close()
            raise RuntimeError(f"refusing to overwrite existing contact log: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        row_logger = CsvRowLogger(path)

    balancer: BimanualBalancer | None = None
    if operation.options.bimanual_balance:
        balance_cfg = BimanualConfig(
            enabled=True,
            left_motor_id=next(
                (c.motor_id for c in contexts if c.profile.hand == "left" and c.profile.role == "mcp"),
                None,
            ),
            right_motor_id=next(
                (c.motor_id for c in contexts if c.profile.hand == "right" and c.profile.role == "mcp"),
                None,
            ),
            balance_gain_rad_per_Nm=bus_config.bimanual.balance_gain_rad_per_Nm
            or 0.05,
            maximum_balance_offset=bus_config.bimanual.maximum_balance_offset,
            maximum_balance_velocity=bus_config.bimanual.maximum_balance_velocity,
        )
        balancer = BimanualBalancer(balance_cfg)

    torque_enabled = False
    watchdog_armed = False
    acquisition_error: Exception | None = None
    after: dict[str, int] | None = None
    sample_count = 0
    control_dt = min(c.config.admittance.control_dt for c in contexts)
    completion_reason = (
        "interrupted_without_contact" if forever else "duration_without_contact"
    )

    try:
        preparation: list[dict[str, object]] = []
        for ctx in contexts:
            status = adapter.inspect(ctx.motor_id)
            status, actions = _ensure_position_mode_ready(
                adapter, status, ctx.config, motor_id=ctx.motor_id
            )
            if status["drive_mode"] & 0x08:
                raise RuntimeError(
                    f"Torque-On-by-Goal-Update must be disabled on id={ctx.motor_id}"
                )
            if actions:
                preparation.append(
                    {
                        "joint": ctx.profile.name,
                        "hand": ctx.profile.hand,
                        "motor_id": ctx.motor_id,
                        "actions": actions,
                    }
                )
        if preparation and not quiet:
            import json

            print(json.dumps({"hardware_preparation": preparation}, indent=2), flush=True)

        states = adapter.read_states()
        for ctx in contexts:
            raw = states[ctx.motor_id]
            if not ctx.safe_open_raw <= raw.present_position_raw <= ctx.safe_closed_raw:
                raise RuntimeError(
                    f"{ctx.profile.hand}/{ctx.profile.name} start is outside "
                    "safe endpoint margins"
                )
            ctx.initial_position_raw = raw.present_position_raw
            ctx.target_raw = min(
                raw.present_position_raw + maximum_travel_counts,
                ctx.safe_closed_raw,
            )
            if ctx.target_raw - raw.present_position_raw < 20:
                raise RuntimeError(
                    f"insufficient safe closing travel for {ctx.profile.name}"
                )
            ctx.target_rad = (
                ctx.target_raw - ctx.config.signs.position_zero_raw
            ) * ctx.config.signs.position_sign * ctx.config.units.position_rad_per_count

            prepared = adapter.prepare_limited_position_test(
                goal_position_raw=raw.present_position_raw,
                goal_pwm_raw=goal_pwm_raw,
                profile_velocity_raw=0,
                profile_acceleration_raw=0,
                motor_id=ctx.motor_id,
            )
            expected = {
                "goal_pwm": goal_pwm_raw,
                "profile_velocity": 0,
                "profile_acceleration": 0,
                "torque_enable": 0,
            }
            if (
                abs(prepared["goal_position"] - raw.present_position_raw) > 2
                or any(prepared[key] != value for key, value in expected.items())
            ):
                raise RuntimeError(
                    f"soft contact settings read-back mismatch on "
                    f"{ctx.profile.name}: {prepared!r}"
                )

        adapter.set_bus_watchdog_for_test(25)
        watchdog_armed = True
        adapter.set_torque_enabled_for_test(True)
        torque_enabled = True
        deadline = None if forever else time.monotonic() + duration_s

        while deadline is None or time.monotonic() < deadline:
            loop_start = time.monotonic()
            states = adapter.read_states()
            left_load = 0.0
            right_load = 0.0
            balance_left = 0.0
            balance_right = 0.0

            # First pass: estimate loads for optional balancer.
            provisional: dict[int, Any] = {}
            for ctx in contexts:
                if ctx.done:
                    continue
                raw = states[ctx.motor_id]
                _check_contact_test_sample(
                    raw,
                    ctx.config,
                    ctx.safe_open_raw,
                    ctx.safe_closed_raw,
                    current_limit_A=current_limit_A,
                    pwm_limit_raw=pwm_limit_raw,
                    temperature_limit_C=temperature_limit_C,
                )
                state = raw_to_motor_state(raw, ctx.config)
                if (
                    not ctx.contact_detection_armed
                    and raw.present_position_raw - ctx.initial_position_raw >= 10
                    and state.motion_direction is MotionDirection.CLOSE
                ):
                    ctx.controller.estimator.filtered = 0.0
                    ctx.controller.estimator.contact = False
                    ctx.contact_detection_armed = True
                if ctx.contact_timestamp is None:
                    command = "close"
                elif maintain_compliance:
                    command = "comply"
                else:
                    command = "hold"
                result = ctx.controller.update(
                    raw,
                    ctx.target_rad,
                    command,
                    now=time.monotonic(),
                    contact_detection_enabled=ctx.contact_detection_armed,
                )
                provisional[ctx.motor_id] = (raw, result, command)
                if ctx.profile.role == "mcp" and ctx.profile.hand == "left":
                    left_load = result.record.generalized_grasp_load
                if ctx.profile.role == "mcp" and ctx.profile.hand == "right":
                    right_load = result.record.generalized_grasp_load

            if balancer is not None:
                loads = balancer.update(left_load, right_load, control_dt)
                balance_left = loads.left_balance_offset
                balance_right = loads.right_balance_offset

            active_remaining = 0
            for ctx in contexts:
                if ctx.done:
                    continue
                raw, result, _command = provisional[ctx.motor_id]
                balance_offset = 0.0
                if ctx.profile.role == "mcp":
                    if ctx.profile.hand == "left":
                        balance_offset = balance_left
                    elif ctx.profile.hand == "right":
                        balance_offset = balance_right

                applied_goal_raw: int | None = None
                if result.write_allowed and result.goal_position_rad is not None:
                    goal_rad = result.goal_position_rad + balance_offset
                    applied_goal_raw = min(
                        max(
                            position_rad_to_raw(goal_rad, ctx.config),
                            ctx.safe_open_raw,
                        ),
                        ctx.safe_closed_raw,
                    )
                row = {
                    **result.record.to_dict(),
                    "hand": ctx.profile.hand,
                    "joint": ctx.profile.name,
                    "role": ctx.profile.role,
                    "goal_position_applied_raw": applied_goal_raw,
                    "balance_offset_rad": balance_offset,
                    "contact_elapsed_s": (
                        ""
                        if ctx.contact_timestamp is None
                        else raw.timestamp - ctx.contact_timestamp
                    ),
                    "test_target_raw": ctx.target_raw,
                    "contact_detection_armed": ctx.contact_detection_armed,
                }
                sample_count += 1
                ctx.last_row = row
                if row_logger is not None:
                    row_logger.write(row)
                if on_sample is not None:
                    on_sample(row)
                if result.record.safety_flags:
                    raise RuntimeError(
                        f"controller safety fault on {ctx.profile.name}: "
                        + ",".join(result.record.safety_flags)
                    )
                if abs(result.record.tau_external_filtered) > external_torque_limit_Nm:
                    raise RuntimeError(
                        f"{external_torque_limit_Nm:g} Nm soft-contact load "
                        f"limit exceeded on {ctx.profile.name}"
                    )
                if applied_goal_raw is None:
                    raise RuntimeError(
                        f"controller refused a contact-test goal write on "
                        f"{ctx.profile.name}"
                    )
                adapter.write_goal_position(applied_goal_raw, ctx.motor_id)

                if result.record.contact and ctx.contact_timestamp is None:
                    ctx.contact_timestamp = raw.timestamp
                    ctx.first_contact_row = row
                    completion_reason = (
                        "forever_compliance_interrupted"
                        if forever
                        else (
                            "compliance_window_complete"
                            if maintain_compliance
                            else "contact_hold_complete"
                        )
                    )
                if (
                    not forever
                    and ctx.contact_timestamp is not None
                    and raw.timestamp - ctx.contact_timestamp >= hold_duration_s
                ):
                    ctx.done = True
                if (
                    ctx.contact_timestamp is None
                    and abs(raw.present_position_raw - ctx.target_raw) <= 5
                    and abs(raw.present_velocity_raw) <= 2
                ):
                    ctx.done = True
                    if completion_reason.endswith("without_contact"):
                        completion_reason = "travel_limit_without_contact"
                if not ctx.done:
                    active_remaining += 1

            if active_remaining == 0:
                break
            remaining = control_dt - (time.monotonic() - loop_start)
            if remaining > 0:
                time.sleep(remaining)
    except KeyboardInterrupt:
        completion_reason = "user_interrupt"
    except Exception as exc:
        acquisition_error = exc
    finally:
        disable_error: Exception | None = None
        if torque_enabled:
            try:
                adapter.disable_torque_safely()
                torque_enabled = False
            except Exception as exc:
                disable_error = exc
        if watchdog_armed:
            try:
                adapter.set_bus_watchdog_for_test(0)
                watchdog_armed = False
            except Exception as exc:
                if acquisition_error is None:
                    acquisition_error = exc
        try:
            after = adapter.inspect(contexts[0].motor_id)
        except Exception as exc:
            if acquisition_error is None:
                acquisition_error = exc
        if row_logger is not None:
            row_logger.close()
        adapter.close()
        if disable_error is not None:
            raise RuntimeError(
                f"CRITICAL: Torque Disable verification failed: {disable_error}"
            ) from disable_error

    if after is None or after["torque_enable"] != 0:
        raise RuntimeError("Torque Enable 0 was not verified after contact test")
    if acquisition_error is not None:
        suffix = f"; partial log: {output}" if sample_count and output else ""
        raise RuntimeError(f"soft contact test failed: {acquisition_error}{suffix}")
    if sample_count == 0:
        raise RuntimeError("soft contact test produced no samples")

    primary = next(
        (c for c in contexts if c.profile.role == "mcp" and c.profile.hand == "right"),
        contexts[0],
    )
    contact_rows = [c.first_contact_row for c in contexts if c.first_contact_row]
    peak = 0.0
    for ctx in contexts:
        if ctx.last_row is not None:
            peak = max(peak, abs(float(ctx.last_row["tau_external_filtered"])))
        if ctx.first_contact_row is not None:
            peak = max(
                peak, abs(float(ctx.first_contact_row["tau_external_filtered"]))
            )

    summary = {
        "output": output,
        "completion_reason": completion_reason,
        "sample_count": sample_count,
        "active_joints": [
            {
                "hand": c.profile.hand,
                "name": c.profile.name,
                "role": c.profile.role,
                "motor_id": c.motor_id,
                "contact_detected": c.first_contact_row is not None,
                "final_position_raw": (
                    None
                    if c.last_row is None
                    else int(c.last_row["present_position_raw"])
                ),
            }
            for c in contexts
        ],
        "start_position_raw": primary.initial_position_raw,
        "target_position_raw": primary.target_raw,
        "final_position_raw": (
            primary.initial_position_raw
            if primary.last_row is None
            else int(primary.last_row["present_position_raw"])
        ),
        "contact_detected": bool(contact_rows),
        "contact_detection_armed": primary.contact_detection_armed,
        "contact_position_raw": (
            None
            if primary.first_contact_row is None
            else int(primary.first_contact_row["present_position_raw"])
        ),
        "peak_external_torque_Nm": peak,
        "torque_enable_after": after["torque_enable"],
        "bus_watchdog_after": after["bus_watchdog"],
        "hardware_error_after": after["hardware_error_status"],
    }
    if not quiet:
        import json

        print(json.dumps(summary, indent=2))
    return summary


def _build_joint_context(joint: JointProfile) -> _JointContext:
    config = ControllerConfig.load(joint.controller_config)
    if not config.signs.verified:
        raise RuntimeError(
            f"joint {joint.hand}/{joint.name} requires verified sign configuration"
        )
    if config.hardware.motor_id is None:
        raise RuntimeError(
            f"joint {joint.hand}/{joint.name} is missing hardware.motor_id"
        )
    torque = TorqueCalibrationModel.load(joint.torque_calibration)
    baseline = BaselineModel.load(joint.baseline)
    open_raw = config.signs.position_zero_raw
    closed_raw = position_rad_to_raw(config.safety.maximum_position, config)
    return _JointContext(
        profile=joint,
        config=config,
        controller=ComplianceController(config, torque, baseline),
        motor_id=int(config.hardware.motor_id),
        target_rad=0.0,
        target_raw=0,
        safe_open_raw=open_raw + 30,
        safe_closed_raw=closed_raw - 30,
        initial_position_raw=0,
    )


def _validate_shared_bus(contexts: list[_JointContext]) -> None:
    device = contexts[0].config.hardware.device
    baud = contexts[0].config.hardware.baud_rate
    ids: set[int] = set()
    for ctx in contexts:
        hw = ctx.config.hardware
        if hw.device != device or hw.baud_rate != baud:
            raise RuntimeError(
                "all active joints must share the same device and baud_rate"
            )
        if ctx.motor_id in ids:
            raise RuntimeError(f"duplicate motor_id among active joints: {ctx.motor_id}")
        ids.add(ctx.motor_id)


def _validate_joint_limits(
    contexts: list[_JointContext],
    *,
    current_limit_A: float,
    pwm_limit_raw: int,
    temperature_limit_C: float,
    goal_pwm_raw: int,
    external_torque_limit_Nm: float,
    forever: bool,
    duration_s: float,
    hold_duration_s: float,
    maximum_travel_counts: int,
) -> None:
    if not forever:
        if not 2.0 <= duration_s <= 90.0:
            raise ValueError("contact-test duration must be between 2 and 90 seconds")
        if not 0.5 <= hold_duration_s <= 60.0:
            raise ValueError(
                "contact hold duration must be between 0.5 and 60 seconds"
            )
    if not 20 <= maximum_travel_counts <= 500:
        raise ValueError("maximum-travel-counts must be between 20 and 500")
    if not 0.05 <= external_torque_limit_Nm <= 0.50:
        raise ValueError(
            "external-torque-limit must be between 0.05 and 0.50 Nm"
        )
    for ctx in contexts:
        cfg = ctx.config
        if not 0.0 < current_limit_A <= cfg.safety.maximum_current:
            raise ValueError(
                f"current-limit exceeds safety limit on {ctx.profile.name}"
            )
        maximum_pwm_raw = round(
            cfg.safety.maximum_pwm / cfg.units.pwm_ratio_per_count
        )
        if not 1 <= pwm_limit_raw <= maximum_pwm_raw:
            raise ValueError(
                f"pwm-limit-raw exceeds safety limit on {ctx.profile.name}"
            )
        if not 1 <= goal_pwm_raw <= pwm_limit_raw:
            raise ValueError(
                "goal PWM must be positive and no greater than pwm-limit-raw"
            )
        if not 0.0 < temperature_limit_C <= cfg.safety.maximum_temperature:
            raise ValueError(
                f"temperature-limit exceeds safety limit on {ctx.profile.name}"
            )
