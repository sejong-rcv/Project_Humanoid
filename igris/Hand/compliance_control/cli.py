from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import json
import math
from pathlib import Path
import statistics
import sys
import time

from .bimanual import BimanualBalancer
from .calibration import BaselineModel, TorqueCalibrationModel, make_free_motion_sweep
from .config import ControllerConfig
from .controller import ComplianceController
from .hardware import CONTROL_TABLE, DynamixelSDKAdapter
from .logging_io import CsvControlLogger, CsvRowLogger, read_csv, write_rows
from .models import MotionDirection, RawMotorState
from .plotting import plot_log
from .simulation import (
    SyntheticGripper,
    run_synthetic,
    synthetic_calibrations,
)
from .units import position_rad_to_raw, raw_to_motor_state


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gripper-compliance",
        description="Dry-run-first XC330 1-DoF minimalist compliance control",
    )
    parser.add_argument("--config", help="controller JSON; defaults to safe placeholders")
    sub = parser.add_subparsers(dest="command", required=True)

    inspect = sub.add_parser("inspect", help="show assumptions or opt-in read-only hardware")
    inspect.add_argument("--hardware", action="store_true")
    inspect.add_argument("--confirm-hardware", default="")

    run = sub.add_parser(
        "run",
        help="run sustained single-gripper compliance from one profile",
    )
    run.add_argument(
        "--profile",
        default="config/gripper_id001_runtime.json",
        help="operation profile containing config, calibration and safe limits",
    )
    run.add_argument(
        "--duration",
        type=float,
        help="optional compliance-window override in seconds",
    )
    run.add_argument("--output", help="optional output CSV override")

    serve = sub.add_parser(
        "serve",
        help="run always-on compliance until Ctrl+C (robot deployment)",
    )
    serve.add_argument(
        "--profile",
        default="config/robot_runtime.json",
        help="robot profile with forever=true and calibration file paths",
    )
    serve.add_argument(
        "--output",
        help="optional CSV log path; default follows the profile (often disabled)",
    )

    sample = sub.add_parser(
        "sample-state",
        help="record a read-only, torque-off stationary state log",
    )
    sample.add_argument("--duration", type=float, default=5.0)
    sample.add_argument("--output", default="stationary_state.csv")
    sample.add_argument("--hardware", action="store_true")
    sample.add_argument("--confirm-hardware", default="")

    mode = sub.add_parser(
        "set-position-mode",
        help="set Operating Mode 3 only after read-back safety checks",
    )
    mode.add_argument("--hardware", action="store_true")
    mode.add_argument("--confirm-hardware", default="")

    sign_test = sub.add_parser(
        "position-sign-test",
        help="run one confirmed, low-PWM 10-count close/return test",
    )
    sign_test.add_argument("--hardware", action="store_true")
    sign_test.add_argument("--confirm-hardware", default="")

    free_acquire = sub.add_parser(
        "free-motion-acquire",
        help="run one confirmed no-contact baseline validation sweep",
    )
    free_acquire.add_argument(
        "--output", default="hardware_logs/free_motion_validation.csv"
    )
    free_acquire.add_argument("--cycles", type=int, default=1)
    free_acquire.add_argument("--hardware", action="store_true")
    free_acquire.add_argument("--confirm-hardware", default="")

    contact_test = sub.add_parser(
        "contact-test-acquire",
        help="run one bounded, low-PWM soft-object contact/compliance test",
    )
    contact_test.add_argument("--torque-calibration", required=True)
    contact_test.add_argument("--baseline", required=True)
    contact_test.add_argument("--duration", type=float, default=8.0)
    contact_test.add_argument("--hold-duration", type=float, default=2.0)
    contact_test.add_argument("--maximum-travel-counts", type=int, default=300)
    contact_test.add_argument(
        "--external-torque-limit",
        type=float,
        default=0.12,
        help="absolute external MCP torque abort limit in Nm (0.05 to 0.50)",
    )
    contact_test.add_argument("--current-limit", type=float, default=0.12)
    contact_test.add_argument("--pwm-limit-raw", type=int, default=90)
    contact_test.add_argument("--temperature-limit", type=float, default=40.0)
    contact_test.add_argument(
        "--maintain-compliance",
        action="store_true",
        help=(
            "remain in COMPLIANT_GRASP after first contact instead of "
            "transitioning immediately to HOLD"
        ),
    )
    contact_test.add_argument(
        "--output", default="hardware_logs/soft_contact_validation.csv"
    )
    contact_test.add_argument(
        "--overwrite",
        action="store_true",
        help="replace an existing contact-test output CSV",
    )
    contact_test.add_argument("--hardware", action="store_true")
    contact_test.add_argument("--confirm-hardware", default="")

    dry = sub.add_parser("dry-run", help="run a synthetic single-gripper scenario")
    dry.add_argument("--steps", type=int, default=250)
    dry.add_argument("--goal-rad", type=float, default=0.6)
    dry.add_argument("--output", default="dry_run.csv")

    free = sub.add_parser(
        "free-calibrate", help="fit directional free-motion baseline from recorded CSV"
    )
    free.add_argument("--input", required=True)
    free.add_argument("--torque-calibration", required=True)
    free.add_argument("--output", required=True)
    free.add_argument("--method", choices=("lookup", "polynomial"), default="lookup")
    free.add_argument("--bins", type=int, default=20)
    free.add_argument("--degree", type=int, default=2)

    plan = sub.add_parser(
        "free-plan",
        help="generate a dry-run-only slow close/open calibration waypoint plan",
    )
    plan.add_argument("--minimum-position", type=float, required=True)
    plan.add_argument("--maximum-position", type=float, required=True)
    plan.add_argument("--speed-rad-s", type=float, default=0.03)
    plan.add_argument("--cycles", type=int, default=2)
    plan.add_argument("--output", required=True)

    load = sub.add_parser(
        "load-calibrate", help="fit directional current-to-torque model offline"
    )
    load.add_argument("--input", required=True)
    load.add_argument("--output", required=True)

    load_point = sub.add_parser(
        "load-point-acquire",
        help="acquire one direction of a confirmed, fixed-position known-load test",
    )
    load_point.add_argument("--direction", choices=("close", "open"), required=True)
    load_point.add_argument("--target-position-raw", type=int)
    load_point.add_argument("--hold-current-position", action="store_true")
    load_point.add_argument("--approach-counts", type=int, default=10)
    load_point.add_argument("--known-torque-Nm", type=float, required=True)
    load_point.add_argument("--duration", type=float, default=2.0)
    load_point.add_argument("--repeats", type=int, default=3)
    load_point.add_argument("--arming-delay", type=float, default=0.0)
    load_point.add_argument("--recovery-delay", type=float, default=0.0)
    load_point.add_argument("--output", required=True)
    load_point.add_argument("--hardware", action="store_true")
    load_point.add_argument("--confirm-hardware", default="")

    single = sub.add_parser(
        "single", help="single gripper; synthetic unless --hardware is explicit"
    )
    _add_control_arguments(single)

    bimanual = sub.add_parser(
        "bimanual", help="two independently calibrated grippers (balance off by default)"
    )
    bimanual.add_argument("--steps", type=int, default=250)
    bimanual.add_argument("--goal-rad", type=float, default=0.6)
    bimanual.add_argument("--output", default="bimanual_dry_run.csv")
    bimanual.add_argument("--hardware", action="store_true")

    replay = sub.add_parser("replay", help="replay raw snapshots through the controller")
    replay.add_argument("--input", required=True)
    replay.add_argument("--output", required=True)
    replay.add_argument("--torque-calibration")
    replay.add_argument("--baseline")
    replay.add_argument("--synthetic-calibration", action="store_true")

    plot = sub.add_parser("plot", help="plot a controller CSV")
    plot.add_argument("--input", required=True)
    plot.add_argument("--output", required=True)
    return parser


def _add_control_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--goal-rad", type=float, default=0.6)
    parser.add_argument("--duration", type=float, default=5.0)
    parser.add_argument("--output", default="single_gripper.csv")
    parser.add_argument("--torque-calibration")
    parser.add_argument("--baseline")
    parser.add_argument("--hardware", action="store_true")
    parser.add_argument("--confirm-hardware", default="")


def _config(path: str | None) -> ControllerConfig:
    cfg = ControllerConfig() if path is None else ControllerConfig.load(path)
    cfg.validate()
    return cfg


def _direction(value: str) -> MotionDirection:
    normalized = value.strip().lower()
    aliases = {"+": "close", "positive": "close", "-": "open", "negative": "open"}
    return MotionDirection(aliases.get(normalized, normalized))


def _required_float(row: dict[str, str], key: str) -> float:
    try:
        value = float(row[key])
    except (KeyError, ValueError) as exc:
        raise ValueError(f"CSV row requires numeric {key!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"CSV field {key!r} must be finite")
    return value


def _run_inspect(args: argparse.Namespace, cfg: ControllerConfig) -> int:
    print(json.dumps({"config": cfg.to_dict(), "control_table": CONTROL_TABLE}, indent=2))
    if not args.hardware:
        print("DRY-RUN: no bus opened; hardware values remain TODO/unverified.")
        return 0
    if args.confirm_hardware != "READ_ONLY":
        raise RuntimeError(
            "read-only hardware inspection requires --confirm-hardware READ_ONLY"
        )
    adapter = _open_adapter(cfg)
    try:
        hardware = adapter.inspect()
        raw = adapter.read_state()
        converted = raw_to_motor_state(raw, cfg)
        print(
            json.dumps(
                {
                    "hardware": hardware,
                    "raw_state": asdict(raw),
                    "converted_state_unverified_signs": asdict(converted),
                },
                indent=2,
            )
        )
    finally:
        adapter.close()
    return 0


def _run_sample_state(args: argparse.Namespace, cfg: ControllerConfig) -> int:
    if not args.hardware:
        raise RuntimeError("sample-state requires explicit --hardware")
    if args.confirm_hardware != "READ_ONLY":
        raise RuntimeError(
            "sample-state requires --confirm-hardware READ_ONLY"
        )
    if not 0.5 <= args.duration <= 60.0:
        raise ValueError("sample-state duration must be between 0.5 and 60 seconds")

    adapter = _open_adapter(cfg)
    samples: list[RawMotorState] = []
    try:
        before = adapter.inspect()
        if before["torque_enable"] != 0:
            raise RuntimeError("stationary sampling requires Torque Enable 0")
        if before["hardware_error_status"] != 0:
            raise RuntimeError("hardware error status is nonzero")
        deadline = time.monotonic() + args.duration
        while time.monotonic() < deadline:
            samples.append(adapter.read_state())
        after = adapter.inspect()
        if after["torque_enable"] != 0:
            raise RuntimeError("Torque Enable changed during read-only sampling")
        if after["hardware_error_status"] != 0:
            raise RuntimeError("hardware error appeared during read-only sampling")
    finally:
        adapter.close()

    rows: list[dict[str, object]] = []
    for raw in samples:
        state = raw_to_motor_state(raw, cfg)
        rows.append(
            {
                **asdict(raw),
                "position_rad": state.position_rad,
                "velocity_rad_s": state.velocity_rad_s,
                "current_A": state.current_A,
                "pwm_ratio": state.pwm_ratio,
                "input_voltage_V": state.input_voltage_V,
                "temperature_C": state.temperature_C,
                "motion_direction": state.motion_direction.value,
            }
        )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_rows(output, rows)
    intervals = [
        right.timestamp - left.timestamp
        for left, right in zip(samples, samples[1:])
    ]
    mean_dt = statistics.fmean(intervals) if intervals else float("nan")
    summary = {
        "output": str(output),
        "sample_count": len(samples),
        "mean_sample_dt_s": mean_dt,
        "median_sample_dt_s": statistics.median(intervals)
        if intervals
        else float("nan"),
        "effective_sample_rate_hz": 1.0 / mean_dt if mean_dt > 0 else 0.0,
        "position_raw_min": min(item.present_position_raw for item in samples),
        "position_raw_max": max(item.present_position_raw for item in samples),
        "velocity_raw_min": min(item.present_velocity_raw for item in samples),
        "velocity_raw_max": max(item.present_velocity_raw for item in samples),
        "current_raw_min": min(item.present_current_raw for item in samples),
        "current_raw_max": max(item.present_current_raw for item in samples),
        "pwm_raw_min": min(item.present_pwm_raw for item in samples),
        "pwm_raw_max": max(item.present_pwm_raw for item in samples),
        "input_voltage_raw_min": min(item.input_voltage_raw for item in samples),
        "input_voltage_raw_max": max(item.input_voltage_raw for item in samples),
        "temperature_raw_min": min(item.temperature_raw for item in samples),
        "temperature_raw_max": max(item.temperature_raw for item in samples),
        "torque_enable_after": after["torque_enable"],
        "hardware_error_after": after["hardware_error_status"],
    }
    print(json.dumps(summary, indent=2))
    return 0


def _run_set_position_mode(
    args: argparse.Namespace, cfg: ControllerConfig
) -> int:
    if not args.hardware:
        raise RuntimeError("set-position-mode requires explicit --hardware")
    if args.confirm_hardware != "SET_POSITION_MODE_3":
        raise RuntimeError(
            "Operating Mode write requires "
            "--confirm-hardware SET_POSITION_MODE_3"
        )
    adapter = _open_adapter(cfg)
    try:
        before = adapter.inspect()
        if before["id"] != cfg.hardware.motor_id:
            raise RuntimeError("configured and observed motor IDs differ")
        if before["torque_enable"] != 0:
            raise RuntimeError("Operating Mode write refused: Torque Enable is not 0")
        if before["hardware_error_status"] != 0:
            raise RuntimeError(
                "Operating Mode write refused: hardware error status is nonzero"
            )
        if before["operating_mode"] != 3:
            adapter.set_position_control_mode()
            time.sleep(0.05)
        after = adapter.inspect()
        if after["operating_mode"] != 3:
            raise RuntimeError("Operating Mode read-back verification failed")
        if after["torque_enable"] != 0:
            raise RuntimeError("unexpected Torque Enable change after mode write")
        print(json.dumps({"before": before, "after": after}, indent=2))
    finally:
        adapter.close()
    return 0


def _run_position_sign_test(
    args: argparse.Namespace, cfg: ControllerConfig
) -> int:
    if not args.hardware:
        raise RuntimeError("position-sign-test requires explicit --hardware")
    if args.confirm_hardware != "RUN_LIMITED_10_COUNT_TEST":
        raise RuntimeError(
            "limited motion requires "
            "--confirm-hardware RUN_LIMITED_10_COUNT_TEST"
        )

    adapter = _open_adapter(cfg)
    torque_enabled = False
    completed = False
    start_raw: int | None = None
    outbound: list[RawMotorState] = []
    returning: list[RawMotorState] = []
    try:
        before = adapter.inspect()
        if before["operating_mode"] != 3:
            raise RuntimeError("limited motion requires Operating Mode 3")
        if before["drive_mode"] & 0x08:
            raise RuntimeError("Torque-On-by-Goal-Update must be disabled")
        if before["torque_enable"] != 0:
            raise RuntimeError("limited motion requires Torque Enable 0")
        if before["hardware_error_status"] != 0:
            raise RuntimeError("hardware error status is nonzero")

        initial = adapter.read_state()
        start_raw = initial.present_position_raw
        open_raw = cfg.signs.position_zero_raw
        closed_raw = position_rad_to_raw(cfg.safety.maximum_position, cfg)
        margin_raw = 20
        if not open_raw + margin_raw <= start_raw <= closed_raw - margin_raw:
            raise RuntimeError("start position is too close to a measured endpoint")

        prepared = adapter.prepare_limited_position_test(
            goal_position_raw=start_raw,
            goal_pwm_raw=100,
            profile_velocity_raw=3,
            profile_acceleration_raw=1,
        )
        expected = {
            "goal_position": start_raw,
            "goal_pwm": 100,
            "profile_velocity": 3,
            "profile_acceleration": 1,
            "torque_enable": 0,
        }
        if prepared != expected:
            raise RuntimeError(
                f"limited settings read-back mismatch: {prepared!r}"
            )

        adapter.set_torque_enabled_for_test(True)
        torque_enabled = True
        hold = adapter.read_state()
        _check_limited_test_sample(hold, cfg, open_raw, closed_raw)

        target_raw = start_raw + 10
        adapter.write_goal_position(target_raw)
        outbound = _sample_until(
            adapter, target_raw, cfg, open_raw, closed_raw, timeout=2.0
        )

        adapter.write_goal_position(start_raw)
        returning = _sample_until(
            adapter, start_raw, cfg, open_raw, closed_raw, timeout=2.0
        )
        completed = True
        adapter.set_torque_enabled_for_test(False)
        torque_enabled = False
        after = adapter.inspect()
        final_state = adapter.read_state()
        if after["torque_enable"] != 0:
            raise RuntimeError("Torque Enable is not 0 after limited test")

        all_samples = [hold, *outbound, *returning]
        print(
            json.dumps(
                {
                    "settings_before": before,
                    "limited_settings": prepared,
                    "start_raw": start_raw,
                    "target_raw": target_raw,
                    "final_raw": final_state.present_position_raw,
                    "outbound_samples": [asdict(item) for item in outbound],
                    "return_samples": [asdict(item) for item in returning],
                    "current_raw_min": min(
                        item.present_current_raw for item in all_samples
                    ),
                    "current_raw_max": max(
                        item.present_current_raw for item in all_samples
                    ),
                    "pwm_raw_abs_max": max(
                        abs(item.present_pwm_raw) for item in all_samples
                    ),
                    "torque_enable_after": after["torque_enable"],
                    "hardware_error_after": after["hardware_error_status"],
                },
                indent=2,
            )
        )
    finally:
        if torque_enabled:
            # On any abnormal path, disable immediately rather than attempting
            # another motion.  Surface a disable failure to the caller.
            adapter.set_torque_enabled_for_test(False)
        adapter.close()
    if not completed:
        raise RuntimeError("limited position-sign test did not complete")
    return 0


def _run_free_motion_acquire(
    args: argparse.Namespace, cfg: ControllerConfig
) -> int:
    if not args.hardware:
        raise RuntimeError("free-motion-acquire requires explicit --hardware")
    if args.confirm_hardware != "RUN_NO_CONTACT_SWEEP":
        raise RuntimeError(
            "free-motion acquisition requires "
            "--confirm-hardware RUN_NO_CONTACT_SWEEP"
        )
    if not 1 <= args.cycles <= 5:
        raise ValueError("free-motion-acquire cycles must be between 1 and 5")

    adapter = _open_adapter(cfg)
    torque_enabled = False
    watchdog_armed = False
    samples: list[dict[str, object]] = []
    acquisition_error: Exception | None = None
    after: dict[str, int] | None = None
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    row_logger = CsvRowLogger(output)
    try:
        before = adapter.inspect()
        if before["operating_mode"] != 3:
            raise RuntimeError("free-motion acquisition requires Operating Mode 3")
        if before["drive_mode"] & 0x08:
            raise RuntimeError("Torque-On-by-Goal-Update must be disabled")
        if before["torque_enable"] != 0:
            raise RuntimeError("free-motion acquisition requires Torque Enable 0")
        if before["hardware_error_status"] != 0:
            raise RuntimeError("hardware error status is nonzero")

        initial = adapter.read_state()
        open_raw = cfg.signs.position_zero_raw
        closed_raw = position_rad_to_raw(cfg.safety.maximum_position, cfg)
        safe_open_raw = open_raw + 30
        safe_closed_raw = closed_raw - 30
        if not safe_open_raw < safe_closed_raw:
            raise RuntimeError("measured travel is too small for endpoint margins")
        if not open_raw <= initial.present_position_raw <= closed_raw:
            raise RuntimeError("initial position is outside measured endpoints")

        prepared = adapter.prepare_limited_position_test(
            goal_position_raw=initial.present_position_raw,
            goal_pwm_raw=100,
            profile_velocity_raw=5,
            profile_acceleration_raw=1,
        )
        expected = {
            "goal_position": initial.present_position_raw,
            "goal_pwm": 100,
            "profile_velocity": 5,
            "profile_acceleration": 1,
            "torque_enable": 0,
        }
        if prepared != expected:
            raise RuntimeError(
                f"free-motion settings read-back mismatch: {prepared!r}"
            )

        adapter.set_bus_watchdog_for_test(25)  # 25 * 20 ms = 500 ms
        watchdog_armed = True
        adapter.set_torque_enabled_for_test(True)
        torque_enabled = True
        _acquire_motion_leg(
            adapter,
            cfg,
            target_raw=safe_open_raw,
            intended_direction="open",
            phase="preposition_open",
            cycle=0,
            open_raw=open_raw,
            closed_raw=closed_raw,
            timeout=15.0,
            rows=samples,
            row_logger=row_logger,
        )
        for cycle in range(1, args.cycles + 1):
            _acquire_motion_leg(
                adapter,
                cfg,
                target_raw=safe_closed_raw,
                intended_direction="close",
                phase="validation_close",
                cycle=cycle,
                open_raw=open_raw,
                closed_raw=closed_raw,
                timeout=20.0,
                rows=samples,
                row_logger=row_logger,
            )
            _acquire_motion_leg(
                adapter,
                cfg,
                target_raw=safe_open_raw,
                intended_direction="open",
                phase="validation_open",
                cycle=cycle,
                open_raw=open_raw,
                closed_raw=closed_raw,
                timeout=20.0,
                rows=samples,
                row_logger=row_logger,
            )
    except Exception as exc:  # preserve partial measurements for diagnosis
        acquisition_error = exc
    finally:
        disable_error: Exception | None = None
        if torque_enabled:
            try:
                adapter.set_torque_enabled_for_test(False)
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
            after = adapter.inspect()
        except Exception as exc:
            if acquisition_error is None:
                acquisition_error = exc
        row_logger.close()
        adapter.close()
        if disable_error is not None:
            raise RuntimeError(
                f"CRITICAL: Torque Disable verification failed: {disable_error}"
            ) from disable_error

    if after is None or after["torque_enable"] != 0:
        raise RuntimeError("Torque Enable 0 was not verified after acquisition")
    if acquisition_error is not None:
        suffix = f"; partial log: {output}" if samples else ""
        raise RuntimeError(f"free-motion acquisition failed: {acquisition_error}{suffix}")

    timestamps = [float(row["timestamp"]) for row in samples]
    intervals = [
        right - left for left, right in zip(timestamps, timestamps[1:])
    ]
    currents = [int(row["present_current_raw"]) for row in samples]
    pwms = [int(row["present_pwm_raw"]) for row in samples]
    summary = {
        "output": str(output),
        "cycles": args.cycles,
        "sample_count": len(samples),
        "effective_sample_rate_hz": (
            1.0 / statistics.fmean(intervals) if intervals else 0.0
        ),
        "position_raw_start": int(samples[0]["present_position_raw"]),
        "position_raw_end": int(samples[-1]["present_position_raw"]),
        "current_raw_min": min(currents),
        "current_raw_max": max(currents),
        "pwm_raw_abs_max": max(abs(value) for value in pwms),
        "temperature_C_max": max(float(row["temperature_C"]) for row in samples),
        "input_voltage_V_min": min(float(row["input_voltage_V"]) for row in samples),
        "torque_enable_after": after["torque_enable"],
        "hardware_error_after": after["hardware_error_status"],
    }
    print(json.dumps(summary, indent=2))
    return 0


def _run_load_point_acquire(
    args: argparse.Namespace, cfg: ControllerConfig
) -> int:
    if not args.hardware:
        raise RuntimeError("load-point-acquire requires explicit --hardware")
    if args.confirm_hardware != "RUN_KNOWN_LOAD_HOLD":
        raise RuntimeError(
            "known-load acquisition requires "
            "--confirm-hardware RUN_KNOWN_LOAD_HOLD"
        )
    if not 0.5 <= args.duration <= 10.0:
        raise ValueError("load-point duration must be between 0.5 and 10 seconds")
    if not 1 <= args.repeats <= 10:
        raise ValueError("load-point repeats must be between 1 and 10")
    if not 0.0 <= args.arming_delay <= 30.0:
        raise ValueError("arming-delay must be between 0 and 30 seconds")
    if not 0.0 <= args.recovery_delay <= 30.0:
        raise ValueError("recovery-delay must be between 0 and 30 seconds")
    if not math.isfinite(args.known_torque_Nm):
        raise ValueError("known torque must be finite")
    if not 0 <= args.approach_counts <= 20:
        raise ValueError("approach-counts must be between 0 and 20")
    if args.hold_current_position and args.target_position_raw is not None:
        raise ValueError(
            "use either --hold-current-position or --target-position-raw, not both"
        )
    if not args.hold_current_position and args.target_position_raw is None:
        raise ValueError(
            "load-point acquisition requires a target or --hold-current-position"
        )

    output = Path(args.output)
    if output.exists():
        raise RuntimeError(f"refusing to overwrite existing load-point log: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    row_logger = CsvRowLogger(output)
    adapter = _open_adapter(cfg)
    torque_enabled = False
    watchdog_armed = False
    acquisition_error: Exception | None = None
    after: dict[str, int] | None = None
    rows: list[dict[str, object]] = []
    try:
        before = adapter.inspect()
        if before["operating_mode"] != 3:
            raise RuntimeError("known-load acquisition requires Operating Mode 3")
        if before["drive_mode"] & 0x08:
            raise RuntimeError("Torque-On-by-Goal-Update must be disabled")
        if before["torque_enable"] != 0:
            raise RuntimeError("known-load acquisition requires Torque Enable 0")
        if before["hardware_error_status"] != 0:
            raise RuntimeError("hardware error status is nonzero")

        initial = adapter.read_state()
        open_raw = cfg.signs.position_zero_raw
        closed_raw = position_rad_to_raw(cfg.safety.maximum_position, cfg)
        safe_open_raw = open_raw + 30
        safe_closed_raw = closed_raw - 30
        target_raw = (
            initial.present_position_raw
            if args.hold_current_position
            else int(args.target_position_raw)
        )
        if not safe_open_raw <= target_raw <= safe_closed_raw:
            raise RuntimeError("load-point target is outside the safe endpoint margins")
        if abs(initial.present_position_raw - target_raw) > 100:
            raise RuntimeError(
                "initial position must be within 100 counts of the load-point target"
            )
        signed_approach = (
            -args.approach_counts
            if args.direction == "close"
            else args.approach_counts
        )
        approach_raw = target_raw + signed_approach
        if not safe_open_raw <= approach_raw <= safe_closed_raw:
            raise RuntimeError("directional approach is outside safe endpoint margins")

        prepared = adapter.prepare_limited_position_test(
            goal_position_raw=initial.present_position_raw,
            goal_pwm_raw=100,
            profile_velocity_raw=3,
            profile_acceleration_raw=1,
        )
        expected = {
            "goal_position": initial.present_position_raw,
            "goal_pwm": 100,
            "profile_velocity": 3,
            "profile_acceleration": 1,
            "torque_enable": 0,
        }
        if prepared != expected:
            raise RuntimeError(
                f"known-load settings read-back mismatch: {prepared!r}"
            )

        adapter.set_bus_watchdog_for_test(25)
        watchdog_armed = True
        adapter.set_torque_enabled_for_test(True)
        torque_enabled = True
        _hold_load_point_for_delay(
            adapter,
            cfg,
            open_raw,
            closed_raw,
            target_raw,
            args.arming_delay,
            "ARMED: torque is on; release the supported known load now",
        )
        for repeat in range(1, args.repeats + 1):
            if args.approach_counts:
                adapter.write_goal_position(approach_raw)
                _sample_until(
                    adapter,
                    approach_raw,
                    cfg,
                    open_raw,
                    closed_raw,
                    timeout=2.0,
                    position_tolerance_raw=5,
                    refresh_goal=True,
                )
            adapter.write_goal_position(target_raw)
            _sample_until(
                adapter,
                target_raw,
                cfg,
                open_raw,
                closed_raw,
                timeout=2.0,
                position_tolerance_raw=15,
                refresh_goal=True,
            )

            settle_deadline = time.monotonic() + 0.5
            while time.monotonic() < settle_deadline:
                adapter.write_goal_position(target_raw)
                sample = adapter.read_state()
                _check_load_point_sample(
                    sample, cfg, open_raw, closed_raw, target_raw
                )
                time.sleep(cfg.admittance.control_dt)

            deadline = time.monotonic() + args.duration
            while time.monotonic() < deadline:
                loop_start = time.monotonic()
                adapter.write_goal_position(target_raw)
                raw = adapter.read_state()
                _check_load_point_sample(raw, cfg, open_raw, closed_raw, target_raw)
                state = raw_to_motor_state(raw, cfg)
                row = {
                    **asdict(raw),
                    "position_rad": state.position_rad,
                    "velocity_rad_s": state.velocity_rad_s,
                    "current_A": state.current_A,
                    "pwm_ratio": state.pwm_ratio,
                    "input_voltage_V": state.input_voltage_V,
                    "temperature_C": state.temperature_C,
                    "direction": args.direction,
                    "known_torque_Nm": args.known_torque_Nm,
                    "target_position_raw": target_raw,
                    "repeat": repeat,
                }
                rows.append(row)
                row_logger.write(row)
                remaining = cfg.admittance.control_dt - (
                    time.monotonic() - loop_start
                )
                if remaining > 0:
                    time.sleep(remaining)
        _hold_load_point_for_delay(
            adapter,
            cfg,
            open_raw,
            closed_raw,
            target_raw,
            args.recovery_delay,
            "SAMPLES_COMPLETE: support the known load again before torque off",
        )
    except KeyboardInterrupt:
        acquisition_error = RuntimeError("known-load acquisition interrupted")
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
            after = adapter.inspect()
        except Exception as exc:
            if acquisition_error is None:
                acquisition_error = exc
        row_logger.close()
        adapter.close()
        if disable_error is not None:
            raise RuntimeError(
                f"CRITICAL: Torque Disable verification failed: {disable_error}"
            ) from disable_error

    if after is None or after["torque_enable"] != 0:
        raise RuntimeError("Torque Enable 0 was not verified after load acquisition")
    if acquisition_error is not None:
        suffix = f"; partial log: {output}" if rows else ""
        raise RuntimeError(f"load-point acquisition failed: {acquisition_error}{suffix}")
    if not rows:
        raise RuntimeError("load-point acquisition produced no samples")

    currents = [float(row["current_A"]) for row in rows]
    pwms = [int(row["present_pwm_raw"]) for row in rows]
    summary = {
        "output": str(output),
        "direction": args.direction,
        "known_torque_Nm": args.known_torque_Nm,
        "target_position_raw": target_raw,
        "repeats": args.repeats,
        "sample_count": len(rows),
        "current_A_mean": statistics.fmean(currents),
        "current_A_std": statistics.pstdev(currents),
        "current_raw_min": min(int(row["present_current_raw"]) for row in rows),
        "current_raw_max": max(int(row["present_current_raw"]) for row in rows),
        "pwm_raw_abs_max": max(abs(value) for value in pwms),
        "temperature_C_max": max(float(row["temperature_C"]) for row in rows),
        "input_voltage_V_min": min(float(row["input_voltage_V"]) for row in rows),
        "position_raw_final": int(rows[-1]["present_position_raw"]),
        "torque_enable_after": after["torque_enable"],
        "bus_watchdog_after": after["bus_watchdog"],
        "hardware_error_after": after["hardware_error_status"],
    }
    print(json.dumps(summary, indent=2))
    return 0


def _run_contact_test_acquire(
    args: argparse.Namespace, cfg: ControllerConfig
) -> int:
    if not args.hardware:
        raise RuntimeError("contact-test-acquire requires explicit --hardware")
    if args.confirm_hardware != "RUN_SOFT_CONTACT_TEST":
        raise RuntimeError(
            "soft contact test requires --confirm-hardware RUN_SOFT_CONTACT_TEST"
        )
    if not cfg.signs.verified:
        raise RuntimeError("soft contact test requires verified sign configuration")
    forever = bool(getattr(args, "forever", False))
    if not forever:
        if not 2.0 <= args.duration <= 90.0:
            raise ValueError(
                "contact-test duration must be between 2 and 90 seconds"
            )
        if not 0.5 <= args.hold_duration <= 60.0:
            raise ValueError(
                "contact hold duration must be between 0.5 and 60 seconds"
            )
    if not 20 <= args.maximum_travel_counts <= 500:
        raise ValueError("maximum-travel-counts must be between 20 and 500")
    if not 0.05 <= args.external_torque_limit <= 0.50:
        raise ValueError(
            "external-torque-limit must be between 0.05 and 0.50 Nm"
        )
    current_limit = float(getattr(args, "current_limit", 0.12))
    pwm_limit_raw = int(getattr(args, "pwm_limit_raw", 90))
    temperature_limit = float(getattr(args, "temperature_limit", 40.0))
    goal_pwm_raw = int(getattr(args, "goal_pwm_raw", 80))
    if not 0.0 < current_limit <= cfg.safety.maximum_current:
        raise ValueError("current-limit exceeds the controller safety limit")
    maximum_pwm_raw = round(
        cfg.safety.maximum_pwm / cfg.units.pwm_ratio_per_count
    )
    if not 1 <= pwm_limit_raw <= maximum_pwm_raw:
        raise ValueError("pwm-limit-raw exceeds the controller safety limit")
    if not 1 <= goal_pwm_raw <= pwm_limit_raw:
        raise ValueError(
            "goal PWM must be positive and no greater than pwm-limit-raw"
        )
    if not 0.0 < temperature_limit <= cfg.safety.maximum_temperature:
        raise ValueError(
            "temperature-limit exceeds the controller safety limit"
        )

    torque_model, baseline = _load_models(
        args.torque_calibration, args.baseline
    )
    controller = ComplianceController(cfg, torque_model, baseline)
    output_arg = getattr(args, "output", None)
    output: Path | None
    row_logger: CsvRowLogger | None
    if output_arg in (None, ""):
        output = None
        row_logger = None
    else:
        output = Path(output_arg)
        if output.exists() and not args.overwrite:
            raise RuntimeError(
                f"refusing to overwrite existing contact log: {output}"
            )
        output.parent.mkdir(parents=True, exist_ok=True)
        row_logger = CsvRowLogger(output)
    adapter = _open_adapter(cfg)
    torque_enabled = False
    watchdog_armed = False
    acquisition_error: Exception | None = None
    after: dict[str, int] | None = None
    sample_count = 0
    start_position_raw: int | None = None
    last_row: dict[str, object] | None = None
    first_contact_row: dict[str, object] | None = None
    peak_external_torque_Nm = 0.0
    current_raw_min: int | None = None
    current_raw_max: int | None = None
    pwm_raw_abs_max = 0
    temperature_C_max = 0.0
    input_voltage_V_min: float | None = None
    contact_timestamp: float | None = None
    contact_detection_armed = False
    completion_reason = (
        "interrupted_without_contact" if forever else "duration_without_contact"
    )
    target_raw: int | None = None
    try:
        before = adapter.inspect()
        before, preparation_actions = _ensure_position_mode_ready(
            adapter, before, cfg
        )
        if before["drive_mode"] & 0x08:
            raise RuntimeError("Torque-On-by-Goal-Update must be disabled")
        if preparation_actions:
            print(
                json.dumps(
                    {"hardware_preparation": preparation_actions},
                    indent=2,
                ),
                flush=True,
            )
        if forever and not getattr(args, "quiet", False):
            print(
                json.dumps(
                    {
                        "mode": "forever",
                        "torque_calibration": str(args.torque_calibration),
                        "baseline": str(args.baseline),
                        "output": None if output is None else str(output),
                    },
                    indent=2,
                ),
                flush=True,
            )

        initial = adapter.read_state()
        open_raw = cfg.signs.position_zero_raw
        closed_raw = position_rad_to_raw(cfg.safety.maximum_position, cfg)
        safe_open_raw = open_raw + 30
        safe_closed_raw = closed_raw - 30
        if not safe_open_raw <= initial.present_position_raw <= safe_closed_raw:
            raise RuntimeError("contact-test start is outside safe endpoint margins")
        target_raw = min(
            initial.present_position_raw + args.maximum_travel_counts,
            safe_closed_raw,
        )
        if target_raw - initial.present_position_raw < 20:
            raise RuntimeError("insufficient safe closing travel for contact test")
        target_rad = (
            target_raw - cfg.signs.position_zero_raw
        ) * cfg.signs.position_sign * cfg.units.position_rad_per_count

        prepared = adapter.prepare_limited_position_test(
            goal_position_raw=initial.present_position_raw,
            goal_pwm_raw=goal_pwm_raw,
            # The 50 Hz outer loop already rate-limits every goal. A nonzero
            # internal profile would be regenerated on every goal update and
            # can prevent the trajectory from advancing.
            profile_velocity_raw=0,
            profile_acceleration_raw=0,
        )
        expected = {
            "goal_pwm": goal_pwm_raw,
            "profile_velocity": 0,
            "profile_acceleration": 0,
            "torque_enable": 0,
        }
        if (
            abs(prepared["goal_position"] - initial.present_position_raw) > 2
            or any(prepared[key] != value for key, value in expected.items())
        ):
            raise RuntimeError(
                f"soft contact settings read-back mismatch: {prepared!r}"
            )

        adapter.set_bus_watchdog_for_test(25)
        watchdog_armed = True
        adapter.set_torque_enabled_for_test(True)
        torque_enabled = True
        deadline = (
            None if forever else time.monotonic() + args.duration
        )
        while deadline is None or time.monotonic() < deadline:
            loop_start = time.monotonic()
            raw = adapter.read_state()
            _check_contact_test_sample(
                raw,
                cfg,
                safe_open_raw,
                safe_closed_raw,
                current_limit_A=current_limit,
                pwm_limit_raw=pwm_limit_raw,
                temperature_limit_C=temperature_limit,
            )
            state = raw_to_motor_state(raw, cfg)
            if (
                not contact_detection_armed
                and raw.present_position_raw - initial.present_position_raw >= 10
                and state.motion_direction is MotionDirection.CLOSE
            ):
                # Directional free-motion baselines do not represent the
                # torque-on, zero-error rest current at startup. Arm only after
                # real closing motion and discard the startup EMA transient.
                controller.estimator.filtered = 0.0
                controller.estimator.contact = False
                contact_detection_armed = True
            if contact_timestamp is None:
                command = "close"
            elif args.maintain_compliance:
                command = "comply"
            else:
                command = "hold"
            result = controller.update(
                raw,
                target_rad,
                command,
                now=time.monotonic(),
                contact_detection_enabled=contact_detection_armed,
            )
            applied_goal_raw: int | None = None
            if result.write_allowed and result.goal_position_rad is not None:
                applied_goal_raw = min(
                    max(
                        position_rad_to_raw(result.goal_position_rad, cfg),
                        safe_open_raw,
                    ),
                    safe_closed_raw,
                )
            row = {
                **result.record.to_dict(),
                "goal_position_applied_raw": applied_goal_raw,
                "contact_elapsed_s": (
                    ""
                    if contact_timestamp is None
                    else raw.timestamp - contact_timestamp
                ),
                "test_target_raw": target_raw,
                "contact_detection_armed": contact_detection_armed,
            }
            sample_count += 1
            if start_position_raw is None:
                start_position_raw = int(row["present_position_raw"])
            last_row = row
            tau = abs(float(row["tau_external_filtered"]))
            if tau > peak_external_torque_Nm:
                peak_external_torque_Nm = tau
            current_raw = int(row["present_current_raw"])
            if current_raw_min is None or current_raw < current_raw_min:
                current_raw_min = current_raw
            if current_raw_max is None or current_raw > current_raw_max:
                current_raw_max = current_raw
            pwm_abs = abs(int(row["present_pwm_raw"]))
            if pwm_abs > pwm_raw_abs_max:
                pwm_raw_abs_max = pwm_abs
            temperature_C = float(row["temperature_C"])
            if temperature_C > temperature_C_max:
                temperature_C_max = temperature_C
            voltage_V = float(row["input_voltage_V"])
            if input_voltage_V_min is None or voltage_V < input_voltage_V_min:
                input_voltage_V_min = voltage_V
            if row_logger is not None:
                row_logger.write(row)
            on_sample = getattr(args, "on_sample", None)
            if on_sample is not None:
                on_sample(row)
            if result.record.safety_flags:
                raise RuntimeError(
                    "controller safety fault: "
                    + ",".join(result.record.safety_flags)
                )
            if (
                abs(result.record.tau_external_filtered)
                > args.external_torque_limit
            ):
                raise RuntimeError(
                    f"{args.external_torque_limit:g} Nm soft-contact "
                    "load limit exceeded"
                )
            if applied_goal_raw is None:
                raise RuntimeError("controller refused a contact-test goal write")
            adapter.write_goal_position(applied_goal_raw)

            if result.record.contact and contact_timestamp is None:
                contact_timestamp = raw.timestamp
                first_contact_row = row
                completion_reason = (
                    "compliance_window_complete"
                    if args.maintain_compliance
                    else "contact_hold_complete"
                )
                if forever:
                    completion_reason = "forever_compliance_interrupted"
            if (
                not forever
                and contact_timestamp is not None
                and raw.timestamp - contact_timestamp >= args.hold_duration
            ):
                break
            if (
                contact_timestamp is None
                and abs(raw.present_position_raw - target_raw) <= 5
                and abs(raw.present_velocity_raw) <= 2
            ):
                completion_reason = "travel_limit_without_contact"
                break
            remaining = cfg.admittance.control_dt - (
                time.monotonic() - loop_start
            )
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
            after = adapter.inspect()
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
        suffix = (
            f"; partial log: {output}"
            if sample_count and output is not None
            else ""
        )
        raise RuntimeError(f"soft contact test failed: {acquisition_error}{suffix}")
    if sample_count == 0 or last_row is None or start_position_raw is None:
        raise RuntimeError("soft contact test produced no samples")
    if (
        current_raw_min is None
        or current_raw_max is None
        or input_voltage_V_min is None
    ):
        raise RuntimeError("soft contact test produced incomplete samples")

    summary = {
        "output": None if output is None else str(output),
        "completion_reason": completion_reason,
        "sample_count": sample_count,
        "start_position_raw": start_position_raw,
        "target_position_raw": target_raw,
        "final_position_raw": int(last_row["present_position_raw"]),
        "contact_detected": first_contact_row is not None,
        "contact_detection_armed": contact_detection_armed,
        "contact_position_raw": (
            None
            if first_contact_row is None
            else int(first_contact_row["present_position_raw"])
        ),
        "peak_external_torque_Nm": peak_external_torque_Nm,
        "current_raw_min": current_raw_min,
        "current_raw_max": current_raw_max,
        "pwm_raw_abs_max": pwm_raw_abs_max,
        "temperature_C_max": temperature_C_max,
        "input_voltage_V_min": input_voltage_V_min,
        "torque_enable_after": after["torque_enable"],
        "bus_watchdog_after": after["bus_watchdog"],
        "hardware_error_after": after["hardware_error_status"],
    }
    result_holder = getattr(args, "result_holder", None)
    if result_holder is not None:
        result_holder.clear()
        result_holder.update(summary)
    if not getattr(args, "quiet", False):
        print(json.dumps(summary, indent=2))
    return 0


def _run_profile(args: argparse.Namespace, _cfg: ControllerConfig) -> int:
    from .api import run_compliance

    result = run_compliance(
        args.profile,
        duration_s=args.duration,
        output=args.output,
    )
    payload = asdict(result)
    payload["output"] = None if result.output is None else str(result.output)
    print(json.dumps(payload, indent=2))
    return 0


def _run_serve(args: argparse.Namespace, _cfg: ControllerConfig) -> int:
    from .api import run_compliance
    from .profile import ComplianceProfile

    profile = ComplianceProfile.load(args.profile)
    active = profile.active_joints()
    print(
        json.dumps(
            {
                "command": "serve",
                "profile": str(args.profile),
                "forever": True,
                "options": {
                    "thumb": profile.options.thumb,
                    "bimanual": profile.options.bimanual,
                    "bimanual_balance": profile.options.bimanual_balance,
                },
                "active_joints": [
                    {
                        "hand": joint.hand,
                        "name": joint.name,
                        "role": joint.role,
                        "controller_config": str(joint.controller_config),
                        "torque_calibration": str(joint.torque_calibration),
                        "baseline": str(joint.baseline),
                    }
                    for joint in active
                ],
                "note": (
                    "Toggle options.thumb / options.bimanual in the profile. "
                    "Update joint calibration JSON files and restart serve to "
                    "apply a new calibration."
                ),
            },
            indent=2,
        ),
        flush=True,
    )
    result = run_compliance(
        args.profile,
        forever=True,
        output=args.output,
    )
    payload = asdict(result)
    payload["output"] = None if result.output is None else str(result.output)
    print(json.dumps(payload, indent=2))
    return 0


def _check_contact_test_sample(
    sample: RawMotorState,
    cfg: ControllerConfig,
    safe_open_raw: int,
    safe_closed_raw: int,
    *,
    current_limit_A: float = 0.12,
    pwm_limit_raw: int = 90,
    temperature_limit_C: float = 40.0,
) -> None:
    if not sample.communication_ok:
        raise RuntimeError("communication error during soft contact test")
    if not safe_open_raw <= sample.present_position_raw <= safe_closed_raw:
        raise RuntimeError("soft contact test left safe endpoint margins")
    if (
        abs(sample.present_current_raw * cfg.units.current_A_per_count)
        > current_limit_A
    ):
        raise RuntimeError(
            f"{current_limit_A:g} A soft-contact current limit exceeded"
        )
    if abs(sample.present_pwm_raw) > pwm_limit_raw:
        raise RuntimeError(
            f"soft-contact PWM exceeded {pwm_limit_raw} raw"
        )
    if (
        sample.temperature_raw * cfg.units.temperature_C_per_count
        > temperature_limit_C
    ):
        raise RuntimeError(
            f"{temperature_limit_C:g} C soft-contact temperature limit exceeded"
        )


def _check_load_point_sample(
    sample: RawMotorState,
    cfg: ControllerConfig,
    open_raw: int,
    closed_raw: int,
    target_raw: int,
) -> None:
    _check_limited_test_sample(sample, cfg, open_raw, closed_raw)
    if abs(sample.present_position_raw - target_raw) > 15:
        raise RuntimeError("known load displaced the joint more than 15 raw counts")


def _hold_load_point_for_delay(
    adapter: DynamixelSDKAdapter,
    cfg: ControllerConfig,
    open_raw: int,
    closed_raw: int,
    target_raw: int,
    duration: float,
    message: str,
) -> None:
    if duration <= 0:
        return
    print(f"{message}; window={duration:.1f}s", flush=True)
    deadline = time.monotonic() + duration
    while time.monotonic() < deadline:
        loop_start = time.monotonic()
        adapter.write_goal_position(target_raw)
        sample = adapter.read_state()
        _check_load_point_sample(sample, cfg, open_raw, closed_raw, target_raw)
        remaining = cfg.admittance.control_dt - (time.monotonic() - loop_start)
        if remaining > 0:
            time.sleep(remaining)


def _acquire_motion_leg(
    adapter: DynamixelSDKAdapter,
    cfg: ControllerConfig,
    target_raw: int,
    intended_direction: str,
    phase: str,
    cycle: int,
    open_raw: int,
    closed_raw: int,
    timeout: float,
    rows: list[dict[str, object]],
    row_logger: CsvRowLogger,
) -> None:
    adapter.write_goal_position(target_raw)
    deadline = time.monotonic() + timeout
    stable_samples = 0
    while time.monotonic() < deadline:
        loop_start = time.monotonic()
        raw = adapter.read_state()
        _check_limited_test_sample(raw, cfg, open_raw, closed_raw)
        state = raw_to_motor_state(raw, cfg)
        row = {
            **asdict(raw),
            "position_rad": state.position_rad,
            "velocity_rad_s": state.velocity_rad_s,
            "current_A": state.current_A,
            "pwm_ratio": state.pwm_ratio,
            "input_voltage_V": state.input_voltage_V,
            "temperature_C": state.temperature_C,
            "motion_direction": state.motion_direction.value,
            "intended_direction": intended_direction,
            "phase": phase,
            "cycle": cycle,
            "goal_position_raw": target_raw,
        }
        rows.append(row)
        row_logger.write(row)
        if (
            abs(raw.present_position_raw - target_raw) <= 2
            and abs(raw.present_velocity_raw) <= 2
        ):
            stable_samples += 1
            if stable_samples >= 3:
                return
        else:
            stable_samples = 0
        remaining = cfg.admittance.control_dt - (time.monotonic() - loop_start)
        if remaining > 0:
            time.sleep(remaining)
    raise RuntimeError(
        f"{phase} timed out before reaching raw goal {target_raw}"
    )


def _sample_until(
    adapter: DynamixelSDKAdapter,
    target_raw: int,
    cfg: ControllerConfig,
    open_raw: int,
    closed_raw: int,
    timeout: float,
    position_tolerance_raw: int = 2,
    refresh_goal: bool = False,
) -> list[RawMotorState]:
    samples: list[RawMotorState] = []
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if refresh_goal:
            # Known-load holds arm a short Bus Watchdog. Refresh the goal while
            # waiting so a mechanically slow approach cannot expire it.
            adapter.write_goal_position(target_raw)
        sample = adapter.read_state()
        samples.append(sample)
        _check_limited_test_sample(sample, cfg, open_raw, closed_raw)
        if (
            abs(sample.present_position_raw - target_raw) <= position_tolerance_raw
            and abs(sample.present_velocity_raw) <= 1
        ):
            return samples
    raise RuntimeError(
        f"limited motion timed out before reaching raw goal {target_raw}"
    )


def _check_limited_test_sample(
    sample: RawMotorState,
    cfg: ControllerConfig,
    open_raw: int,
    closed_raw: int,
) -> None:
    if not sample.communication_ok:
        raise RuntimeError("communication error during limited motion")
    if not open_raw <= sample.present_position_raw <= closed_raw:
        raise RuntimeError("position left measured endpoint range")
    if abs(sample.present_current_raw * cfg.units.current_A_per_count) > 0.20:
        raise RuntimeError("0.20 A sign-test current limit exceeded")
    if abs(sample.present_pwm_raw) > 110:
        raise RuntimeError("sign-test PWM exceeded expected limited value")
    if sample.temperature_raw * cfg.units.temperature_C_per_count > 40.0:
        raise RuntimeError("40 C sign-test temperature limit exceeded")


def _run_dry(args: argparse.Namespace, cfg: ControllerConfig) -> int:
    records = run_synthetic(cfg, args.steps, args.goal_rad)
    with CsvControlLogger(args.output) as logger:
        for record in records:
            logger.write(record)
    max_load = max(abs(record.tau_external_filtered) for record in records)
    print(
        f"wrote {len(records)} synthetic records to {args.output}; "
        f"peak estimated generalized load={max_load:.4f} Nm"
    )
    return 0


def _run_load_calibration(args: argparse.Namespace) -> int:
    samples = []
    for row in read_csv(args.input):
        current = _required_float(row, "current_A")
        if row.get("known_torque_Nm", ""):
            known_torque = _required_float(row, "known_torque_Nm")
        else:
            known_torque = _required_float(row, "known_load_N") * _required_float(
                row, "lever_arm_m"
            )
        samples.append((current, known_torque, _direction(row["direction"])))
    model = TorqueCalibrationModel.fit(samples)
    model.save(args.output)
    print(f"saved directional current-to-torque calibration to {args.output}")
    return 0


def _run_free_calibration(args: argparse.Namespace) -> int:
    torque_model = TorqueCalibrationModel.load(args.torque_calibration)
    samples = []
    for row in read_csv(args.input):
        direction = _direction(row["direction"])
        position = _required_float(row, "position_rad")
        current = _required_float(row, "current_A")
        tau_motor = torque_model.evaluate(current, direction)
        samples.append((position, tau_motor, direction))
    if args.method == "lookup":
        model = BaselineModel.fit_lookup(samples, bins=args.bins)
    else:
        model = BaselineModel.fit_polynomial(samples, degree=args.degree)
    model.save(args.output)
    print(f"saved {args.method} free-motion baseline to {args.output}")
    return 0


def _run_free_plan(args: argparse.Namespace, cfg: ControllerConfig) -> int:
    plan = make_free_motion_sweep(
        args.minimum_position,
        args.maximum_position,
        args.speed_rad_s,
        cfg.admittance.control_dt,
        args.cycles,
    )
    with Path(args.output).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("timestamp", "goal_position_rad", "direction"))
        writer.writerows((t, q, direction.value) for t, q, direction in plan)
    print(
        f"wrote {len(plan)} inert waypoints to {args.output}; no hardware was opened"
    )
    return 0


def _load_models(
    torque_path: str | None,
    baseline_path: str | None,
    synthetic: bool = False,
) -> tuple[TorqueCalibrationModel, BaselineModel]:
    if synthetic:
        return synthetic_calibrations()
    if not torque_path or not baseline_path:
        raise RuntimeError(
            "physical/replay control needs --torque-calibration and --baseline; "
            "synthetic coefficients are never used implicitly"
        )
    return TorqueCalibrationModel.load(torque_path), BaselineModel.load(baseline_path)


def _run_single(args: argparse.Namespace, cfg: ControllerConfig) -> int:
    if not args.hardware:
        synthetic_args = argparse.Namespace(
            steps=max(1, round(args.duration / cfg.admittance.control_dt)),
            goal_rad=args.goal_rad,
            output=args.output,
        )
        return _run_dry(synthetic_args, cfg)
    if args.confirm_hardware != "I_UNDERSTAND_GOAL_WRITES_CAN_MOVE_THE_GRIPPER":
        raise RuntimeError(
            "hardware goal writes require --confirm-hardware "
            "I_UNDERSTAND_GOAL_WRITES_CAN_MOVE_THE_GRIPPER"
        )
    if not cfg.signs.verified:
        raise RuntimeError("hardware control refused: config.signs.verified is false")
    torque, baseline = _load_models(args.torque_calibration, args.baseline)
    adapter = _open_adapter(cfg)
    controller = ComplianceController(cfg, torque, baseline)
    try:
        status = adapter.inspect()
        if status["operating_mode"] not in (3, 5):
            raise RuntimeError(
                "existing Operating Mode is not Position(3) or Current-based "
                "Position(5); software will not change it"
            )
        if (
            cfg.hardware.operating_mode is not None
            and status["operating_mode"] != cfg.hardware.operating_mode
        ):
            raise RuntimeError("configured and observed Operating Mode differ")
        deadline = time.monotonic() + args.duration
        with CsvControlLogger(args.output) as logger:
            while time.monotonic() < deadline:
                start = time.monotonic()
                raw = adapter.read_state()
                result = controller.update(
                    raw, args.goal_rad, "close", now=time.monotonic()
                )
                logger.write(result.record)
                if not result.write_allowed or result.goal_position_rad is None:
                    break
                adapter.write_goal_position(
                    position_rad_to_raw(result.goal_position_rad, cfg)
                )
                remaining = cfg.admittance.control_dt - (time.monotonic() - start)
                if remaining > 0:
                    time.sleep(remaining)
    finally:
        # Deliberately do not change Torque Enable; ownership stays external.
        adapter.close()
    return 0


def _run_bimanual(args: argparse.Namespace, cfg: ControllerConfig) -> int:
    if args.hardware:
        raise RuntimeError(
            "bimanual hardware execution is intentionally disabled until each "
            "single gripper is calibrated and validated"
        )
    torque, baseline_left = synthetic_calibrations()
    _, baseline_right = synthetic_calibrations()
    left = ComplianceController(cfg, torque, baseline_left)
    torque_right, _ = synthetic_calibrations()
    right = ComplianceController(cfg, torque_right, baseline_right)
    left_plant = SyntheticGripper(cfg, motor_id=1)
    right_plant = SyntheticGripper(cfg, motor_id=2)
    balance = BimanualBalancer(cfg.bimanual)
    dt = cfg.admittance.control_dt
    with CsvControlLogger(args.output) as logger:
        for index in range(args.steps):
            timestamp = index * dt
            left_external = 0.0 if index < args.steps // 4 else -0.08
            right_external = 0.0 if index < args.steps // 4 else -0.04
            left_result = left.update(
                left_plant.sample(timestamp, left_external, baseline_left),
                args.goal_rad,
                now=timestamp,
            )
            right_result = right.update(
                right_plant.sample(timestamp, right_external, baseline_right),
                args.goal_rad,
                now=timestamp,
            )
            loads = balance.update(
                left_result.record.generalized_grasp_load,
                right_result.record.generalized_grasp_load,
                dt,
            )
            logger.write(
                left_result.record,
                {
                    "side": "left",
                    "common_load": loads.common_load,
                    "differential_load": loads.differential_load,
                    "balance_offset": loads.left_balance_offset,
                },
            )
            logger.write(
                right_result.record,
                {
                    "side": "right",
                    "common_load": loads.common_load,
                    "differential_load": loads.differential_load,
                    "balance_offset": loads.right_balance_offset,
                },
            )
            if left_result.goal_position_rad is not None:
                left_plant.follow_goal(
                    left_result.goal_position_rad + loads.left_balance_offset, dt
                )
            if right_result.goal_position_rad is not None:
                right_plant.follow_goal(
                    right_result.goal_position_rad + loads.right_balance_offset, dt
                )
    print(f"wrote bimanual synthetic log to {args.output}")
    return 0


def _raw_from_row(row: dict[str, str], cfg: ControllerConfig) -> RawMotorState:
    return RawMotorState(
        timestamp=_required_float(row, "timestamp"),
        motor_id=int(row["motor_id"]),
        present_position_raw=int(row["present_position_raw"]),
        present_velocity_raw=int(row["present_velocity_raw"]),
        present_current_raw=int(row["present_current_raw"]),
        present_pwm_raw=int(row["present_pwm_raw"]),
        input_voltage_raw=int(
            row.get("input_voltage_raw")
            or round(float(row["input_voltage_V"]) / cfg.units.voltage_V_per_count)
        ),
        temperature_raw=int(
            row.get("temperature_raw")
            or round(float(row["temperature_C"]) / cfg.units.temperature_C_per_count)
        ),
        communication_ok=row.get("communication_ok", "true").lower()
        not in ("0", "false", "no"),
    )


def _run_replay(args: argparse.Namespace, cfg: ControllerConfig) -> int:
    torque, baseline = _load_models(
        args.torque_calibration, args.baseline, args.synthetic_calibration
    )
    controller = ComplianceController(cfg, torque, baseline)
    rows = read_csv(args.input)
    max_reproduction_error = 0.0
    with CsvControlLogger(args.output) as logger:
        for row in rows:
            raw = _raw_from_row(row, cfg)
            desired = _required_float(row, "goal_position_original")
            result = controller.update(raw, desired, "close", now=raw.timestamp)
            logger.write(result.record)
            if row.get("goal_position_compliant", ""):
                max_reproduction_error = max(
                    max_reproduction_error,
                    abs(
                        result.record.goal_position_compliant
                        - float(row["goal_position_compliant"])
                    ),
                )
    print(
        f"replayed {len(rows)} records to {args.output}; "
        f"max compliant-goal difference={max_reproduction_error:.3e} rad"
    )
    return 0


def _open_adapter(
    cfg: ControllerConfig, motor_ids: list[int] | None = None
) -> DynamixelSDKAdapter:
    hardware = cfg.hardware
    if hardware.device == "TODO" or hardware.baud_rate is None:
        raise RuntimeError("hardware.device and baud_rate must be configured")
    ids = list(motor_ids) if motor_ids else []
    if not ids:
        if hardware.motor_id is None:
            raise RuntimeError("hardware.motor_id must be configured")
        ids = [int(hardware.motor_id)]
    return DynamixelSDKAdapter(
        hardware.device,
        hardware.baud_rate,
        motor_id=ids[0],
        motor_ids=ids,
    )


def _ensure_position_mode_ready(
    adapter: DynamixelSDKAdapter,
    status: dict[str, int],
    cfg: ControllerConfig,
    motor_id: int | None = None,
) -> tuple[dict[str, int], list[str]]:
    """Safely normalize recoverable hardware state before position operation."""

    mid = adapter.motor_id if motor_id is None else int(motor_id)
    expected_id = (
        mid
        if motor_id is not None
        else cfg.hardware.motor_id
    )
    if status["id"] != expected_id:
        raise RuntimeError(
            f"configured and observed motor IDs differ "
            f"(expected {expected_id}, got {status['id']})"
        )
    if status["torque_enable"] != 0:
        raise RuntimeError(
            "cannot prepare Position Mode while Torque Enable is on"
        )
    if status["hardware_error_status"] != 0:
        raise RuntimeError(
            "cannot prepare hardware while Hardware Error Status is nonzero"
        )

    actions: list[str] = []
    if status["operating_mode"] != 3:
        previous = status["operating_mode"]
        adapter.set_position_control_mode(mid)
        time.sleep(0.05)
        status = adapter.inspect(mid)
        if status["operating_mode"] != 3:
            raise RuntimeError("automatic Position Mode 3 read-back failed")
        actions.append(f"id={mid} operating_mode:{previous}->3")

    if status["bus_watchdog"] != 0:
        previous = status["bus_watchdog"]
        adapter.set_bus_watchdog_for_test(0, mid)
        status = adapter.inspect(mid)
        actions.append(f"id={mid} bus_watchdog:{previous}->0")

    if status["torque_enable"] != 0:
        raise RuntimeError("unexpected Torque Enable during hardware preparation")
    return status, actions


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        cfg = _config(args.config)
        handlers = {
            "inspect": _run_inspect,
            "run": _run_profile,
            "serve": _run_serve,
            "sample-state": _run_sample_state,
            "set-position-mode": _run_set_position_mode,
            "position-sign-test": _run_position_sign_test,
            "free-motion-acquire": _run_free_motion_acquire,
            "contact-test-acquire": _run_contact_test_acquire,
            "load-point-acquire": _run_load_point_acquire,
            "dry-run": _run_dry,
            "free-calibrate": lambda a, c: _run_free_calibration(a),
            "free-plan": _run_free_plan,
            "load-calibrate": lambda a, c: _run_load_calibration(a),
            "single": _run_single,
            "bimanual": _run_bimanual,
            "replay": _run_replay,
            "plot": lambda a, c: (plot_log(a.input, a.output) or 0),
        }
        return handlers[args.command](args, cfg)
    except (RuntimeError, ValueError, OSError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
