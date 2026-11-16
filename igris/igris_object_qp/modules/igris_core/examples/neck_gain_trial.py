"""Measure isolated neck yaw/pitch tracking while every arm axis stays fixed."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import statistics

from igris_core import Robot
from igris_core.core.joints import URDF_JOINT_NAMES


NECK = {"neck_yaw": 29, "neck_pitch": 30}
OFFSETS = (
    ("yaw_positive", {"neck_yaw": 0.25, "neck_pitch": 0.0}),
    ("yaw_negative", {"neck_yaw": -0.25, "neck_pitch": 0.0}),
    ("pitch_positive", {"neck_yaw": 0.0, "neck_pitch": 0.20}),
    ("pitch_negative", {"neck_yaw": 0.0, "neck_pitch": -0.12}),
)


def _measure(samples, start, target):
    cutoff = samples[-1]["t"] - 1.0
    settled = [sample for sample in samples if sample["t"] >= cutoff]
    actual = {
        name: statistics.median(sample["joint_q"][axis] for sample in settled)
        for name, axis in NECK.items()
    }
    errors = {name: actual[name] - target[name] for name in NECK}
    denominator = math.sqrt(sum((target[name] - start[name]) ** 2 for name in NECK))
    error_l2 = math.sqrt(sum(value**2 for value in errors.values()))
    joints = {}
    for name, axis in NECK.items():
        q = [sample["joint_q"][axis] for sample in settled]
        dq = [abs(sample["motor_dq"][axis]) for sample in settled]
        joints[name] = {
            "target_q_rad": target[name],
            "actual_state_q_rad": actual[name],
            "actual_minus_target_rad": errors[name],
            "abs_error_rad": abs(errors[name]),
            "abs_error_deg": math.degrees(abs(errors[name])),
            "state_peak_to_peak_rad": max(q) - min(q),
            "max_abs_motor_speed_rad_s": max(dq),
        }
    return {
        "formula": "||measured state q - target q||_2 / ||target q - start q||_2 * 100",
        "joint_l2_error_rad": error_l2,
        "commanded_l2_displacement_rad": denominator,
        "endpoint_error_rate_pct": 100.0 * error_l2 / denominator,
        "settled_samples": len(settled),
        "joints": joints,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--config", default="profiles/ig17.calibration.toml")
    parser.add_argument("--kp", type=float, default=100.0)
    parser.add_argument("--kd", type=float, default=3.0)
    parser.add_argument("--move-duration", type=float, default=4.0)
    parser.add_argument("--hold", type=float, default=2.5)
    parser.add_argument("--output-dir", default="runs")
    args = parser.parse_args()
    if not math.isfinite(args.kp) or not 0 < args.kp <= 500:
        parser.error("--kp must be within (0, 500]")
    if not math.isfinite(args.kd) or not 0 < args.kd <= 5:
        parser.error("--kd must be within (0, 5]")
    if args.move_duration < 4.0 or not 2.0 <= args.hold <= 5.0:
        parser.error("move duration must be >=4 s and hold within [2, 5] s")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / (
        "neck_gain_trial_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".json"
    )
    gains = {
        "neck_yaw": {"kp": args.kp, "kd": args.kd},
        "neck_pitch": {"kp": args.kp, "kd": args.kd},
    }
    result = {
        "kind": "isolated_neck_gain_trial",
        "executed": False,
        "arm_commands": "fixed at acquired HOME command",
        "hand_control": "excluded",
        "gains": gains,
        "offsets_from_start_command_rad": dict(OFFSETS),
        "output": str(output.resolve()),
    }
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")

    try:
        with Robot(
            config=args.config,
            gains=gains,
            kinematic_modes=(0, 0, 0, 0, 0),
            max_velocity_rad_s=0.15,
            max_session_excursion_rad=0.35,
            minimum_motion_duration_s=3.0,
            tracking_error_limit_rad=0.15,
            fixed_axis_drift_limit_rad=0.06,
        ) as robot:
            result["observed_before"] = robot.status()
            if not args.execute:
                print(json.dumps(result, indent=2, ensure_ascii=False))
                return 0
            result["home"] = robot.initialize()
            result["low"] = robot.prepare(mode="low")
            ready = robot.status()
            start = {name: float(ready["joint_q"][axis]) for name, axis in NECK.items()}
            start_command = {
                name: float(ready["command_q"][axis]) for name, axis in NECK.items()
            }
            result.update(ready=ready, start_state_q_rad=start,
                          start_command_q_rad=start_command, measurements=[])
            output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")

            # The controller can report an acquired HOME motor target one
            # encoder tick outside the rounded YAML limit. Robot/Motion still
            # applies the mandatory deployed scalar and manufacturer safe-set
            # checks to every target; skip only the duplicate optional layer.
            with robot.motion(safety="none") as motion:
                targets = []
                for label, offset in OFFSETS:
                    target = {
                        name: start_command[name] + offset[name] for name in NECK
                    }
                    planned = list(motion._current_q)
                    for name, axis in NECK.items():
                        planned[axis] = target[name]
                    motion._validate_target(planned)
                    targets.append((label, target))

                for label, target in targets:
                    motion.servo(target, duration=args.move_duration)
                    motion.wait(args.hold)
                    hold_segment = motion._segment_index
                    held = [s for s in motion.trace if s["segment"] == hold_segment]
                    result["measurements"].append({
                        "label": label,
                        "target_q_rad": target,
                        **_measure(held, start, target),
                    })
                    output.write_text(
                        json.dumps(result, indent=2, ensure_ascii=False) + "\n"
                    )
                    motion.servo(start_command, duration=args.move_duration)
                    motion.wait(1.0)
            result["returned"] = robot.status()
            result["executed"] = True
    except BaseException as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
        raise

    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"output": str(output.resolve()), "measurements": result["measurements"]},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
