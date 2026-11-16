"""Re-run one reviewed left-arm/neck pose and measure tracking gains."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import statistics

from igris_core import Robot, STABLE_ARM_GAINS
from igris_core.core.joints import URDF_JOINT_NAMES


POSE_ID = "fit_primary_02"
# The operator observed physical contact while following this direct path on
# 2026-09-13.  Keep the target and analysis code for provenance, but quarantine
# live execution until a new collision-free waypoint route is reviewed.
DIRECT_ROUTE_COLLISION_OBSERVED = True
TARGETS = {
    "l_shoulder_pitch": 0.3077524297516326,
    "l_shoulder_roll": 0.08918920643902435,
    "l_shoulder_yaw": -0.6022835409205048,
    "l_elbow_pitch": -1.8848784944698036,
    "l_wrist_yaw": 0.15911436702410045,
    "l_wrist_roll": 0.4761516769819885,
    "l_wrist_pitch": -0.11580040360743689,
    "neck_yaw": -0.017887320756372543,
    "neck_pitch": 0.1523243734673654,
}
AXES = {name: URDF_JOINT_NAMES.index(name) for name in TARGETS}
KINEMATIC_MODES = (0, 0, 0, 1, 0)


def _median_named(samples: list[dict], key: str) -> dict[str, float]:
    return {
        name: statistics.median(sample[key][axis] for sample in samples)
        for name, axis in AXES.items()
    }


def _metrics(trace: list[dict], hold_segment: int, start: dict[str, float]) -> dict:
    held = [sample for sample in trace if sample["segment"] == hold_segment]
    if not held:
        raise RuntimeError("hold segment contains no samples")
    cutoff = held[-1]["t"] - 1.5
    settled = [sample for sample in held if sample["t"] >= cutoff]

    # Reproduce the calibration tool's exact endpoint metric: joint_q is the
    # measured state q for every one of the nine commanded axes.
    actual = _median_named(settled, "joint_q")
    errors = {name: actual[name] - TARGETS[name] for name in TARGETS}
    denominator = math.sqrt(
        sum((TARGETS[name] - start[name]) ** 2 for name in TARGETS)
    )
    error_l2 = math.sqrt(sum(value**2 for value in errors.values()))

    per_joint = {}
    for name, axis in AXES.items():
        state_values = [sample["joint_q"][axis] for sample in settled]
        speed_values = [abs(sample["motor_dq"][axis]) for sample in settled]
        feedback_key = "joint_q" if name.startswith("l_wrist_") else "motor_q"
        control_values = [sample[feedback_key][axis] for sample in settled]
        per_joint[name] = {
            "start_state_q_rad": start[name],
            "target_q_rad": TARGETS[name],
            "actual_state_q_rad": actual[name],
            "actual_minus_target_rad": errors[name],
            "abs_error_rad": abs(errors[name]),
            "abs_error_deg": math.degrees(abs(errors[name])),
            "settled_state_peak_to_peak_rad": max(state_values) - min(state_values),
            "settled_max_abs_motor_speed_rad_s": max(speed_values),
            "control_feedback_source": feedback_key,
            "control_feedback_median_rad": statistics.median(control_values),
            "control_feedback_abs_error_rad": abs(
                statistics.median(control_values) - TARGETS[name]
            ),
        }

    return {
        "formula": "||measured state q - target q||_2 / ||target q - start q||_2 * 100",
        "axes": list(TARGETS),
        "settled_window_s": 1.5,
        "settled_samples": len(settled),
        "actual_state_q_rad": actual,
        "actual_minus_target_rad": errors,
        "joint_l2_error_rad": error_l2,
        "commanded_l2_displacement_rad": denominator,
        "endpoint_error_rate_pct": 100.0 * error_l2 / denominator,
        "per_joint": per_joint,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--config", default="profiles/ig17.calibration.toml")
    parser.add_argument("--shoulder-yaw-kp", type=float, default=250.0)
    parser.add_argument("--shoulder-yaw-kd", type=float, default=5.0)
    parser.add_argument("--shoulder-pitch-kp", type=float, default=200.0)
    parser.add_argument("--shoulder-roll-kp", type=float, default=150.0)
    parser.add_argument("--elbow-kp", type=float, default=250.0)
    parser.add_argument("--neck-kp", type=float, default=100.0)
    parser.add_argument("--neck-kd", type=float, default=3.0)
    parser.add_argument("--move-duration", type=float, default=23.0)
    parser.add_argument("--hold", type=float, default=3.0)
    parser.add_argument("--output-dir", default="runs")
    args = parser.parse_args()
    if args.execute and DIRECT_ROUTE_COLLISION_OBSERVED:
        parser.error(
            "fit_primary_02 direct route is quarantined after observed physical "
            "contact; replace it with a reviewed collision-free waypoint route"
        )
    for name, value, upper in (
        ("shoulder yaw Kp", args.shoulder_yaw_kp, 500.0),
        ("shoulder yaw Kd", args.shoulder_yaw_kd, 5.0),
        ("shoulder pitch Kp", args.shoulder_pitch_kp, 500.0),
        ("shoulder roll Kp", args.shoulder_roll_kp, 500.0),
        ("elbow Kp", args.elbow_kp, 500.0),
        ("neck Kp", args.neck_kp, 500.0),
        ("neck Kd", args.neck_kd, 5.0),
    ):
        if not math.isfinite(value) or not 0.0 < value <= upper:
            parser.error(f"{name} must be within (0, {upper:g}]")
    if args.move_duration < 20.0:
        parser.error("--move-duration must be at least 20 seconds")
    if not 2.0 <= args.hold <= 6.0:
        parser.error("--hold must be within [2, 6] seconds")

    gains = {name: dict(pair) for name, pair in STABLE_ARM_GAINS.items()}
    gains.update({
        "l_shoulder_pitch": {"kp": args.shoulder_pitch_kp, "kd": 5.0},
        "l_shoulder_roll": {"kp": args.shoulder_roll_kp, "kd": 5.0},
        "l_shoulder_yaw": {
            "kp": args.shoulder_yaw_kp,
            "kd": args.shoulder_yaw_kd,
        },
        "l_elbow_pitch": {"kp": args.elbow_kp, "kd": 5.0},
        "neck_yaw": {"kp": args.neck_kp, "kd": args.neck_kd},
        "neck_pitch": {"kp": args.neck_kp, "kd": args.neck_kd},
    })
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / (
        "left_pose_gain_trial_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".json"
    )
    result = {
        "kind": "left_arm_neck_reproduced_pose_gain_trial",
        "pose_id": POSE_ID,
        "executed": False,
        "hand_control": "excluded",
        "commands_sent_to_hand": 0,
        "target_q_rad": TARGETS,
        "kinematic_modes": list(KINEMATIC_MODES),
        "gains": gains,
        "reviewed_route": {
            "source": "full_bank_tracking_off_20260913_002859/fit_primary_02",
            "minimum_gap_m": 0.02128369076831632,
            "samples": 61,
            "passes": True,
        },
        "historical_baseline": {
            "shoulder_yaw_kp": 150.0,
            "shoulder_yaw_kd": 5.0,
            "shoulder_yaw_abs_error_rad": 0.14737421627450875,
            "shoulder_yaw_abs_error_deg": 8.443920601577561,
            "endpoint_error_rate_pct": 10.924048395932171,
        },
        "output": str(output.resolve()),
    }
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")

    try:
        with Robot(
            config=args.config,
            gains=gains,
            kinematic_modes=KINEMATIC_MODES,
            max_velocity_rad_s=0.20,
            max_session_excursion_rad=2.1,
            minimum_motion_duration_s=3.0,
            tracking_error_limit_rad=0.25,
            fixed_axis_drift_limit_rad=0.05,
        ) as robot:
            result["observed_before"] = robot.status()
            if not args.execute:
                print(json.dumps(result, indent=2, ensure_ascii=False))
                return 0
            result["home"] = robot.initialize()
            result["low"] = robot.prepare(mode="low")
            ready = robot.status()
            result["ready"] = ready
            start = {
                name: float(ready["joint_q"][axis]) for name, axis in AXES.items()
            }
            result["start_state_q_rad"] = start
            output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")

            with robot.motion(safety="none", tracking_error_gate=False) as motion:
                planned = list(motion._current_q)
                for name, axis in AXES.items():
                    planned[axis] = TARGETS[name]
                motion._validate_target(planned)
                motion.servo(
                    TARGETS,
                    duration=args.move_duration,
                    rebase_from_state=True,
                )
                motion.wait(args.hold)
                hold_segment = motion._segment_index
                result["reached"] = robot.status()
                result["metrics"] = _metrics(
                    list(motion.trace), hold_segment, start
                )
                result["trace_samples"] = len(motion.trace)
                output.write_text(
                    json.dumps(result, indent=2, ensure_ascii=False) + "\n"
                )
                motion.return_to_start(duration=args.move_duration)
                motion.wait(1.5)
            result["returned"] = robot.status()
            result["executed"] = True
    except BaseException as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
        raise

    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({
        "output": str(output.resolve()),
        "executed": result["executed"],
        "metrics": result.get("metrics"),
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
