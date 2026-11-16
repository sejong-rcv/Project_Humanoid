"""Bare-hand extended Shoulder Roll hold; read-only unless --execute is set."""

import argparse
from datetime import datetime
import json
import math
from pathlib import Path

from igris_core import Robot


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="profiles/ig17.shoulder_roll.toml")
    parser.add_argument("--output-dir", default="runs")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--kp", type=float, default=400.0)
    parser.add_argument("--kd", type=float, default=5.0)
    parser.add_argument("--target-rad", type=float, default=1.526)
    parser.add_argument("--duration", type=float, default=20.0)
    parser.add_argument("--hold", type=float, default=5.0)
    parser.add_argument("--approach", choices=("below", "above"), default="below")
    args = parser.parse_args()
    # Protocol V4 encodes Kp and Kd as 12-bit unsigned values with effective
    # ranges 0..500 and 0..5; larger values saturate before reaching the motor.
    if not 0 < args.kp <= 500 or not 0 < args.kd <= 5:
        parser.error("V4 encoded gains require 0 < kp <= 500 and 0 < kd <= 5")
    if not all(math.isfinite(x) for x in (args.target_rad, args.duration, args.hold)):
        parser.error("target, duration and hold must be finite")
    if not -0.17 <= args.target_rad <= 3.14:
        parser.error("target is outside the deployed Shoulder Roll limit")
    if not 17.1 <= args.duration <= 30 or not 3 <= args.hold <= 10:
        parser.error("duration must be 17.1..30 s and hold must be 3..10 s")

    with Robot(
        config=args.config,
        gains={"l_shoulder_roll": {"kp": args.kp, "kd": args.kd}},
        kinematic_modes=[0, 0, 0, 0, 0],
        max_velocity_rad_s=0.15,
        max_session_excursion_rad=1.6,
        minimum_motion_duration_s=3.0,
        tracking_error_limit_rad=0.05,
        fixed_axis_drift_limit_rad=0.03,
    ) as robot:
        before = robot.status()
        print(json.dumps(before, indent=2, ensure_ascii=False))
        if not args.execute:
            print("READ ONLY. Extended Shoulder Roll hold is not executing.")
            return 0
        if not before["initialized"] or not before["torque_on"]:
            robot.initialize()
        robot.prepare(mode="low")
        ready = robot.status()
        with robot.motion(safety="none") as motion:
            if args.approach == "above":
                motion.servo(
                    {"l_shoulder_roll": args.target_rad + 0.1},
                    unit="rad", duration=args.duration,
                )
                motion.wait(1.0)
                motion.servo(
                    {"l_shoulder_roll": args.target_rad},
                    unit="rad", duration=3.0,
                )
                target_segment = 4
            else:
                target_segment = 2
                motion.servo(
                    {"l_shoulder_roll": args.target_rad},
                    unit="rad", duration=args.duration,
                )
            motion.wait(args.hold)
            target_hold = robot.status()
            motion.return_to_start(duration=args.duration)
            motion.wait(1.5)
            end_low = robot.status()
            trace = list(motion.trace)
        after_hold = robot.status()

    axis = 16
    target_samples = [x for x in trace if x["segment"] == target_segment]
    errors = [x["q_cmd"][axis] - x["motor_q"][axis] for x in trace]
    target_errors = [
        x["q_cmd"][axis] - x["motor_q"][axis] for x in target_samples
    ]
    target_speeds = [abs(x["motor_dq"][axis]) for x in target_samples]
    metrics = {
        "samples": len(trace),
        "max_abs_tracking_error_rad": max(map(abs, errors)),
        "max_abs_motor_speed_rad_s": max(
            abs(x["motor_dq"][axis]) for x in trace
        ),
        "target_hold_mean_error_rad": sum(target_errors) / len(target_errors),
        "target_hold_error_min_rad": min(target_errors),
        "target_hold_error_max_rad": max(target_errors),
        "target_hold_max_speed_rad_s": max(target_speeds),
        "target_hold_pd_effort_mean_nm": args.kp * sum(target_errors) / len(target_errors),
        "return_error_rad": errors[-1],
    }
    result = {
        "joint": "l_shoulder_roll", "kp": args.kp, "kd": args.kd,
        "target_rad": args.target_rad, "duration_s": args.duration,
        "hold_s": args.hold, "approach": args.approach,
        "safety": "none", "ready": ready,
        "target_hold": target_hold, "end_low": end_low,
        "after_hold": after_hold, "metrics": metrics, "trace": trace,
    }
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / ("shoulder_roll_hold_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".json")
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps({"output": str(path), **metrics}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
