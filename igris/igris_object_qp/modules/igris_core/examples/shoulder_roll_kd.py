"""Guarded left Shoulder Roll Kd trial; status-only unless --execute is set."""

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
    parser.add_argument("--kp", type=float, default=75.0)
    parser.add_argument("--kd", type=float, default=5.0)
    parser.add_argument("--delta-deg", type=float, default=2.0)
    parser.add_argument("--duration", type=float, default=3.0)
    parser.add_argument("--safety", choices=("none", "limits"), default="none")
    args = parser.parse_args()

    # Protocol V4 encodes Kp and Kd as 12-bit unsigned values using scales
    # 4095/500 and 4095/5 respectively, so larger inputs saturate on CAN.
    if not math.isfinite(args.kp) or not 0.0 < args.kp <= 500.0:
        parser.error("--kp must be within the V4 encoded range (0, 500]")
    if not math.isfinite(args.kd) or not 0.0 < args.kd <= 5.0:
        parser.error("--kd must be within the V4 encoded range (0, 5]")
    if not math.isfinite(args.delta_deg) or not 0.0 < abs(args.delta_deg) <= 3.0:
        parser.error("--delta-deg must be nonzero and within +/-3 degrees")
    if not math.isfinite(args.duration) or not 0.8 <= args.duration <= 3.0:
        parser.error("--duration must be within [0.8, 3.0] seconds")

    gains = {"l_shoulder_roll": {"kp": args.kp, "kd": args.kd}}
    with Robot(
        config=args.config,
        gains=gains,
        safety="limits",
        kinematic_modes=[0, 0, 0, 0, 0],
        max_velocity_rad_s=0.15,
        max_session_excursion_rad=math.radians(3.0),
        minimum_motion_duration_s=0.8,
    ) as robot:
        before = robot.status()
        print(json.dumps(before, indent=2, ensure_ascii=False))
        if not args.execute:
            print(
                "READ ONLY. Planned left Shoulder Roll trial: "
                f"Kp={args.kp:g}, Kd={args.kd:g}, delta={args.delta_deg:g} deg, "
                f"duration={args.duration:g} s"
            )
            return 0

        if not before["initialized"] or not before["torque_on"]:
            robot.initialize()
        robot.prepare(mode="low")
        ready = robot.status()
        with robot.motion(safety=args.safety) as motion:
            motion.move_by(
                {"l_shoulder_roll": args.delta_deg}, unit="deg",
                duration=args.duration,
            )
            motion.wait(1.5)
            motion.return_to_start(duration=args.duration)
            motion.wait(1.5)
            end_low = robot.status()
            trace = list(motion.trace)
        after = robot.status()

    axis = 16
    errors = [sample["q_cmd"][axis] - sample["motor_q"][axis] for sample in trace]
    speeds = [abs(sample["motor_dq"][axis]) for sample in trace]
    hold_errors = [
        sample["q_cmd"][axis] - sample["motor_q"][axis]
        for sample in trace if sample["segment"] == 2
    ]
    result = {
        "joint": "l_shoulder_roll",
        "kp": args.kp,
        "kd": args.kd,
        "delta_deg": args.delta_deg,
        "duration_s": args.duration,
        "safety": args.safety,
        "ready": ready,
        "end_low": end_low,
        "after_hold": after,
        "metrics": {
            "samples": len(trace),
            "max_abs_tracking_error_rad": max(map(abs, errors)),
            "max_abs_motor_speed_rad_s": max(speeds),
            "outbound_hold_mean_error_rad": sum(hold_errors) / len(hold_errors),
            "return_error_rad": errors[-1],
        },
        "trace": trace,
    }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / (
        "shoulder_roll_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".json"
    )
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps({"output": str(output), **result["metrics"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
