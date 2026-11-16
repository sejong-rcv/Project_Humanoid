"""Observe arm LowCmd tracking without creating a publisher or moving the robot."""

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import time

from igris_core import Robot
from igris_core.core.joints import URDF_JOINT_NAMES


ARM_AXES = tuple(range(15, 29))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="profiles/ig17.shoulder_roll.toml")
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--settle-window", type=float, default=2.0)
    parser.add_argument("--output-dir", default="runs")
    args = parser.parse_args()
    if not math.isfinite(args.duration) or not 3.0 <= args.duration <= 60.0:
        parser.error("--duration must be within [3, 60] seconds")
    if not math.isfinite(args.settle_window) or not 1.0 <= args.settle_window <= args.duration:
        parser.error("--settle-window must be within [1, duration] seconds")

    samples = []
    with Robot(config=args.config) as robot:
        start = time.monotonic()
        while time.monotonic() - start < args.duration:
            status = robot.status()
            if not status["fresh"] or not status["real"]:
                raise RuntimeError("fresh real-robot telemetry required")
            samples.append({
                "t": time.monotonic() - start,
                "mode": status["mode"],
                "input_lowcmd_hz": status["input_lowcmd_hz"],
                "other_writer": status["other_writer"],
                "command_q": status["command_q"],
                "motor_q": status["motor_q"],
                "motor_dq": status["motor_dq"],
                "kp": status["kp"],
                "kd": status["kd"],
            })
            time.sleep(0.01)

    cutoff = args.duration - args.settle_window
    settled = [x for x in samples if x["t"] >= cutoff]
    rows = []
    for axis in ARM_AXES:
        errors = [x["command_q"][axis] - x["motor_q"][axis] for x in settled]
        speeds = [abs(x["motor_dq"][axis]) for x in settled]
        kp = settled[-1]["kp"][axis]
        rows.append({
            "axis": axis,
            "joint": URDF_JOINT_NAMES[axis],
            "kp": kp,
            "kd": settled[-1]["kd"][axis],
            "mean_error_rad": sum(errors) / len(errors),
            "max_abs_error_rad": max(map(abs, errors)),
            "max_abs_speed_rad_s": max(speeds),
            "pd_equilibrium_effort_nm": kp * sum(errors) / len(errors),
        })

    result = {
        "kind": "read_only_arm_tracking_observation",
        "duration_s": args.duration,
        "settle_window_s": args.settle_window,
        "modes_seen": sorted({x["mode"] for x in samples}),
        "max_input_lowcmd_hz": max(x["input_lowcmd_hz"] for x in samples),
        "writer_seen": any(x["other_writer"] for x in samples),
        "joints": rows,
        "samples": samples,
    }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / (
        "arm_tracking_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".json"
    )
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps({"output": str(output), **{k: result[k] for k in (
        "modes_seen", "max_input_lowcmd_hz", "writer_seen", "joints"
    )}}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
