"""One finite approach to saved PJS or the first replay action, with measured arrival.

Forward sender options such as --config_path, --output-mode and --output-dir.
--initial-state is offline-only; otherwise read the current robot without a writer.
"""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import run_act_direct as sender

from lerobot.robots.igris_c.act_direct import InterpolatedTarget
from lerobot.robots.igris_c.core_trajectory import OnlineJointTrajectory
from lerobot.robots.igris_c.direct_dds import DirectDDS, vector
from lerobot.robots.igris_c.episode_replay import EpisodeReplay
from lerobot.robots.igris_c.igris_c import joint_names


def load_pose(path):
    data = json.loads(Path(path).read_text())
    if data.get("unit", "rad") != "rad" or data.get("joint_names") != joint_names():
        raise ValueError("pose must use SDK 31 joint_names and radians")
    return vector(data["joint_q"], "saved joint_q")


def load_episode_pose(path, contract):
    replay = EpisodeReplay(path, contract)
    goal = replay.initial.copy()
    goal[list(contract.owned)] = replay.actions[0]
    return goal


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--pose-file", type=Path)
    source.add_argument(
        "--episode-start", action="store_true", help="target the configured episode's first action"
    )
    parser.add_argument("--initial-state", type=Path, help="saved start snapshot, shadow only")
    parser.add_argument("--move-seconds", type=float, default=8.0)
    parser.add_argument("--hold-seconds", type=float, default=3.0)
    args, forwarded = parser.parse_known_args(argv)
    for name in ("move_seconds", "hold_seconds"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error(f"{name} must be positive and finite")
    forwarded = [
        "--config_path",
        str(Path(__file__).with_name("episode5_object_qp.yaml")),
        *forwarded,
        "--input-mode",
        "episode",
    ]
    cfg = sender.arguments(forwarded)
    if args.initial_state and cfg["output_mode"] != "shadow":
        parser.error("--initial-state is offline-only; DDS requires a fresh robot start")
    return args, cfg, forwarded


def read_start(cfg):
    dds = DirectDDS(cfg)
    try:
        dds.connect()  # Subscribers only; never arm this preparatory connection.
        until = time.monotonic() + 10
        while True:
            if Path(cfg["stop_file"]).exists():
                raise RuntimeError(f"operator stop file: {cfg['stop_file']}")
            try:
                return dds.snapshot()
            except TimeoutError:
                if time.monotonic() >= until:
                    raise
                time.sleep(0.02)
    finally:
        dds.close()


def approach(start, saved, contract, axes, move_seconds, hold_seconds):
    start, saved = vector(start, "start"), vector(saved, "saved")
    goal = start.copy()
    goal[list(axes)] = saved[list(axes)]
    curve = OnlineJointTrajectory(start)
    curve.retarget(0.0, goal, move_seconds)
    times = np.arange(math.ceil((move_seconds + hold_seconds) * contract.fps) + 1) / contract.fps
    positions = curve.sample(times)
    positions[0] = start
    positions[times >= move_seconds] = goal
    unowned = [i for i in range(31) if i not in axes]
    positions[:, unowned] = start[unowned]
    return {
        "episode": 0,  # Synthetic approach, not recorded episode zero.
        "source": "generated_saved_pose_approach",
        "rows": {
            "episode_index": [0] * len(times),
            "timestamp": times.tolist(),
            "action": positions[:, list(contract.action_indices)].tolist(),
            "observation.state": positions[:, list(contract.state_indices)].tolist(),
        },
    }, goal


def preflight(path, start, goal, contract, axes, limits, cfg):
    target = InterpolatedTarget(start, contract, axes, limits, cfg)
    target._positions(start)
    target._positions(goal)  # An exact pose comparison must not silently project the saved pose.
    replay = EpisodeReplay(path, contract)
    duration = float(replay.timestamps[-1]) + 2 * cfg["interpolation_delay"]
    measured = start.copy()
    for tick in range(math.ceil(duration * 100) + 1):
        now = 1 + tick / 100
        replay.update(target, now, measured)
        measured = target.sample(now, measured)
        if target.projection_fraction != 1.0:
            raise ValueError("approach needs target projection; saved pose comparison rejected")
    error = float(np.max(abs(target.q[list(axes)] - goal[list(axes)])))
    if error > 1e-6:
        raise ValueError(f"approach failed to reach the requested pose: {error} rad")
    return {"samples": tick + 1, "duration_s": duration, "final_command_error_rad": error}


def arrival_report(last, goal, axes, tolerance):
    goal = vector(goal, "goal")
    measured = vector(last["measured_q"], "final measured_q")
    command = vector(last["q"], "final command")
    differences = abs(measured[list(axes)] - goal[list(axes)])
    worst = int(np.argmax(differences))
    axis = axes[worst]
    error = float(differences[worst])
    command_error = float(np.max(abs(command[list(axes)] - goal[list(axes)])))
    return {
        "command_reached_goal": command_error <= 1e-6,
        "command_error_rad": command_error,
        "measured_within_start_tolerance": error <= tolerance,
        "measured_error_rad": error,
        "measured_error_deg": float(np.degrees(error)),
        "worst_joint": joint_names()[axis],
        "worst_axis": int(axis),
        "measured_rad": float(measured[axis]),
        "target_rad": float(goal[axis]),
        "start_tolerance_rad": tolerance,
        "sample_at": last["at"],
        "lowstate_age_s": last["lowstate_age"],
        "scope": "Final logged feedback while sending; replay rechecks fresh state at startup.",
    }


def main(argv=None):
    args, cfg, forwarded = arguments(argv)
    contract, axes, _, limits = sender.load_contract(cfg)
    source = args.pose_file if args.pose_file else Path(cfg["episode_file"])
    saved = load_pose(source) if args.pose_file else load_episode_pose(source, contract)
    output = Path(cfg["output_dir"]).resolve()
    output.mkdir(parents=True, exist_ok=False)
    if args.initial_state:
        start = load_pose(args.initial_state)
    else:
        start = vector(read_start(cfg)["joint_q"], "live joint_q")
    (output / "start_state.json").write_text(
        json.dumps({"unit": "rad", "joint_names": joint_names(), "joint_q": start.tolist()}, indent=2) + "\n"
    )
    payload, goal = approach(start, saved, contract, axes, args.move_seconds, args.hold_seconds)
    episode = output / "approach.json"
    episode.write_text(json.dumps(payload) + "\n")
    # Position/derivative preflight uses ideal feedback; physical tracking stays a runtime measurement.
    checked = preflight(episode, start, goal, contract, axes, limits, cfg)
    plan = {
        "pose_file": str(args.pose_file.resolve()) if args.pose_file else None,
        "pose_sha256": hashlib.sha256(args.pose_file.read_bytes()).hexdigest() if args.pose_file else None,
        "target_source": {
            "kind": "saved_pose" if args.pose_file else "episode_first_action",
            "path": str(source.resolve()),
            "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        },
        "start_source": str(args.initial_state) if args.initial_state else "live_robot",
        "owned_axes": list(axes),
        "goal_q": goal.tolist(),
        "move_seconds": args.move_seconds,
        "hold_seconds": args.hold_seconds,
        "interpolation_delay": cfg["interpolation_delay"],
        "preflight": checked,
        "collision_checked": False,
    }
    (output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    print(json.dumps(plan, indent=2), flush=True)
    # The sender re-reads live state and rejects start drift before creating its writer.
    replay_result = sender.main(
        [
            *forwarded,
            "--episode-file",
            str(episode),
            "--seconds",
            str(checked["duration_s"] + 1),
            "--output-dir",
            str(output / "replay"),
        ]
    )
    if replay_result.get("termination_reason") == "operator_interrupt":
        raise KeyboardInterrupt("pose approach interrupted; subsequent rollout cancelled")
    last = None
    with (output / "replay" / "commands.jsonl").open() as log:
        for line in log:
            if line.strip():
                last = json.loads(line)
    if last is None:
        raise RuntimeError("no command feedback logged; arrival cannot be checked")
    arrived = arrival_report(last, goal, axes, cfg["start_tolerance"])
    arrived["feedback_source"] = "robot_lowstate" if cfg["output_mode"] == "dds" else "ideal_offline"
    (output / "arrival.json").write_text(json.dumps(arrived, indent=2) + "\n")
    print(json.dumps({"arrival": arrived}, indent=2), flush=True)
    if not arrived["command_reached_goal"]:
        raise RuntimeError(f"approach command did not reach goal: {arrived['command_error_rad']:.5f} rad")
    if not arrived["measured_within_start_tolerance"]:
        raise RuntimeError(
            f"approach sent, but measured arrival failed: {arrived['measured_error_rad']:.5f} rad "
            f"at {arrived['worst_joint']}; measured={arrived['measured_rad']:.6f}, "
            f"target={arrived['target_rad']:.6f}, tolerance={cfg['start_tolerance']:.5f}; "
            "review tracking before replay"
        )


if __name__ == "__main__":
    main()
