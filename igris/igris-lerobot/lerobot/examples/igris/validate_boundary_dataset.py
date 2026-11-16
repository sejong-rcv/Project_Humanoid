"""Replay recorded position targets through two senders without inference or robot IO.

Recorded-feedback replay retains the measured demonstration and every configured
guard. Reference replay assumes perfect command tracking after the first frame;
it validates generated commands, not robot dynamics or closed-loop task success.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib
import json
from pathlib import Path
import sys
import time
from types import ModuleType, SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
import yaml


AXES = (0, 1, 2, *range(15, 29))
START = 1000.0
STEP = 0.01
YAW_DEMAND = 0.05
YAW_STEP = 1e-5


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_runtime(root):
    """Load actual sender/trajectory/validation code in a private module namespace.

    Only the SDK name-label function is extracted from the robot wrapper, whose
    unrelated camera dependencies need not be imported. DirectDDS is never
    instantiated, and its lazy transport imports are never executed.
    """
    directory = Path(root).resolve() / "src/lerobot/robots/igris_c"
    name = "boundary_replay_" + hashlib.sha256(str(directory).encode()).hexdigest()[:16]
    if name + ".act_direct" in sys.modules:
        return sys.modules[name + ".act_direct"]
    package = ModuleType(name)
    package.__path__ = [str(directory)]
    sys.modules[name] = package
    labels = ModuleType(name + ".igris_c")
    tree = ast.parse((directory / "igris_c.py").read_text())
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "joint_names")
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(directory / "igris_c.py"), "exec"), labels.__dict__)
    sys.modules[labels.__name__] = labels
    return importlib.import_module(name + ".act_direct")


def sender_schedule(timestamps, tail_seconds):
    """Deliver all arrived policy results before each independent 100 Hz tick."""
    stamps = np.asarray(timestamps, dtype=float)
    if len(stamps) == 0 or stamps[0] != 0 or np.any(np.diff(stamps) <= 0):
        raise ValueError("episode timestamps must start at zero and increase strictly")
    cursor = 0
    ticks = int(np.floor((stamps[-1] + tail_seconds) / STEP + 1e-8)) + 1
    for tick in range(ticks):
        now = tick * STEP
        arrived = []
        while cursor < len(stamps) and stamps[cursor] <= now + 1e-9:
            arrived.append(cursor)
            cursor += 1
        yield tick, now, arrived


def positions_valid(positions, limits, polygons, *, margin=0.0):
    values = np.asarray(positions, dtype=float).reshape(-1, 31)
    low, high = limits
    valid = np.isfinite(values).all(axis=1)
    valid &= (values[:, AXES] >= low[list(AXES)] + margin - 1e-9).all(axis=1)
    valid &= (values[:, AXES] <= high[list(AXES)] - margin + 1e-9).all(axis=1)
    for polygon in polygons:
        vertices = np.asarray(polygon.vertices)
        following = np.roll(vertices, -1, axis=0)
        edge = following - vertices
        orientation = 1 if np.sum(vertices[:, 0] * following[:, 1] - vertices[:, 1] * following[:, 0]) > 0 else -1
        point = values[:, [polygon.x_axis, polygon.y_axis]]
        cross = edge[None, :, 0] * (point[:, None, 1] - vertices[None, :, 1])
        cross -= edge[None, :, 1] * (point[:, None, 0] - vertices[None, :, 0])
        valid &= (orientation * cross > 1e-9).all(axis=1)
    return valid


def healthy_axes(requested, limits, polygons):
    """Mark feasible scalar axes, retaining coupled pairs as indivisible groups."""
    low, high = limits
    healthy = (requested >= low + 1e-6 - 1e-9) & (requested <= high - 1e-6 + 1e-9)
    for polygon in polygons:
        pair = [polygon.x_axis, polygon.y_axis]
        healthy[pair] = bool(healthy[pair].all() and polygon.contains(requested[pair]))
    return healthy[list(AXES)]


def expand(values):
    result = np.zeros((len(values), 31), dtype=float)
    result[:, AXES] = values
    return result


def read_episodes(dataset, selected=None):
    root = Path(dataset)
    info = json.loads((root / "meta/info.json").read_text())
    names = info["features"]["action"]["names"]
    if names != info["features"]["observation.state"]["names"] or len(names) != len(AXES):
        raise ValueError("matching named 17D action/state required")
    columns = ["episode_index", "frame_index", "timestamp", "action", "observation.state"]
    chunks = [pq.read_table(path, columns=columns).to_pydict() for path in sorted((root / "data").rglob("*.parquet"))]
    arrays = {key: np.concatenate([np.asarray(chunk[key]) for chunk in chunks]) for key in columns}
    episodes = []
    for index in np.unique(arrays["episode_index"]):
        if selected is not None and int(index) not in selected:
            continue
        mask = arrays["episode_index"] == index
        order = np.argsort(arrays["frame_index"][mask])
        stamps = arrays["timestamp"][mask][order].astype(float)
        episodes.append({"episode": int(index), "timestamps": stamps - stamps[0],
                         "action": arrays["action"][mask][order].astype(float),
                         "state": arrays["observation.state"][mask][order].astype(float)})
    return info, episodes


def projection_survey(old, new, episodes, limits, cfg):
    """Compare both goal operations from exactly the same recorded-state origin."""
    contract = SimpleNamespace(owned=AXES, fps=15)
    samples = {}
    goals = {}
    for label, module in [("baseline", old), ("candidate", new)]:
        stats = Counter()
        max_yaw = max_change = 0.0
        output = []
        examples = []
        for episode in episodes:
            states, actions = expand(episode["state"]), expand(episode["action"])
            target = module.InterpolatedTarget(states[0], contract, AXES, limits, dict(cfg))
            for frame, (state, requested) in enumerate(zip(states, actions, strict=True)):
                target.q = state.copy()
                goal, _ = target._prepare_goal(requested)
                difference = np.abs(goal[list(AXES)] - requested[list(AXES)])
                changed = difference > 1e-9
                healthy = healthy_axes(requested, limits, target.projection_polygons)
                stats["frames"] += 1
                stats["corrected_rows"] += int(changed.any())
                stats["healthy_axes_changed_rows"] += int((healthy & changed).any())
                stats["healthy_coordinates_changed"] += int((healthy & changed).sum())
                stats["exact_elbow_lower_rows"] += int(requested[25] == limits[0][25])
                max_yaw = max(max_yaw, float(difference[0]))
                max_change = max(max_change, float(difference.max()))
                if (healthy & changed).any() and len(examples) < 5:
                    examples.append({"episode":episode["episode"], "frame":frame,
                                     "changed_sdk_axes": np.asarray(AXES)[changed].tolist(),
                                     "yaw_requested":float(requested[0]), "yaw_goal":float(goal[0])})
                output.append(goal)
        values = np.asarray(output)
        stats["native_invalid_goals"] = int((~positions_valid(values, limits, target.polygons)).sum())
        samples[label] = dict(stats) | {"max_yaw_correction_rad":max_yaw, "max_correction_rad":max_change,
                                      "healthy_change_examples":examples}
        goals[label] = values[:, AXES]
    request = np.concatenate([episode["action"] for episode in episodes])
    old_error = abs(goals["baseline"][:, 0] - request[:, 0])
    new_error = abs(goals["candidate"][:, 0] - request[:, 0])
    samples["yaw_goal_error_reduced_rows"] = int((new_error + 1e-9 < old_error).sum())
    samples["yaw_goal_error_increased_rows"] = int((new_error > old_error + 1e-9).sum())
    return samples, goals


def replay_episode(module, episode, limits, cfg, profile, tail_seconds=0.25):
    """Run the real submit/sample methods; a fatal guard terminates this replay."""
    timestamps = episode["timestamps"]
    states = expand(episode["state"])
    contract = SimpleNamespace(owned=AXES, fps=15)
    target = module.InterpolatedTarget(states[0], contract, AXES, limits, dict(cfg))
    counts = Counter()
    statuses = Counter()
    trace = {key: [] for key in ["time_s", "policy_seq", "command", "goal", "holding"]}
    previous_q = states[0].copy()
    fatal = None
    max_goal_correction = max_yaw_goal_correction = max_yaw_demand = 0.0
    stall_run = max_stall_run = 0
    accepted_goals = []
    rejection_events = []
    for tick, relative, arrived in sender_schedule(timestamps, tail_seconds):
        now = START + relative
        if profile == "recorded":
            measured = np.asarray([np.interp(relative, timestamps, states[:, axis]) for axis in range(31)])
        elif profile == "reference":
            measured = previous_q.copy()
        else:
            raise ValueError("profile must be recorded or reference")
        try:
            for index in arrived:
                stamp = START + timestamps[index]
                target.submit(index, stamp, stamp, episode["action"][index], measured, now)
                counts["accepted_policy_frames"] += 1
                correction = abs(target.goal[list(AXES)] - target.requested_goal[list(AXES)])
                changed = correction > 1e-9
                healthy = healthy_axes(target.requested_goal, limits, target.projection_polygons)
                counts["corrected_goal_rows"] += int(changed.any())
                counts["healthy_axes_changed_rows"] += int((healthy & changed).any())
                counts["exact_elbow_lower_accepted_frames"] += int(episode["action"][index, 13] == limits[0][25])
                max_goal_correction = max(max_goal_correction, float(correction.max()))
                max_yaw_goal_correction = max(max_yaw_goal_correction, float(correction[0]))
                accepted_goals.append(target.goal.copy())
            prior_rejections = target.replan_rejections
            q = target.sample(now, measured)
            if target.replan_rejections != prior_rejections:
                rejection_events.append({"tick":tick, "time_s":relative, "source_frame":target.seq,
                                         "reason":target.last_replan_error})
        except (ValueError, TimeoutError) as exc:
            fatal = {"tick":tick, "time_s":relative, "source_frame":arrived[-1] if arrived else None,
                     "exception":type(exc).__name__, "message":str(exc)}
            break
        tail = relative > timestamps[-1] + 1e-9
        stale = now - target.observed > module.MAX_AGE
        delta = abs(q - previous_q)
        demand = abs(float(target.requested_goal[0] - q[0]))
        stalled = not tail and demand > YAW_DEMAND and delta[0] <= YAW_STEP
        stall_run = stall_run + 1 if stalled else 0
        max_stall_run = max(max_stall_run, stall_run)
        max_yaw_demand = max(max_yaw_demand, demand)
        counts["sender_ticks"] += 1
        counts["dataset_ticks"] += int(not tail)
        counts["tail_ticks"] += int(tail)
        counts["yaw_stationary_with_demand_ticks"] += int(stalled)
        counts["stale_ticks"] += int(stale)
        counts["stale_holding_ticks"] += int(stale and target.holding)
        counts["stale_moving_ticks"] += int(stale and delta[list(AXES)].max() > 1e-9)
        statuses[target.replan_status] += 1
        trace["time_s"].append(relative)
        trace["policy_seq"].append(target.seq)
        trace["command"].append(q[list(AXES)].copy())
        trace["goal"].append(target.goal[list(AXES)].copy())
        trace["holding"].append(target.holding)
        previous_q = q.copy()
    arrays = {key:np.asarray(value) for key,value in trace.items()}
    commands = expand(arrays["command"].reshape(-1, len(AXES)))
    counts["native_invalid_commands"] = int((~positions_valid(commands, limits, target.polygons)).sum())
    counts["native_invalid_goals"] = int((~positions_valid(accepted_goals, limits, target.polygons)).sum())
    counts["trajectory_rejections"] = target.replan_rejections
    counts["hold_events"] = target.hold_events
    counts["stale_results_dropped"] = target.stale_results_dropped
    counts["completed_episodes"] = int(fatal is None)
    counts["fatal_episodes"] = int(fatal is not None)
    return {"episode":episode["episode"], "profile":profile, "source_frames":len(timestamps),
            "counts":dict(counts), "fatal":fatal, "replan_status_ticks":dict(statuses),
            "max_goal_correction_rad":max_goal_correction, "max_yaw_goal_correction_rad":max_yaw_goal_correction,
            "max_yaw_demand_rad":max_yaw_demand, "max_yaw_stationary_demand_span_s":max_stall_run * STEP,
            "last_replan_error":target.last_replan_error, "replan_rejection_events":rejection_events}, arrays


def replay_job(job):
    label, root, episode, limits, cfg, profile, tail, output = job
    result, trace = replay_episode(load_runtime(root), episode, limits, cfg, profile, tail)
    path = Path(output) / f"episode_{episode['episode']:03d}_{label}_{profile}.npz"
    np.savez_compressed(path, **trace)
    return result | {"variant":label, "trace":str(path), "trace_sha256":sha256(path)}


def input_receipt(paths):
    return {str(path.resolve()): {"sha256":sha256(path), "bytes":path.stat().st_size} for path in sorted(set(paths))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["dataset", "baseline", "candidate", "config", "limits", "output"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--episodes", help="comma-separated prepared episode indices; default all")
    parser.add_argument("--profiles", default="reference,recorded")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--tail-seconds", type=float, default=0.25)
    args = parser.parse_args()
    selected = None if not args.episodes else {int(value) for value in args.episodes.split(",")}
    profiles = args.profiles.split(",")
    if not set(profiles) <= {"reference", "recorded"} or args.workers < 1 or args.tail_seconds < 0:
        parser.error("invalid profiles, workers, or tail-seconds")
    args.output.mkdir(parents=True, exist_ok=True)
    traces = args.output / "traces"
    traces.mkdir(exist_ok=True)
    inputs = [Path(__file__), args.config, args.limits, args.dataset / "meta/info.json"]
    inputs.extend((args.dataset / "data").rglob("*.parquet"))
    for root in [args.baseline, args.candidate]:
        source = root / "src/lerobot/robots/igris_c"
        inputs.extend(source.glob("*.py"))
        inputs.extend((source / "safe_set_polygons").glob("*.json"))
    before = input_receipt(inputs)
    (args.output / "inputs_before.json").write_text(json.dumps(before, indent=2) + "\n")
    config = json.loads(args.config.read_text())
    info, episodes = read_episodes(args.dataset, selected)
    if info["fps"] != 15 or not episodes:
        raise ValueError("nonempty 15 Hz dataset required")
    old, new = load_runtime(args.baseline), load_runtime(args.candidate)
    names = [old.joint_names()[axis] + ".pos" for axis in AXES]
    if names != info["features"]["action"]["names"] or old.joint_names() != new.joint_names():
        raise ValueError("source/state/action axis naming differs")
    params = yaml.safe_load(args.limits.read_text())["igris_c_param_server"]["ros__parameters"]
    limits = tuple(np.asarray(params[key], dtype=float) for key in ["position_min", "position_max"])
    source_polygons = old.upper_body_polygons(AXES)
    if [p.vertices for p in source_polygons] != [p.vertices for p in new.upper_body_polygons(AXES)]:
        raise ValueError("baseline and candidate native polygons differ")
    source_validation = {key:int((~positions_valid(expand(np.concatenate([ep[key] for ep in episodes])),
                                                  limits, source_polygons)).sum()) for key in ["action", "state"]}
    started = time.monotonic()
    survey, survey_goals = projection_survey(old, new, episodes, limits, config)
    survey_path = args.output / "common_origin_projection_goals.npz"
    np.savez_compressed(survey_path, **survey_goals)
    print(json.dumps({"stage":"common_origin_projection", "summary":survey}), flush=True)
    jobs = [(label, root, episode, limits, config, profile, args.tail_seconds, traces)
            for episode in episodes for label,root in [("baseline",args.baseline),("candidate",args.candidate)]
            for profile in profiles]
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(replay_job, jobs):
            results.append(result)
            print(json.dumps({"stage":"replay", "completed":len(results), "total":len(jobs),
                              "episode":result["episode"], "variant":result["variant"],
                              "profile":result["profile"], "fatal":result["fatal"]}), flush=True)
    aggregate = {}
    for label in ["baseline", "candidate"]:
        for profile in profiles:
            subset = [row for row in results if row["variant"] == label and row["profile"] == profile]
            counts = Counter()
            for row in subset:
                counts.update(row["counts"])
            aggregate[label + "_" + profile] = {"counts":dict(counts),
                "max_yaw_stationary_demand_span_s":max(row["max_yaw_stationary_demand_span_s"] for row in subset),
                "max_yaw_goal_correction_rad":max(row["max_yaw_goal_correction_rad"] for row in subset)}
    after = input_receipt(inputs)
    matched = {}
    for profile in profiles:
        old_rows = {row["episode"]:row for row in results if row["variant"] == "baseline" and row["profile"] == profile}
        new_rows = {row["episode"]:row for row in results if row["variant"] == "candidate" and row["profile"] == profile}
        old_rejections = new_rejections = later_rejections = 0
        for episode, before_row in old_rows.items():
            end = float("inf") if before_row["fatal"] is None else before_row["fatal"]["time_s"]
            old_rejections += len(before_row["replan_rejection_events"])
            new_rejections += sum(event["time_s"] < end for event in new_rows[episode]["replan_rejection_events"])
            later_rejections += sum(event["time_s"] >= end for event in new_rows[episode]["replan_rejection_events"])
        matched[profile] = {"baseline_rejections_before_termination":old_rejections,
                            "candidate_rejections_in_same_time_span":new_rejections,
                            "candidate_rejections_after_baseline_termination":later_rejections}
    result = {"schema_version":1, "dataset":str(args.dataset), "source_frames":sum(len(ep["action"]) for ep in episodes),
              "source_episodes":[ep["episode"] for ep in episodes], "config":config,
              "config_overrides":{}, "profiles":{
                  "recorded":"Measured demonstration state interpolated on its original timestamps; fatal guards end replay.",
                  "reference":"First measured state is recorded; thereafter measured=previous command, an explicit perfect-tracking assumption."},
              "timing":{"policy_fps":15, "sender_hz":100, "inference_latency_s":0,
                        "source_timestamps":"recorded timestamps", "end_tail_seconds":args.tail_seconds},
              "stall_metric":{"yaw_demand_rad_gt":YAW_DEMAND, "per_tick_yaw_change_rad_le":YAW_STEP,
                              "tail_excluded":True, "meaning":"command-level low motion under demand, not physical failure"},
              "common_origin_projection":survey, "aggregate":aggregate, "episodes":results,
              "matched_time_span_rejections":matched,
              "source_native_invalid_rows":source_validation,
              "candidate_max_projection_correction_rad":config.get("max_projection_correction_rad", 0.01),
              "inputs_unchanged_during_validation":before == after, "elapsed_wall_s":time.monotonic()-started,
              "limitations":["Offline command replay only; no images, model inference, robot IO, physical tracking, or task-success evaluation.",
                             "Recorded feedback belongs to demonstrations, not the counterfactual generated command path.",
                             "Reference replay assumes perfect command tracking and cannot establish closed-loop success.",
                             "Inference has zero synthetic latency; the final no-update tail explicitly exercises TTL hold.",
                             "The 100 Hz clock is deterministic, not an OS scheduling or DDS timing benchmark."],
              "output_receipts":{"common_origin_projection_goals.npz":sha256(survey_path)}}
    target = args.output / "dataset_boundary_validation.json"
    target.write_text(json.dumps(result, indent=2) + "\n")
    (args.output / "inputs_after.json").write_text(json.dumps(after, indent=2) + "\n")
    (args.output / "receipt.json").write_text(json.dumps({"result":str(target), "sha256":sha256(target),
        "inputs_unchanged":before == after, "command":sys.argv}, indent=2) + "\n")
    print(json.dumps({"result":str(target), "aggregate":aggregate, "inputs_unchanged":before == after}), flush=True)
    if before != after:
        raise RuntimeError("source inputs changed during validation; rerun against stable code")


if __name__ == "__main__":
    main()
