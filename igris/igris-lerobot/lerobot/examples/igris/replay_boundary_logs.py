"""Replay saved ACT targets through InterpolatedTarget without opening robot transports.

Run once with each source tree on PYTHONPATH. Input is a gzip JSON bundle with
windows, run configs, full 31D command snapshots, inference timestamps, and the
controller parameter YAML. No checkpoint, camera, DDS, or robot connection is used.
"""

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

from lerobot.robots.igris_c import act_direct
from lerobot.robots.igris_c.act_direct import InterpolatedTarget, polynomial_controls


def seed_target(row, contract, limits, cfg):
    """Resume an observed position at rest; missing derivative state is not invented."""
    target = InterpolatedTarget(row["q"], contract, contract.owned, limits, cfg)
    target.seq = row["policy_seq"]
    target.observed = row["at"] - row["policy_age"]
    target.goal = np.asarray(row["policy_target"], dtype=float)
    target.requested_goal = np.asarray(row["requested_policy_target"], dtype=float)
    fraction = row.get("target_projection_fraction")
    if fraction is not None:
        target.projection_fraction = fraction
    if hasattr(target, "target_projected"):
        target.target_projected = row.get("target_projected", fraction is not None and fraction < 1.0)
        target.correction_axes = list(row.get("correction_axes", []))
        target.max_correction_rad = float(row.get("max_correction_rad", 0.0))
    # The initial constant curve is itself a validated fallback after a replan rejection.
    target._positions(target.q)
    target.planned_endpoint = (target.q.copy(), np.zeros(31))
    target.holding = row.get("policy_holding", False)
    return target


def replay_window(bundle, window, tracking, overrides):
    run = bundle["runs"][window["run"]]
    cfg = run["config"] | overrides
    contract = SimpleNamespace(owned=tuple(bundle["owned"]), fps=bundle["fps"])
    params = yaml.safe_load(bundle["controller_params_yaml"])["igris_c_param_server"]["ros__parameters"]
    limits = tuple(np.asarray(params[key], dtype=float) for key in ("position_min", "position_max"))
    rows = [
        row for row in run["rows"]
        if window["start_s"] - window["warmup_s"] <= row["elapsed_s"] <= window["end_s"] + 1e-6
    ]
    if not rows:
        raise ValueError(f"no rows for {window['id']}")
    if any(row["control_phase"] != "policy" for row in rows):
        raise ValueError("select policy-only windows; reset motion is a different controller")
    if len({row["policy_generation"] for row in rows}) != 1:
        raise ValueError("split windows at policy generation changes")
    if any(b["at"] <= a["at"] for a, b in zip(rows, rows[1:], strict=False)):
        raise ValueError("command timestamps must strictly increase")
    target = seed_target(rows[0], contract, limits, cfg)
    metrics = {
        "window": window,
        "tracking": tracking,
        "config_overrides": overrides,
        "max_tracking_error": cfg["max_tracking_error"],
        "boundary_policy": cfg.get("boundary_policy", "reject"),
        "derivative_gates": {key: cfg.get(key, True) for key in act_direct.DERIVATIVE_GATES},
        "source_commands_sha256": run["source_commands_sha256"],
        "seed_elapsed_s": rows[0]["elapsed_s"],
        "seed_derivatives": "zero velocity, acceleration, jerk; not logged historical derivatives",
        "available_commands": len(rows),
        "command_interval_s": {
            "min": min(b["at"] - a["at"] for a, b in zip(rows, rows[1:], strict=False)),
            "max": max(b["at"] - a["at"] for a, b in zip(rows, rows[1:], strict=False)),
        } if len(rows) > 1 else None,
        "available_window_commands": sum(row["elapsed_s"] >= window["start_s"] for row in rows),
        "submitted_results": 0,
        "accepted_replans": 0,
        "window_replan_rejections": 0,
        "window_accepted_replans": 0,
        "missing_inference_timestamps": 0,
        "sample_position_guard_violations": 0,
        "accepted_curve_position_guard_violations": 0,
        "peak_sample_derivatives": [0.0, 0.0, 0.0],
        "peak_accepted_curve_derivative_bounds": [0.0, 0.0, 0.0],
        "failure": None,
        "rejection_errors": {},
    }
    trace = []
    for row in rows:
        now = row["at"]
        # Ideal tracking follows the previously accepted continuous trajectory at this tick.
        # A retarget is C3-continuous, so its position at this instant is unchanged.
        measured = (
            target.q.copy() if target.holding else target.curve.sample(now)
        ) if tracking == "ideal" else np.asarray(row["measured_q"], dtype=float)
        stage = "submit"
        before_rejections = target.replan_rejections
        before_curve = target.curve
        try:
            if row["policy_seq"] != target.seq:
                key = f"{row['policy_generation']}:{row['policy_seq']}"
                timing = run["timings"].get(key)
                if timing is None:
                    metrics["missing_inference_timestamps"] += 1
                    observed = now - row["policy_age"]
                    finished = observed
                else:
                    observed, finished = timing["observed"], timing["finished"]
                target.submit(
                    row["policy_seq"], observed, finished,
                    np.asarray(row["requested_policy_target"])[list(contract.owned)], measured, now,
                )
                metrics["submitted_results"] += 1
            stage = "sample"
            q = target.sample(now, measured)
            stage = "independent_sample_position_check"
            target._positions(q)
            if target.curve is not before_curve and not target.holding:
                metrics["accepted_replans"] += 1
                metrics["window_accepted_replans"] += row["elapsed_s"] >= window["start_s"]
                for coefficients in (target.curve.coefficients, target.curve.stop_coefficients):
                    stage = "independent_accepted_curve_position_check"
                    target._positions(polynomial_controls(coefficients, target.curve.duration_s))
                    for order in range(1, 4):
                        bound = float(np.max(np.abs(polynomial_controls(
                            coefficients, target.curve.duration_s, order
                        )[..., target.axes])))
                        metrics["peak_accepted_curve_derivative_bounds"][order - 1] = max(
                            metrics["peak_accepted_curve_derivative_bounds"][order - 1], bound
                        )
            for order in range(1, 4):
                value = float(np.max(np.abs(target.curve.sample(now, order)[target.axes])))
                metrics["peak_sample_derivatives"][order - 1] = max(
                    metrics["peak_sample_derivatives"][order - 1], value
                )
        except (ValueError, TimeoutError) as exc:
            if stage == "independent_sample_position_check":
                metrics["sample_position_guard_violations"] += 1
            if stage == "independent_accepted_curve_position_check":
                metrics["accepted_curve_position_guard_violations"] += 1
            metrics["failure"] = {
                "elapsed_s": row["elapsed_s"], "stage": stage,
                "error_type": type(exc).__name__, "message": str(exc),
            }
            break
        if target.replan_rejections > before_rejections:
            metrics["window_replan_rejections"] += row["elapsed_s"] >= window["start_s"]
            error = target.last_replan_error
            metrics["rejection_errors"][error] = metrics["rejection_errors"].get(error, 0) + 1
        projection_mode = target.diagnostics().get("projection_mode", "common_scalar_fraction")
        projected = getattr(target, "target_projected", None)
        if projected is None:
            projected = target.projection_fraction is not None and target.projection_fraction < 1.0
        trace.append({
            "elapsed_s": row["elapsed_s"], "seq": row["policy_seq"],
            "in_window": row["elapsed_s"] >= window["start_s"],
            "requested_yaw": row["requested_policy_target"][0],
            "recorded_sent_yaw": row["q"][0], "recorded_measured_yaw": row["measured_q"][0],
            "replayed_goal_yaw": float(target.goal[0]), "replayed_yaw": float(q[0]),
            "requested_right_elbow": row["requested_policy_target"][25],
            "replayed_right_elbow": float(q[25]),
            "projection_fraction": (
                target.projection_fraction if projection_mode == "common_scalar_fraction" else None
            ),
            "holding": target.holding,
            "projection_mode": projection_mode,
            "target_projected": projected,
            "correction_axes": getattr(target, "correction_axes", None),
            "max_correction_rad": getattr(target, "max_correction_rad", None),
            "replan_rejections": target.replan_rejections, "replan_status": target.replan_status,
            "tracking_error_rad": target.tracking_error_rad,
            "max_owned_recorded_q_difference_rad": float(
                np.max(abs(q[target.axes] - np.asarray(row["q"])[target.axes]))
            ),
            "q": q.tolist(),
        })
    metrics["hold_events"] = target.hold_events
    metrics["replan_rejections"] = target.replan_rejections
    metrics["completed_commands"] = len(trace)
    selected = [row for row in trace if row["in_window"]]
    metrics["completed_window_commands"] = len(selected)
    historical = [row for row in rows if row["elapsed_s"] >= window["start_s"]]
    if historical:
        metrics["historical_replan_rejections_delta"] = (
            historical[-1]["replan_rejections"] - historical[0]["replan_rejections"]
        )
    if selected:
        q = np.asarray([row["q"] for row in selected])
        metrics.update({
            "completed_start_s": selected[0]["elapsed_s"],
            "completed_end_s": selected[-1]["elapsed_s"],
            "yaw_range_rad": [float(q[:, 0].min()), float(q[:, 0].max())],
            "yaw_span_rad": float(np.ptp(q[:, 0])),
            "yaw_net_change_rad": float(q[-1, 0] - q[0, 0]),
            "right_elbow_range_rad": [float(q[:, 25].min()), float(q[:, 25].max())],
            "owned_joint_spans_rad": np.ptp(q[:, target.axes], axis=0).tolist(),
            "max_recorded_q_difference_rad": max(
                row["max_owned_recorded_q_difference_rad"] for row in selected
            ),
            "peak_tracking_error_rad": max(row["tracking_error_rad"] for row in selected),
            "mean_absolute_requested_yaw_error_rad": float(np.mean([
                abs(row["requested_yaw"] - row["replayed_yaw"]) for row in selected
            ])),
        })
    return metrics, trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--tracking", choices=("ideal", "recorded", "both"), default="both")
    parser.add_argument("--config-overrides", type=json.loads, default={})
    parser.add_argument("--windows", nargs="*")
    args = parser.parse_args()
    bundle = json.loads(gzip.decompress(args.input.read_bytes()))
    args.output.mkdir(parents=True, exist_ok=True)
    source = Path(act_direct.__file__)
    report = {
        "label": args.label, "implementation": str(source),
        "hardware_executed": False,
        "implementation_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "trajectory_and_limits_sha256": {
            name: hashlib.sha256(source.with_name(name).read_bytes()).hexdigest()
            for name in ("core_trajectory.py", "core_safe_set.py")
        },
        "replay_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "limitations": [
            "Open-loop logged policy targets; no inference rerun or simulated robot physics.",
            "Recorded 100 Hz timestamps drive virtual time; DDS IO, real-time deadlines, "
            "and hardware tracking are not exercised.",
            "Command post-write timestamps approximate unlogged submit/sample times by several milliseconds.",
            "Each window starts from recorded q at rest; "
            "original curve velocity/acceleration/jerk are unavailable.",
            "Window seeds resume an ongoing policy; startup/handoff checks are outside this replay's scope.",
            "Warmup reduces but does not eliminate seed-state differences; "
            "compare baseline replay to original commands.",
            "Recorded measured_q belongs to the old path; a tracking stop is a counterfactual diagnostic, "
            "not proof of hardware failure.",
            "Ideal tracking assumes perfect following and cannot establish real-world task success.",
            "Original disabled derivative gates remain disabled unless explicitly overridden; "
            "position guards remain active.",
        ],
        "results": [],
    }
    tracking_modes = ("ideal", "recorded") if args.tracking == "both" else (args.tracking,)
    for window in bundle["windows"]:
        if args.windows and window["id"] not in args.windows:
            continue
        for tracking in tracking_modes:
            metrics, trace = replay_window(bundle, window, tracking, args.config_overrides)
            report["results"].append(metrics)
            if trace:
                path = args.output / f"{args.label}_{window['id']}_{tracking}.csv"
                with path.open("w", newline="") as output:
                    writer = csv.DictWriter(output, fieldnames=[key for key in trace[0] if key != "q"])
                    writer.writeheader()
                    writer.writerows(
                        {key: value for key, value in row.items() if key != "q"} for row in trace
                    )
            print(json.dumps({
                "window": window["id"], "tracking": tracking,
                "completed": metrics["completed_window_commands"],
                "expected": metrics["available_window_commands"],
                "yaw_span": metrics.get("yaw_span_rad"), "rejections": metrics["replan_rejections"],
                "failure": metrics["failure"],
            }), flush=True)
    (args.output / f"{args.label}_report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
