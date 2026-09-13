"""Execute the frozen 15-pose calibration bank through reviewed HOME paths."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
import sys
import threading
import time


ROOT = Path(__file__).resolve().parents[1]
CORE_ROOT = ROOT / "igris_core"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(CORE_ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from igris_core import Robot, STABLE_ARM_GAINS  # noqa: E402
from igris_capture_control.camera_calibration import CameraCalibration  # noqa: E402
from igris_capture_control.capture_session import CaptureSession  # noqa: E402
from igris_capture_control.dds import URDF_NAMES  # noqa: E402
from run_igris_core_calibration_pilot import (  # noqa: E402
    BANK,
    DEFAULT_CALIBRATION,
    DEFAULT_CONFIG,
    MOVING_JOINTS,
    REFERENCE,
    _duration,
    capture_pose,
    write_json,
)


ROLE_ORDER = ("fit_primary", "fit_fallback", "heldout_validation")


def load_bank_plan(bank_path=BANK, reference_path=REFERENCE):
    bank = json.loads(Path(bank_path).read_text())
    reference = json.loads(Path(reference_path).read_text())
    if bank.get("kind") != "REDUNDANT_NOISE_AWARE_CALIBRATION_POSE_BANK":
        raise ValueError("expected the frozen noise-aware pose bank")
    home = dict(zip(URDF_NAMES, reference["home_low_start_q"], strict=True))
    poses = []
    for role in ROLE_ORDER:
        for row in bank["roles"][role]:
            route = row["home_to_target"]
            if not route.get("passes") or route.get("samples", 0) < 61 or route.get("minimum_gap_m", 0) < 0.010:
                raise ValueError(f"{row['id']} lacks a reviewed HOME path")
            targets = {name: float(row["joints_rad"][name]) for name in MOVING_JOINTS}
            poses.append({
                "id": row["id"],
                "role": role,
                "source_id": row["source_id"],
                "targets_rad": targets,
                "nominal_outbound_duration_s": _duration(home, targets),
                "reviewed_home_route": route,
                "noise_valid_rate": row["noise_valid_rate"],
            })
    if len(poses) != 15:
        raise ValueError(f"expected 15 frozen poses, got {len(poses)}")
    return {
        "kind": "IGRIS_CORE_FULL_CALIBRATION_BANK_PLAN",
        "route_policy": "reviewed HOME-to-target path, then the same path in reverse",
        "poses": poses,
        "commands_sent": 0,
        "hardware_approved": False,
    }


def state_named(status):
    return dict(zip(URDF_NAMES, status["joint_q"], strict=True))


def evaluate_pose(captures, target, start):
    records = [json.loads((Path(item["path"]) / "metadata.json").read_text()) for item in captures]
    corners = [record["detection"]["corner_count"] for record in records]
    rms = [(record.get("board_pose") or {}).get("reprojection_rms_px") for record in records]
    if records:
        actual = {
            name: statistics.median(record["joints_rad"][name] for record in records)
            for name in MOVING_JOINTS
        }
    else:
        actual = {name: math.nan for name in MOVING_JOINTS}
    errors = {
        name: actual[name] - target[name]
        for name in MOVING_JOINTS
        if math.isfinite(actual[name])
    }
    movement_norm = math.sqrt(sum((target[name] - start[name]) ** 2 for name in MOVING_JOINTS))
    error_norm = math.sqrt(sum(value ** 2 for value in errors.values())) if errors else math.nan
    ratio = 100.0 * error_norm / movement_norm if errors and movement_norm > 1e-6 else math.nan
    max_joint = max(errors, key=lambda name: abs(errors[name])) if errors else None
    valid_frames = sum(
        corner >= 8 and value is not None and value <= 1.5
        for corner, value in zip(corners, rms)
    )
    return {
        "captured_frames": len(records),
        "valid_frames": valid_frames,
        "frame_success_rate": valid_frames / 3.0,
        "corner_counts": corners,
        "corner_median": statistics.median(corners) if corners else None,
        "pnp_rms_px": rms,
        "actual_state_q_rad": actual,
        "actual_minus_target_rad": errors,
        "joint_rmse_rad": error_norm / math.sqrt(len(errors)) if errors else None,
        "joint_l2_error_rad": error_norm if errors else None,
        "commanded_l2_displacement_rad": movement_norm,
        "endpoint_error_rate_pct": ratio if math.isfinite(ratio) else None,
        "max_error_joint": max_joint,
        "max_abs_error_rad": abs(errors[max_joint]) if max_joint else None,
        "max_abs_error_deg": math.degrees(abs(errors[max_joint])) if max_joint else None,
        "visibility_qualified": len(records) == 3 and valid_frames == 3,
        "valid_for_calibration": False,
    }


def summary_for(poses):
    completed = [pose for pose in poses if pose.get("quality")]
    frames = sum(pose["quality"]["captured_frames"] for pose in completed)
    valid_frames = sum(pose["quality"]["valid_frames"] for pose in completed)
    ratios = [
        pose["quality"]["endpoint_error_rate_pct"] for pose in completed
        if pose["quality"].get("endpoint_error_rate_pct") is not None
    ]
    return {
        "planned_poses": 15,
        "completed_poses": len(completed),
        "pose_completion_rate": len(completed) / 15.0,
        "captured_frames": frames,
        "planned_frames": 45,
        "capture_rate": frames / 45.0,
        "valid_frames": valid_frames,
        "frame_success_rate": valid_frames / 45.0,
        "fully_visibility_qualified_poses": sum(
            pose["quality"]["visibility_qualified"] for pose in completed
        ),
        "mean_endpoint_error_rate_pct": statistics.mean(ratios) if ratios else None,
        "median_endpoint_error_rate_pct": statistics.median(ratios) if ratios else None,
        "maximum_endpoint_error_rate_pct": max(ratios) if ratios else None,
    }


def summarize_motion_trace(trace):
    if not trace:
        return {"samples": 0}
    per_joint = {}
    for name in MOVING_JOINTS:
        axis = URDF_NAMES.index(name)
        values = [abs(row["q_cmd"][axis] - row["joint_q"][axis]) for row in trace]
        per_joint[name] = max(values)
    worst = max(per_joint, key=per_joint.get)
    segment_durations = {}
    for row in trace:
        segment_durations[row["segment"]] = max(
            segment_durations.get(row["segment"], 0.0), row["t"]
        )
    return {
        "samples": len(trace),
        "duration_s": sum(segment_durations.values()),
        "max_command_state_error_rad_by_joint": per_joint,
        "worst_joint": worst,
        "maximum_command_state_error_rad": per_joint[worst],
        "maximum_command_state_error_deg": math.degrees(per_joint[worst]),
    }


def run_live(args, plan, output):
    calibration = CameraCalibration(args.camera_calibration)
    calibration.refresh_identity()
    if not calibration.status()["binding_valid"]:
        raise RuntimeError(calibration.status()["error"])
    result = {
        "kind": "IGRIS_CORE_FULL_CALIBRATION_BANK_RUN",
        "plan": plan,
        "current_session_hardware_authorized": True,
        "physical_ready_confirmed": True,
        "hoist_confirmed": True,
        "tracking_error_gate_enabled": False,
        "servo_origin": "fresh state joint_q for commanded axes",
        "poses": [],
        "valid_for_calibration": False,
    }
    write_json(output / "manifest.json", result)
    with Robot(
        config=args.config,
        gains=STABLE_ARM_GAINS,
    ) as robot:
        try:
            result["observed_before"] = robot.status()
            result["home"] = robot.initialize()
            result["low"] = robot.prepare(mode="low")
            live_home = state_named(robot.status())
            home_target = {name: live_home[name] for name in MOVING_JOINTS}
            result["live_home_state_q_rad"] = home_target
            write_json(output / "manifest.json", result)
            with robot.motion(tracking_error_gate=False) as motion:
                for index, pose in enumerate(plan["poses"], 1):
                    motion.trace.clear()
                    start_status = robot.status()
                    start = state_named(start_status)
                    pose_result = {
                        "pose": pose,
                        "start_state_q_rad": {name: start[name] for name in MOVING_JOINTS},
                        "capture": {"captures": []},
                    }
                    result["poses"].append(pose_result)
                    write_json(output / "manifest.json", result)
                    outbound_duration = _duration(start, pose["targets_rad"])
                    pose_result["outbound_duration_s"] = outbound_duration
                    motion.servo(
                        pose["targets_rad"],
                        duration=outbound_duration,
                        rebase_from_state=True,
                    )
                    motion.wait(args.settle_s)
                    session = CaptureSession(output / pose["id"] / "captures", calibration=calibration)
                    session.preview = {
                        "candidate": pose["id"],
                        "source_id": pose["source_id"],
                        "passes_geometry_screen": True,
                        "reviewed_route": pose["reviewed_home_route"],
                        "source": "igris-core full calibration bank",
                    }
                    stop = threading.Event()
                    worker = threading.Thread(
                        target=capture_pose,
                        kwargs={
                            "session": session,
                            "feed_dir": args.feed_dir,
                            "count": 3,
                            "deadline_s": args.capture_window_s,
                            "min_spacing_s": 0.2,
                            "stop": stop,
                            "result": pose_result["capture"],
                        },
                        daemon=True,
                    )
                    worker.start()
                    motion.wait(args.capture_window_s)
                    worker.join(timeout=2)
                    if worker.is_alive():
                        stop.set()
                        worker.join(timeout=2)
                        raise RuntimeError("capture worker did not stop")
                    pose_result["quality"] = evaluate_pose(
                        pose_result["capture"]["captures"], pose["targets_rad"], start
                    )
                    pose_result["reached"] = robot.status()
                    write_json(output / "manifest.json", result)
                    quality = pose_result["quality"]
                    print(json.dumps({
                        "progress": f"{index}/15",
                        "pose": pose["id"],
                        "source_id": pose["source_id"],
                        "frames": quality["captured_frames"],
                        "corners": quality["corner_counts"],
                        "endpoint_error_rate_pct": quality["endpoint_error_rate_pct"],
                        "max_error_joint": quality["max_error_joint"],
                        "max_abs_error_deg": quality["max_abs_error_deg"],
                    }, ensure_ascii=False), flush=True)
                    capture_error = pose_result["capture"].get("error")
                    blocks = pose_result["capture"].get("last_status", {}).get("capture_blocks", [])
                    non_visibility_blocks = [
                        block for block in blocks
                        if "보드 코너가 8개 미만" not in block and "이미 저장" not in block
                    ]
                    if capture_error and non_visibility_blocks:
                        raise RuntimeError(
                            f"{pose['id']} capture fault: {capture_error}; blocks={non_visibility_blocks}"
                        )
                    reached = state_named(robot.status())
                    return_duration = _duration(reached, home_target)
                    pose_result["return_duration_s"] = return_duration
                    motion.servo(
                        home_target,
                        duration=return_duration,
                        rebase_from_state=True,
                    )
                    motion.wait(args.home_settle_s)
                    returned = state_named(robot.status())
                    pose_result["return_home_max_abs_error_rad"] = max(
                        abs(returned[name] - home_target[name]) for name in MOVING_JOINTS
                    )
                    pose_result["motion_trace_summary"] = summarize_motion_trace(motion.trace)
                    result["summary"] = summary_for(result["poses"])
                    write_json(output / "manifest.json", result)
            result["after_hold"] = robot.status()
            result["summary"] = summary_for(result["poses"])
            result["completed"] = result["summary"]["completed_poses"] == 15
            result["limitations"] = [
                "Tracking-error cutoff was disabled by operator request",
                "Endpoint errors use captured state q, not controller command q",
                "Visibility qualification is not a hand-eye calibration fit",
                "Host receive pairing is not exposure synchronization",
            ]
            write_json(output / "manifest.json", result)
        except BaseException as exc:
            result["error"] = f"{type(exc).__name__}: {exc}"
            if "motion" in locals() and motion.trace:
                result["fault_trace_summary"] = summarize_motion_trace(motion.trace)
            result["summary"] = summary_for(result["poses"])
            try:
                result["after_hold"] = robot.status()
            except BaseException as status_exc:
                result["after_hold_error"] = f"{type(status_exc).__name__}: {status_exc}"
            write_json(output / "manifest.json", result)
            raise
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, default=BANK)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--camera-calibration", type=Path, default=DEFAULT_CALIBRATION)
    parser.add_argument("--feed-dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--settle-s", type=float, default=2.0)
    parser.add_argument("--capture-window-s", type=float, default=8.0)
    parser.add_argument("--home-settle-s", type=float, default=1.0)
    parser.add_argument("--execute-authorized", action="store_true")
    parser.add_argument("--physical-ready", action="store_true")
    parser.add_argument("--hoist-confirmed", action="store_true")
    args = parser.parse_args()
    plan = load_bank_plan(args.bank, args.reference)
    if not args.execute_authorized:
        print(json.dumps({"mode": "PLAN_ONLY", "hardware_commands_sent": 0, "plan": plan}, indent=2))
        return 0
    if not args.physical_ready or not args.hoist_confirmed or args.feed_dir is None:
        raise ValueError("live run requires physical-ready, hoist-confirmed, and feed-dir")
    output = args.output or ROOT / "artifacts/igris_core_calibration" / time.strftime("bank_%Y%m%d_%H%M%S")
    output.mkdir(parents=True, exist_ok=False)
    result = run_live(args, plan, output)
    print(json.dumps({
        "status": "COMPLETED" if result["completed"] else "INCOMPLETE",
        "summary": result["summary"],
        "after_hold": result["after_hold"]["mode"],
        "manifest": str((output / "manifest.json").resolve()),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
