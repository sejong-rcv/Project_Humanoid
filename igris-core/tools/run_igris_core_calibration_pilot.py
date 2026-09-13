"""Run the approved two-pose visibility pilot through igris-core.

Plan-only mode is the default. Live execution additionally requires explicit
authorization, physical readiness, hoist confirmation, a fresh RGB-D feed,
and all igris-core runtime safety gates. Any first-pose quality failure ends
the session through Hold without moving to pose two.
"""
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

from igris_core import Robot, STABLE_ARM_GAINS  # noqa: E402
from igris_capture_control.camera_calibration import CameraCalibration  # noqa: E402
from igris_capture_control.capture_session import CaptureSession, read_rgbd_packet  # noqa: E402
from igris_capture_control.dds import URDF_NAMES  # noqa: E402


PILOT = ROOT / "artifacts/left_calibration_two_pose_pilot_20260912/pilot_plan.json"
BANK = ROOT / "artifacts/left_calibration_pose_bank_20260912/pose_bank.json"
REFERENCE = ROOT / "artifacts/left_near_expansion_20260910/reference.json"
DEFAULT_CONFIG = CORE_ROOT / "config/ig17.calibration.toml"
DEFAULT_CALIBRATION = ROOT / "configs/d435_215222076321.json"
MOVING_JOINTS = (
    "l_shoulder_pitch", "l_shoulder_roll", "l_shoulder_yaw",
    "l_elbow_pitch", "l_wrist_yaw", "l_wrist_roll", "l_wrist_pitch",
    "neck_yaw", "neck_pitch",
)


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def _duration(start, goal):
    return max(6.0, float(1.875 * max(abs(goal[name] - start[name]) for name in MOVING_JOINTS) / 0.15))


def load_live_plan(pilot_path=PILOT, bank_path=BANK, reference_path=REFERENCE):
    pilot = json.loads(Path(pilot_path).read_text())
    bank = json.loads(Path(bank_path).read_text())
    reference = json.loads(Path(reference_path).read_text())
    if pilot.get("kind") != "TWO_POSE_VISIBILITY_QUALIFICATION_PILOT" or len(pilot.get("poses", [])) != 2:
        raise ValueError("expected the reviewed two-pose pilot")
    bank_rows = {pose["source_id"]: pose for poses in bank["roles"].values() for pose in poses}
    home = dict(zip(URDF_NAMES, reference["home_low_start_q"], strict=True))
    result = []
    previous = home
    for index, pose in enumerate(pilot["poses"]):
        source = pose["source_id"]
        if source not in bank_rows:
            raise ValueError(f"pilot source is not in the frozen pose bank: {source}")
        bank_pose = bank_rows[source]
        targets = {name: float(pose["joints_rad"][name]) for name in MOVING_JOINTS}
        if any(not math.isfinite(value) for value in targets.values()):
            raise ValueError("pilot target contains a non-finite value")
        route = bank_pose["home_to_target"] if index == 0 else pilot["paths"][1]
        if not route.get("passes") or route.get("samples", 0) < 61 or route.get("minimum_gap_m", 0) < 0.010:
            raise ValueError("pilot path does not pass the reviewed 10 mm / 61-sample gate")
        duration = _duration(previous, targets)
        if not 3 <= duration <= 35:
            raise ValueError("pilot duration is outside 3..35 seconds")
        result.append({
            "id": pose["id"],
            "source_id": source,
            "targets_rad": targets,
            "duration_s": duration,
            "reviewed_route": route,
            "noise_valid_rate": pose["noise_valid_rate"],
        })
        previous = targets
    return {
        "kind": "IGRIS_CORE_TWO_POSE_VISIBILITY_PILOT_PLAN",
        "poses": result,
        "capture_policy": pilot["capture_policy"],
        "hardware_approved": False,
        "commands_sent": 0,
    }


def require_live_flags(args):
    if not args.execute_authorized:
        return
    if not args.physical_ready or not args.hoist_confirmed:
        raise ValueError("--physical-ready and --hoist-confirmed are required")
    if args.feed_dir is None:
        raise ValueError("--feed-dir is required")


def _source_time(metadata):
    return int(metadata["camera_source_sec"]) + int(metadata["camera_source_nanosec"]) / 1e9


def capture_pose(session, feed_dir, count, deadline_s, min_spacing_s, stop, result):
    last_frame = None
    last_saved_source_time = None
    rejections = []
    try:
        session.calibration.refresh_identity()
        result["capture_identity"] = session.calibration.status()
        if not result["capture_identity"]["binding_valid"]:
            raise RuntimeError(result["capture_identity"]["error"])
        deadline = time.monotonic() + deadline_s
        while not stop.is_set() and time.monotonic() < deadline and len(result["captures"]) < count:
            metadata, jpeg, depth = read_rgbd_packet(feed_dir / "frame.packet")
            frame = metadata.get("camera_frames")
            if frame != last_frame:
                session.ingest(metadata, jpeg, depth)
                last_frame = frame
                status = session.status()
                source_time = _source_time(metadata)
                spacing_ok = last_saved_source_time is None or source_time - last_saved_source_time >= min_spacing_s
                if status["can_capture"] and spacing_ok:
                    result["captures"].append(session.capture())
                    last_saved_source_time = source_time
                elif not status["can_capture"] and (not rejections or rejections[-1] != status["capture_blocks"]):
                    rejections.append(status["capture_blocks"])
            time.sleep(0.02)
        result["last_status"] = session.status()
        result["rejections"] = rejections[-20:]
        if len(result["captures"]) < count:
            raise RuntimeError(f"captured {len(result['captures'])}/{count} stationary frames")
    except BaseException as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"


def evaluate_captures(captures, required_corners, maximum_rms):
    records = [json.loads((Path(item["path"]) / "metadata.json").read_text()) for item in captures]
    corners = [record["detection"]["corner_count"] for record in records]
    rms = [(record.get("board_pose") or {}).get("reprojection_rms_px") for record in records]
    source_times = [_source_time(record["observation"]) for record in records]
    spacings = [b - a for a, b in zip(source_times, source_times[1:])]
    passed = (
        len(records) == 3
        and statistics.median(corners) >= required_corners
        and all(value is not None and value <= maximum_rms for value in rms)
        and all(value >= 0.2 - 1e-6 for value in spacings)
    )
    return {
        "visibility_qualified": passed,
        "corner_counts": corners,
        "corner_median": statistics.median(corners),
        "pnp_rms_px": rms,
        "source_frame_spacings_s": spacings,
        "valid_for_calibration": False,
    }


def run_live(args, plan, output):
    calibration = CameraCalibration(args.camera_calibration)
    calibration.refresh_identity()
    if not calibration.status()["binding_valid"]:
        raise RuntimeError(calibration.status()["error"])
    result = {
        "kind": "IGRIS_CORE_TWO_POSE_VISIBILITY_PILOT",
        "plan": plan,
        "current_session_hardware_authorized": True,
        "physical_ready_confirmed": True,
        "hoist_confirmed": True,
        "camera_settings_changed": False,
        "tracking_error_gate_enabled": not args.disable_tracking_error_gate,
        "servo_origin": "fresh state feedback for commanded axes",
        "poses": [],
        "valid_for_calibration": False,
    }
    write_json(output / "manifest.json", result)
    with Robot(
        config=args.config,
        gains=STABLE_ARM_GAINS,
        record_path=output / "igris_core_trace.jsonl",
        record_metadata={"experiment": "two_pose_visibility_pilot"},
    ) as robot:
        result["observed_before"] = robot.status()
        write_json(output / "manifest.json", result)
        result["home"] = robot.initialize()
        result["low"] = robot.prepare(mode="low")
        try:
            with robot.motion(
                tracking_error_gate=not args.disable_tracking_error_gate,
            ) as motion:
                for pose_index, pose in enumerate(plan["poses"]):
                    pose_result = {"pose": pose, "capture": {"captures": []}}
                    result["poses"].append(pose_result)
                    write_json(output / "manifest.json", result)
                    motion.servo(
                        pose["targets_rad"],
                        duration=pose["duration_s"],
                        rebase_from_state=True,
                    )
                    motion.wait(args.settle_s)
                    session = CaptureSession(output / pose["id"] / "captures", calibration=calibration)
                    session.preview = {
                        "candidate": pose["id"],
                        "source_id": pose["source_id"],
                        "reviewed_route": pose["reviewed_route"],
                        "source": "igris-core two-pose visibility pilot",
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
                    if pose_result["capture"].get("error"):
                        raise RuntimeError(pose_result["capture"]["error"])
                    pose_result["quality"] = evaluate_captures(
                        pose_result["capture"]["captures"],
                        plan["capture_policy"]["required_corner_median"],
                        plan["capture_policy"]["maximum_pnp_rms_px"],
                    )
                    pose_result["reached"] = robot.status()
                    pose_result["trace_end_index"] = len(motion.trace)
                    write_json(output / "manifest.json", result)
                    if not pose_result["quality"]["visibility_qualified"]:
                        raise RuntimeError(f"{pose['id']} visibility quality failed; pose 2 blocked")
                result["trace"] = motion.trace
        except BaseException as exc:
            if "motion" in locals():
                result["trace"] = motion.trace
            result["error"] = f"{type(exc).__name__}: {exc}"
            try:
                result["after_hold"] = robot.status()
            except BaseException as status_exc:
                result["after_hold_error"] = f"{type(status_exc).__name__}: {status_exc}"
            write_json(output / "manifest.json", result)
            raise
        result["after_hold"] = robot.status()
    result["pilot_passed"] = all(pose["quality"]["visibility_qualified"] for pose in result["poses"])
    result["valid_for_calibration"] = False
    result["limitations"] = [
        "Visibility qualification is not a hand-eye calibration fit",
        "Host receive pairing is not exposure synchronization",
        "Physical wrist-to-board transform remains to be estimated",
    ]
    write_json(output / "manifest.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=PILOT)
    parser.add_argument("--bank", type=Path, default=BANK)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--camera-calibration", type=Path, default=DEFAULT_CALIBRATION)
    parser.add_argument("--feed-dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--settle-s", type=float, default=2.0)
    parser.add_argument("--capture-window-s", type=float, default=8.0)
    parser.add_argument("--execute-authorized", action="store_true")
    parser.add_argument("--physical-ready", action="store_true")
    parser.add_argument("--hoist-confirmed", action="store_true")
    parser.add_argument("--disable-tracking-error-gate", action="store_true")
    args = parser.parse_args()
    plan = load_live_plan(args.pilot, args.bank, args.reference)
    require_live_flags(args)
    if not args.execute_authorized:
        print(json.dumps({"mode": "PLAN_ONLY", "hardware_commands_sent": 0, "plan": plan}, indent=2))
        return 0
    if not 0.8 <= args.settle_s <= 10 or not 3 <= args.capture_window_s <= 20:
        raise ValueError("settle must be 0.8..10 s and capture window 3..20 s")
    output = args.output or ROOT / "artifacts/igris_core_calibration" / time.strftime("pilot_%Y%m%d_%H%M%S")
    output.mkdir(parents=True, exist_ok=False)
    result = run_live(args, plan, output)
    print(json.dumps({
        "status": "PILOT_PASSED" if result["pilot_passed"] else "PILOT_FAILED",
        "poses": [{"id": p["pose"]["id"], "quality": p["quality"]} for p in result["poses"]],
        "after_hold": result["after_hold"]["mode"],
        "manifest": str((output / "manifest.json").resolve()),
        "valid_for_calibration": False,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
