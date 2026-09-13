"""Run one approval-gated IGRIS-C calibration pose through ``igris-core``.

Without ``--execute-authorized`` this command only prints the frozen plan.  A
live run requires explicit physical-readiness and hardware-authorization flags,
fresh Robot telemetry, a reviewed HOME-to-target mounted-board path, and the
already-running read-only RGB-D observation feed.  It never opens or configures
the RealSense device.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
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


PLAN = ROOT / "artifacts/left_calibration_information_20260910/optimized_plan.json"
DEFAULT_CONFIG = CORE_ROOT / "config/ig17.calibration.toml"
DEFAULT_CALIBRATION = ROOT / "configs/d435_215222076321.json"
CALIBRATION_GAINS = STABLE_ARM_GAINS
MOVING_JOINTS = (
    "l_shoulder_pitch",
    "l_shoulder_roll",
    "l_shoulder_yaw",
    "l_elbow_pitch",
    "l_wrist_yaw",
    "l_wrist_roll",
    "l_wrist_pitch",
    "neck_yaw",
    "neck_pitch",
)
FIT_POSES = frozenset({"left_info_01", "left_info_05", "left_info_06", "left_info_07", "left_info_08", "left_info_09"})
VALIDATION_POSES = frozenset({"left_info_03", "left_info_10"})
EXCLUDED_POSES = frozenset({"left_info_02", "left_info_04", "left_info_11"})


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def load_pose(path: Path, pose_id: str) -> tuple[dict, dict]:
    plan = json.loads(path.read_text())
    rows = {row["id"]: row for row in plan["presets"]}
    if pose_id not in rows:
        raise ValueError(f"unknown calibration pose: {pose_id}")
    pose = rows[pose_id]
    missing = set(MOVING_JOINTS) - set(pose["joints_rad"])
    if missing:
        raise ValueError(f"pose is missing moving joints: {sorted(missing)}")
    targets = {name: float(pose["joints_rad"][name]) for name in MOVING_JOINTS}
    if any(not math.isfinite(value) for value in targets.values()):
        raise ValueError("pose contains non-finite moving targets")
    route = pose.get("home_to_target", {})
    if not route.get("passes") or float(route.get("minimum_gap_m", 0.0)) < 0.010:
        raise ValueError("reviewed HOME-to-target mounted-board path is not accepted")
    if int(route.get("samples", 0)) < 61:
        raise ValueError("reviewed mounted-board path has too few samples")
    duration = float(pose["duration_from_home_s"])
    if not math.isfinite(duration) or not 3.0 <= duration <= 35.0:
        raise ValueError("reviewed HOME-to-target duration is outside 3..35 s")
    split = "fit" if pose_id in FIT_POSES else "validation" if pose_id in VALIDATION_POSES else "excluded"
    return pose, {
        "candidate": pose_id,
        "split": split,
        "moving_joints": list(MOVING_JOINTS),
        "targets_rad": targets,
        "duration_s": duration,
        "reviewed_route": route,
        "rendered_corners": pose.get("rendered_corners"),
        "prior_hardware_approved": bool(pose.get("hardware_approved", False)),
        "plan_path": str(path.resolve()),
    }


def require_live_flags(args: argparse.Namespace, preflight: dict) -> None:
    if not args.execute_authorized:
        return
    if not args.physical_ready:
        raise ValueError("--physical-ready is required for a live trial")
    if preflight["split"] == "excluded":
        raise ValueError("this pose is excluded by the preserved fit/validation policy")
    if args.feed_dir is None:
        raise ValueError("--feed-dir is required for a live capture")


def _capture_worker(
    *,
    session: CaptureSession,
    feed_dir: Path,
    count: int,
    deadline_s: float,
    stop: threading.Event,
    result: dict,
) -> None:
    last_frame = None
    rejections: list[list[str]] = []
    try:
        if session.calibration is not None:
            session.calibration.refresh_identity()
            result["capture_identity"] = session.calibration.status()
            if not result["capture_identity"]["binding_valid"]:
                raise RuntimeError(result["capture_identity"]["error"])
        deadline = time.monotonic() + deadline_s
        while not stop.is_set() and time.monotonic() < deadline and len(result["captures"]) < count:
            metadata, jpeg, depth = read_rgbd_packet(feed_dir / "frame.packet")
            if metadata.get("camera_frames") != last_frame:
                session.ingest(metadata, jpeg, depth)
                last_frame = metadata.get("camera_frames")
                status = session.status()
                if status["can_capture"]:
                    result["captures"].append(session.capture())
                elif not rejections or rejections[-1] != status["capture_blocks"]:
                    rejections.append(status["capture_blocks"])
            time.sleep(0.05)
        result["last_status"] = session.status()
        result["rejections"] = rejections[-20:]
        if len(result["captures"]) < count:
            raise RuntimeError(f"captured {len(result['captures'])}/{count} stationary frames")
    except BaseException as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"


def run_live(args: argparse.Namespace, preflight: dict, output: Path) -> dict:
    calibration = CameraCalibration(args.camera_calibration)
    calibration.refresh_identity()
    if not calibration.status()["binding_valid"]:
        raise RuntimeError(calibration.status()["error"])
    session = CaptureSession(output / "captures", calibration=calibration)
    capture_result: dict = {"captures": []}
    result: dict = {
        "kind": "IGRIS_CORE_SINGLE_POSE_CALIBRATION_TRIAL",
        "preflight": preflight,
        "current_session_hardware_authorized": True,
        "physical_ready_confirmed": True,
        "camera_settings_changed": False,
        "valid_for_calibration": False,
    }
    with Robot(config=args.config, gains=CALIBRATION_GAINS) as robot:
        result["observed_before"] = robot.status()
        _write_json(output / "manifest.json", result)
        result["home"] = robot.initialize()
        result["low"] = robot.prepare(mode="low")
        try:
            with robot.motion() as motion:
                motion.servo(preflight["targets_rad"], duration=preflight["duration_s"])
                motion.wait(args.settle_s)
                result["reached"] = robot.status()
                session.preview = {
                    "candidate": preflight["candidate"],
                    "reviewed_route": preflight["reviewed_route"],
                    "source": "igris-core live trial",
                }
                capture_stop = threading.Event()
                worker = threading.Thread(
                    target=_capture_worker,
                    kwargs={
                        "session": session,
                        "feed_dir": args.feed_dir,
                        "count": args.capture_count,
                        "deadline_s": args.capture_window_s,
                        "stop": capture_stop,
                        "result": capture_result,
                    },
                    daemon=True,
                )
                worker.start()
                try:
                    motion.wait(args.capture_window_s)
                except BaseException:
                    capture_stop.set()
                    worker.join(timeout=2.0)
                    raise
                worker.join(timeout=2.0)
                if worker.is_alive():
                    capture_stop.set()
                    worker.join(timeout=2.0)
                    raise RuntimeError("capture worker did not stop")
                if capture_result.get("error"):
                    raise RuntimeError(capture_result["error"])
                result["trace"] = motion.trace
        except BaseException as exc:
            result["capture"] = capture_result
            if "motion" in locals():
                result["trace"] = motion.trace
            result["error"] = f"{type(exc).__name__}: {exc}"
            try:
                result["after_hold"] = robot.status()
            except BaseException as status_exc:
                result["after_hold_error"] = f"{type(status_exc).__name__}: {status_exc}"
            _write_json(output / "manifest.json", result)
            raise
        result["after_hold"] = robot.status()
    result["capture"] = capture_result
    result["valid_for_calibration"] = False
    result["limitations"] = [
        "Host receive pairing is not exposure synchronization",
        "The physical wrist-to-board transform is not independently measured",
        "Command delivery and board detection are not hand-eye calibration acceptance",
    ]
    _write_json(output / "manifest.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pose", default="left_info_05")
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--feed-dir", type=Path)
    parser.add_argument("--camera-calibration", type=Path, default=DEFAULT_CALIBRATION)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--capture-count", type=int, default=3)
    parser.add_argument("--settle-s", type=float, default=2.0)
    parser.add_argument("--capture-window-s", type=float, default=10.0)
    parser.add_argument("--execute-authorized", action="store_true")
    parser.add_argument("--physical-ready", action="store_true")
    args = parser.parse_args()

    _, preflight = load_pose(args.plan, args.pose)
    require_live_flags(args, preflight)
    if not args.execute_authorized:
        print(json.dumps({
            "mode": "PLAN_ONLY",
            "hardware_commands_sent": 0,
            "next_live_candidate": preflight,
        }, indent=2, ensure_ascii=False, allow_nan=False))
        return 0
    if args.capture_count < 1 or not 1.0 <= args.capture_window_s <= 30.0:
        raise ValueError("capture-count must be positive and capture-window-s must be 1..30 s")
    if not 0.8 <= args.settle_s <= 10.0:
        raise ValueError("settle-s must be 0.8..10 s")
    output = args.output or ROOT / "artifacts" / "igris_core_calibration" / time.strftime("trial_%Y%m%d_%H%M%S")
    output.mkdir(parents=True, exist_ok=False)
    result = run_live(args, preflight, output)
    print(json.dumps({
        "status": "CAPTURED",
        "candidate": preflight["candidate"],
        "captures": result["capture"]["captures"],
        "after_hold": result["after_hold"]["mode"],
        "manifest": str((output / "manifest.json").resolve()),
        "valid_for_calibration": False,
    }, indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
