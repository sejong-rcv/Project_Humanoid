#!/usr/bin/env python3
"""Replay home -> test target cycles and report qpose repeatability error.

Example:
  python -m rcv_yor.piper_teleop.scripts.fk_teleop_test_replay --side left

The default 3s settle times leave room for the streamed target ramp to arrive
before measuring or starting the next cycle.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime
from pathlib import Path
import sys
import time

import numpy as np

from rcv_yor.piper_teleop.arm import PiperArm
from rcv_yor.piper_teleop.config import ARMS
from rcv_yor.piper_teleop.scripts.safety import home_hold_then_disable


DEFAULT_TEST_POSE = np.asarray(
    # [-0.922, 2.146, -2.799, -0.366, 0.135, 0.027],
    # [-0.962, 2.166, -2.799, -0.366, 0.135, 0.027], # 앞손 내지른 포즈
    [0.017, 0.746, -2.679, -0.021, -0.066, 0.027], # 팔벌려뛰기 포즈
    dtype=float,
)
JOINT_NAMES = ("j1", "j2", "j3", "j4", "j5", "j6")


class TeeLog:
    def __init__(self, path: Path):
        self.path = path
        self._stdout = sys.stdout
        self._file = path.open("w", encoding="utf-8")

    def write(self, text: str) -> int:
        self._stdout.write(text)
        return self._file.write(text)

    def flush(self) -> None:
        self._stdout.flush()
        self._file.flush()

    def close(self) -> None:
        self._file.close()


def make_log_path(side: str, log_dir: str, log_file: str | None) -> Path:
    if log_file is not None:
        path = Path(log_file)
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = Path(log_dir) / f"fk_teleop_test_replay_{side}_{stamp}.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def parse_target(text: str) -> np.ndarray:
    values = [float(x.strip()) for x in text.replace(",", " ").split()]
    if len(values) != 6:
        raise argparse.ArgumentTypeError("target must have exactly 6 joint values")
    return np.asarray(values, dtype=float)


def parse_scalar_or_six(text: str) -> tuple[float, ...]:
    values = [float(x.strip()) for x in text.replace(",", " ").split()]
    if len(values) == 1:
        values *= 6
    if len(values) != 6:
        raise argparse.ArgumentTypeError("value must be one scalar or exactly 6 values")
    return tuple(values)


def fmt_vec(values: np.ndarray, digits: int = 4) -> str:
    return "[" + ", ".join(f"{v:+.{digits}f}" for v in values) + "]"


def rpy_zyx_to_rot(rpy: np.ndarray) -> np.ndarray:
    roll, pitch, yaw = rpy
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


def orientation_error_rad(measured_pose: np.ndarray, target_pose: np.ndarray) -> float:
    if np.any(np.isnan(measured_pose)) or np.any(np.isnan(target_pose)):
        return np.nan
    r_measured = rpy_zyx_to_rot(measured_pose[3:])
    r_target = rpy_zyx_to_rot(target_pose[3:])
    r_err = r_target.T @ r_measured
    cos_angle = (np.trace(r_err) - 1.0) * 0.5
    return float(np.arccos(np.clip(cos_angle, -1.0, 1.0)))


def print_state(arm: PiperArm) -> None:
    q = arm.get_joint_angles()
    if q is None:
        print(f"[{arm.name}] no joint feedback")
        return
    print(f"[{arm.name}] current q(rad) = {fmt_vec(q, 4)}")
    print(f"[{arm.name}] current q(deg) = {fmt_vec(np.rad2deg(q), 2)}")


def print_error_table(
    errors: np.ndarray,
    ee_pos_errors_m: np.ndarray,
    ee_ori_errors_rad: np.ndarray,
) -> None:
    header = "trial " + " ".join(f"{name:>10}" for name in JOINT_NAMES)
    header += f" {'max_abs':>10} {'rms':>10} {'ee_mm':>10} {'ori_deg':>10}"
    print("\nerror table: q_measured - q_target (rad)")
    print(header)
    print("-" * len(header))
    for i, err in enumerate(errors, start=1):
        max_abs = np.nanmax(np.abs(err))
        rms = np.sqrt(np.nanmean(err**2))
        row = f"{i:>5} " + " ".join(f"{v:+10.5f}" for v in err)
        row += f" {max_abs:10.5f} {rms:10.5f}"
        row += f" {ee_pos_errors_m[i - 1] * 1000.0:10.3f}"
        row += f" {np.rad2deg(ee_ori_errors_rad[i - 1]):10.3f}"
        print(row)


def print_repeatability_table(
    repeat_errors: np.ndarray,
    repeat_ee_pos_errors_m: np.ndarray,
    repeat_ee_ori_errors_rad: np.ndarray,
) -> None:
    header = "trial " + " ".join(f"{name:>10}" for name in JOINT_NAMES)
    header += f" {'max_abs':>10} {'rms':>10} {'ee_mm':>10} {'ori_deg':>10}"
    print("\nrepeatability table: q_measured - mean(q_measured) (rad)")
    print(header)
    print("-" * len(header))
    for i, err in enumerate(repeat_errors, start=1):
        max_abs = np.nanmax(np.abs(err))
        rms = np.sqrt(np.nanmean(err**2))
        row = f"{i:>5} " + " ".join(f"{v:+10.5f}" for v in err)
        row += f" {max_abs:10.5f} {rms:10.5f}"
        row += f" {repeat_ee_pos_errors_m[i - 1] * 1000.0:10.3f}"
        row += f" {np.rad2deg(repeat_ee_ori_errors_rad[i - 1]):10.3f}"
        print(row)


def print_summary(
    target: np.ndarray,
    measured: np.ndarray,
    errors: np.ndarray,
    target_pose: np.ndarray,
    measured_poses: np.ndarray,
    ee_pos_errors_m: np.ndarray,
    ee_ori_errors_rad: np.ndarray,
) -> None:
    mean_q = np.nanmean(measured, axis=0)
    mean_err = np.nanmean(errors, axis=0)
    rms_err = np.sqrt(np.nanmean(errors**2, axis=0))
    max_abs_err = np.nanmax(np.abs(errors), axis=0)
    mean_pose = np.nanmean(measured_poses, axis=0)
    mean_xyz_err_m = mean_pose[:3] - target_pose[:3]
    mean_ee_pos_err_m = np.nanmean(ee_pos_errors_m)
    rms_ee_pos_err_m = np.sqrt(np.nanmean(ee_pos_errors_m**2))
    max_ee_pos_err_m = np.nanmax(ee_pos_errors_m)
    mean_rpy_err = mean_pose[3:] - target_pose[3:]
    mean_ee_ori_err_rad = np.nanmean(ee_ori_errors_rad)
    rms_ee_ori_err_rad = np.sqrt(np.nanmean(ee_ori_errors_rad**2))
    max_ee_ori_err_rad = np.nanmax(ee_ori_errors_rad)
    repeat_errors = measured - mean_q
    repeat_rms_err = np.sqrt(np.nanmean(repeat_errors**2, axis=0))
    repeat_max_abs_err = np.nanmax(np.abs(repeat_errors), axis=0)
    repeat_xyz_errors_m = measured_poses[:, :3] - mean_pose[:3]
    repeat_ee_pos_errors_m = np.linalg.norm(repeat_xyz_errors_m, axis=1)
    repeat_ee_ori_errors_rad = np.asarray(
        [orientation_error_rad(pose, mean_pose) for pose in measured_poses],
        dtype=float,
    )
    repeat_mean_ee_pos_err_m = np.nanmean(repeat_ee_pos_errors_m)
    repeat_rms_ee_pos_err_m = np.sqrt(np.nanmean(repeat_ee_pos_errors_m**2))
    repeat_max_ee_pos_err_m = np.nanmax(repeat_ee_pos_errors_m)
    repeat_mean_ee_ori_err_rad = np.nanmean(repeat_ee_ori_errors_rad)
    repeat_rms_ee_ori_err_rad = np.sqrt(np.nanmean(repeat_ee_ori_errors_rad**2))
    repeat_max_ee_ori_err_rad = np.nanmax(repeat_ee_ori_errors_rad)

    print("\nabsolute accuracy summary (target -> measured)")
    print(f"  target(rad)      {fmt_vec(target, 4)}")
    print(f"  mean_q(rad)      {fmt_vec(mean_q, 4)}")
    print(f"  mean_err(rad)    {fmt_vec(mean_err, 5)}")
    print(f"  rms_err(rad)     {fmt_vec(rms_err, 5)}")
    print(f"  max_abs_err(rad) {fmt_vec(max_abs_err, 5)}")
    print(f"  max_abs_err(deg) {fmt_vec(np.rad2deg(max_abs_err), 3)}")
    print(f"  target_xyz(m)    {fmt_vec(target_pose[:3], 4)}")
    print(f"  mean_xyz(m)      {fmt_vec(mean_pose[:3], 4)}")
    print(f"  mean_xyz_err(mm) {fmt_vec(mean_xyz_err_m * 1000.0, 3)}")
    print(f"  ee_pos_err(mm)   mean={mean_ee_pos_err_m * 1000.0:.3f} "
          f"rms={rms_ee_pos_err_m * 1000.0:.3f} "
          f"max={max_ee_pos_err_m * 1000.0:.3f}")
    print(f"  target_rpy(rad)  {fmt_vec(target_pose[3:], 4)}")
    print(f"  mean_rpy(rad)    {fmt_vec(mean_pose[3:], 4)}")
    print(f"  mean_rpy_err(deg){fmt_vec(np.rad2deg(mean_rpy_err), 3)}")
    print(f"  ee_ori_err(deg)  mean={np.rad2deg(mean_ee_ori_err_rad):.3f} "
          f"rms={np.rad2deg(rms_ee_ori_err_rad):.3f} "
          f"max={np.rad2deg(max_ee_ori_err_rad):.3f}")

    print("\nrepeatability summary (measured_i -> measured_mean)")
    print(f"  repeat_rms(rad)     {fmt_vec(repeat_rms_err, 5)}")
    print(f"  repeat_max_abs(rad) {fmt_vec(repeat_max_abs_err, 5)}")
    print(f"  repeat_max_abs(deg) {fmt_vec(np.rad2deg(repeat_max_abs_err), 3)}")
    print(f"  repeat_ee_pos(mm)   mean={repeat_mean_ee_pos_err_m * 1000.0:.3f} "
          f"rms={repeat_rms_ee_pos_err_m * 1000.0:.3f} "
          f"max={repeat_max_ee_pos_err_m * 1000.0:.3f}")
    print(f"  repeat_ee_ori(deg)  mean={np.rad2deg(repeat_mean_ee_ori_err_rad):.3f} "
          f"rms={np.rad2deg(repeat_rms_ee_ori_err_rad):.3f} "
          f"max={np.rad2deg(repeat_max_ee_ori_err_rad):.3f}")


def replay_test(
    arm: PiperArm,
    target: np.ndarray,
    trials: int,
    home_settle_s: float,
    settle_s: float,
) -> None:
    measured = []
    errors = []
    measured_poses = []
    ee_pos_errors_m = []
    ee_ori_errors_rad = []
    target_pose = arm.fk(target)

    print(f"\n[{arm.name}] replay repeatability test")
    print(f"  target(rad) = {fmt_vec(target, 4)}")
    print(f"  target_xyz(m) = {fmt_vec(target_pose[:3], 4)}")
    print(f"  target_rpy(rad) = {fmt_vec(target_pose[3:], 4)}")
    print(f"  cycle = reset_to_home -> target")
    print(f"  trials={trials} home_settle={home_settle_s:.2f}s target_settle={settle_s:.2f}s")
    
    arm.reset_to_home()
    for i in range(trials):
        time.sleep(home_settle_s)
        arm.set_target(target)
        time.sleep(settle_s)
        q = arm.get_joint_angles()
        if q is None:
            q = np.full(6, np.nan)
            pose = np.full(6, np.nan)
            ee_pos_err_m = np.nan
            ee_ori_err_rad = np.nan
            print(f"[{arm.name}] trial {i + 1:02d}: no joint feedback")
        else:
            err = q - target
            pose = arm.fk(q)
            ee_pos_err_m = float(np.linalg.norm(pose[:3] - target_pose[:3]))
            ee_ori_err_rad = orientation_error_rad(pose, target_pose)
            max_abs = np.nanmax(np.abs(err))
            rms = np.sqrt(np.nanmean(err**2))
            print(f"[{arm.name}] trial {i + 1:02d}/{trials}: "
                  f"max_abs={max_abs:.5f} rad rms={rms:.5f} rad "
                  f"ee={ee_pos_err_m * 1000.0:.3f} mm "
                  f"ori={np.rad2deg(ee_ori_err_rad):.3f} deg")
        measured.append(q)
        errors.append(q - target)
        measured_poses.append(pose)
        ee_pos_errors_m.append(ee_pos_err_m)
        ee_ori_errors_rad.append(ee_ori_err_rad)
        
        arm.reset_to_home()

    measured_arr = np.asarray(measured, dtype=float)
    errors_arr = np.asarray(errors, dtype=float)
    measured_poses_arr = np.asarray(measured_poses, dtype=float)
    ee_pos_errors_arr = np.asarray(ee_pos_errors_m, dtype=float)
    ee_ori_errors_arr = np.asarray(ee_ori_errors_rad, dtype=float)
    if np.all(np.isnan(measured_arr)):
        print(f"[{arm.name}] no valid feedback; cannot summarize")
        return

    print_error_table(errors_arr, ee_pos_errors_arr, ee_ori_errors_arr)
    mean_q = np.nanmean(measured_arr, axis=0)
    mean_pose = np.nanmean(measured_poses_arr, axis=0)
    repeat_errors_arr = measured_arr - mean_q
    repeat_ee_pos_errors_arr = np.linalg.norm(
        measured_poses_arr[:, :3] - mean_pose[:3],
        axis=1,
    )
    repeat_ee_ori_errors_arr = np.asarray(
        [orientation_error_rad(pose, mean_pose) for pose in measured_poses_arr],
        dtype=float,
    )
    print_repeatability_table(
        repeat_errors_arr,
        repeat_ee_pos_errors_arr,
        repeat_ee_ori_errors_arr,
    )
    print_summary(
        target,
        measured_arr,
        errors_arr,
        target_pose,
        measured_poses_arr,
        ee_pos_errors_arr,
        ee_ori_errors_arr,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", choices=["left", "right"], default="left")
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--home-settle", type=float, default=5.0,
                        help="settle time after reset_to_home (s)")
    parser.add_argument("--settle", type=float, default=5.0,
                        help="settle time after test target command (s)")
    parser.add_argument("--target", type=parse_target, default=DEFAULT_TEST_POSE,
                        help="six joint values in rad, comma or space separated")
    parser.add_argument("--mit-kp", type=parse_scalar_or_six,
                        help="MIT kp, one scalar or six joint values")
    parser.add_argument("--mit-kd", type=parse_scalar_or_six,
                        help="MIT kd, one scalar or six joint values")
    parser.add_argument("--stream-vel", type=float,
                        help="target ramp speed limit in rad/s")
    parser.add_argument("--stream-hz", type=float,
                        help="MIT command streaming rate in Hz")
    parser.add_argument("--log-dir", default="logs/fk_teleop_test_replay",
                        help="directory for timestamped log files")
    parser.add_argument("--log-file", default=None,
                        help="explicit log file path")
    parser.add_argument("--no-home-on-exit", action="store_true",
                        help="do not return to home before waiting to disable(종료 전에 홈으로 안가는 옵션임. 툭 떨어짐. 위험!!)")
    parser.add_argument("--no-disable-prompt", action="store_true",
                        help="disable immediately at exit instead of waiting for Enter()")
    args = parser.parse_args()
    if args.trials <= 0:
        parser.error("--trials must be > 0")
    if args.home_settle < 0:
        parser.error("--home-settle must be >= 0")
    if args.settle < 0:
        parser.error("--settle must be >= 0")
    if args.stream_vel is not None and args.stream_vel <= 0:
        parser.error("--stream-vel must be > 0")
    if args.stream_hz is not None and args.stream_hz <= 0:
        parser.error("--stream-hz must be > 0")

    log_path = make_log_path(args.side, args.log_dir, args.log_file)
    tee = TeeLog(log_path)
    old_stdout = sys.stdout
    sys.stdout = tee

    cfg_updates = {}
    if args.mit_kp is not None:
        cfg_updates["mit_kp"] = args.mit_kp
    if args.mit_kd is not None:
        cfg_updates["mit_kd"] = args.mit_kd
    if args.stream_vel is not None:
        cfg_updates["stream_vel"] = args.stream_vel
    if args.stream_hz is not None:
        cfg_updates["stream_hz"] = args.stream_hz
    cfg = replace(ARMS[args.side], **cfg_updates) if cfg_updates else ARMS[args.side]

    arm = PiperArm(cfg)
    connected = False
    enabled = False
    try:
        print(f"log file: {log_path}")
        print(f"started_at: {datetime.now().isoformat(timespec='seconds')}")
        print(f"mit_kp: {fmt_vec(np.asarray(cfg.mit_kp), 3)}")
        print(f"mit_kd: {fmt_vec(np.asarray(cfg.mit_kd), 3)}")
        print(f"stream_vel: {cfg.stream_vel:.3f} rad/s")
        print(f"stream_hz: {cfg.stream_hz:.1f} Hz")
        arm.connect()
        connected = True
        print_state(arm)
        print("WARNING: about to enable (torque ON). Arm will HOLD current pose,")
        print("         then replay the test target. Keep e-stop ready.")
        try:
            input("Press Enter to enable, or Ctrl-C to abort... ")
        except KeyboardInterrupt:
            print("\naborted before enable")
            return

        if not arm.enable():
            raise RuntimeError(f"[{arm.name}] enable() timed out")
        enabled = True
        print("enabled; starting replay test.")
        replay_test(
            arm,
            np.asarray(args.target, dtype=float),
            args.trials,
            args.home_settle,
            args.settle,
        )
    except KeyboardInterrupt:
        print("\naborted")
    finally:
        if enabled:
            home_hold_then_disable(
                [arm],
                home_settle_s=args.home_settle,
                home_on_exit=not args.no_home_on_exit,
                disable_prompt=not args.no_disable_prompt,
            )
            enabled = False
        if connected:
            arm.disconnect()
        if connected:
            print("stopped")
        print(f"log saved: {log_path}")
        sys.stdout = old_stdout
        tee.close()


if __name__ == "__main__":
    main()
