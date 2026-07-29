#!/usr/bin/env python3
"""Replay test with experimental Pinocchio gravity feedforward in MIT mode.

Start gently:
  python -m rcv_yor.piper_teleop.scripts.fk_teleop_test_replay_gravity \
    --side left --gravity-scale 0.1 --torque-limit 1.0
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime
from pathlib import Path
import sys

import numpy as np

from rcv_yor.piper_teleop.arm import PiperArm
from rcv_yor.piper_teleop.config import ARMS, WHOLEBODY_NO_GRIPPER_URDF, WHOLEBODY_URDF
from rcv_yor.piper_teleop.scripts.fk_teleop_test_replay import (
    DEFAULT_TEST_POSE,
    TeeLog,
    fmt_vec,
    make_log_path,
    parse_scalar_or_six,
    parse_target,
    print_state,
    replay_test,
)
from rcv_yor.piper_teleop.scripts.safety import home_hold_then_disable


def firmware_scale_from_mode(mode: str) -> np.ndarray:
    if mode == "legacy":
        return np.asarray([0.25, 0.25, 0.25, 1.0, 1.0, 1.0], dtype=float)
    if mode == "none":
        return np.ones(6, dtype=float)
    raise ValueError(f"unknown firmware scale mode: {mode}")


class GravityPiperArm(PiperArm):
    def __init__(
        self,
        cfg,
        side: str,
        urdf_path: Path,
        gravity_scale: float,
        gravity_sign: float,
        firmware_torque_scale: np.ndarray,
        torque_limit: float,
    ):
        super().__init__(cfg)
        try:
            import pinocchio as pin
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "Pinocchio is not installed. Install it first, e.g. `pip install pin`."
            ) from exc

        self.pin = pin
        self.pin_model = pin.buildModelFromUrdf(str(urdf_path))
        self.pin_model.gravity.linear = np.asarray([0.0, 0.0, -9.81])
        self.pin_data = self.pin_model.createData()
        self.q_full = pin.neutral(self.pin_model)

        self.gravity_scale = float(gravity_scale)
        self.gravity_sign = float(gravity_sign)
        self.firmware_torque_scale = np.asarray(firmware_torque_scale, dtype=float)
        self.torque_limit = float(torque_limit)

        joint_names = [f"{side}_joint{i}" for i in range(1, 7)]
        self.q_indices = []
        self.v_indices = []
        for name in joint_names:
            jid = self.pin_model.getJointId(name)
            if jid >= self.pin_model.njoints:
                raise RuntimeError(f"joint {name!r} not found in {urdf_path}")
            self.q_indices.append(self.pin_model.joints[jid].idx_q)
            self.v_indices.append(self.pin_model.joints[jid].idx_v)

        self._gravity_count = 0
        self._gravity_clip_count = 0
        self._gravity_max_abs_raw = np.zeros(6)
        self._gravity_max_abs_sent = np.zeros(6)
        self._last_tau_raw = np.zeros(6)
        self._last_tau_sent = np.zeros(6)

    def _set_arm_q_in_full(self, q_arm: np.ndarray) -> None:
        for idx, value in zip(self.q_indices, q_arm):
            self.q_full[idx] = float(value)

    def compute_gravity_torque(self, q_arm) -> np.ndarray:
        q_arm = np.asarray(q_arm, dtype=float)
        self._set_arm_q_in_full(q_arm)
        tau_full = self.pin.computeGeneralizedGravity(
            self.pin_model,
            self.pin_data,
            self.q_full,
        )
        return np.asarray([tau_full[i] for i in self.v_indices], dtype=float)

    def scaled_gravity_torque(self, q_arm) -> tuple[np.ndarray, np.ndarray]:
        tau_raw = self.compute_gravity_torque(q_arm)
        tau_sent = (
            self.gravity_sign
            * self.gravity_scale
            * self.firmware_torque_scale
            * tau_raw
        )
        tau_clipped = np.clip(tau_sent, -self.torque_limit, self.torque_limit)
        return tau_raw, tau_clipped

    def _send_mit(self, q, dq_des=None) -> None:
        q_cmd = np.asarray(q, dtype=float)
        if dq_des is None:
            v_cmd = np.zeros_like(q_cmd)
        else:
            v_cmd = np.asarray(dq_des, dtype=float)
        q_feedback = self.get_joint_angles()
        q_for_gravity = q_feedback if q_feedback is not None else q_cmd
        tau_raw, tau_sent = self.scaled_gravity_torque(q_for_gravity)

        clipped = np.abs(tau_sent) >= self.torque_limit - 1e-9
        self._gravity_count += 1
        self._gravity_clip_count += int(np.any(clipped))
        self._gravity_max_abs_raw = np.maximum(self._gravity_max_abs_raw, np.abs(tau_raw))
        self._gravity_max_abs_sent = np.maximum(self._gravity_max_abs_sent, np.abs(tau_sent))
        self._last_tau_raw = tau_raw
        self._last_tau_sent = tau_sent

        for i in range(1, self.robot.joint_nums + 1):
            self.robot.move_mit(
                i,
                p_des=float(q_cmd[i - 1]),
                v_des=float(v_cmd[i - 1]),
                kp=float(self.cfg.mit_kp[i - 1]),
                kd=float(self.cfg.mit_kd[i - 1]),
                t_ff=float(tau_sent[i - 1]),
            )

    def print_gravity_snapshot(self, label: str, q_arm) -> None:
        tau_raw, tau_sent = self.scaled_gravity_torque(q_arm)
        print(f"{label} tau_raw(Nm):  {fmt_vec(tau_raw, 4)}")
        print(f"{label} tau_sent(Nm): {fmt_vec(tau_sent, 4)}")

    def print_gravity_summary(self) -> None:
        print("\ngravity feedforward summary")
        print(f"  samples: {self._gravity_count}")
        print(f"  clipped_samples: {self._gravity_clip_count}")
        print(f"  last_tau_raw(Nm):      {fmt_vec(self._last_tau_raw, 4)}")
        print(f"  last_tau_sent(Nm):     {fmt_vec(self._last_tau_sent, 4)}")
        print(f"  max_abs_tau_raw(Nm):   {fmt_vec(self._gravity_max_abs_raw, 4)}")
        print(f"  max_abs_tau_sent(Nm):  {fmt_vec(self._gravity_max_abs_sent, 4)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", choices=["left", "right"], default="left")
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--home-settle", type=float, default=5.0)
    parser.add_argument("--settle", type=float, default=5.0)
    parser.add_argument("--target", type=parse_target, default=DEFAULT_TEST_POSE)
    parser.add_argument("--mit-kp", type=parse_scalar_or_six)
    parser.add_argument("--mit-kd", type=parse_scalar_or_six)
    parser.add_argument("--stream-vel", type=float)
    parser.add_argument("--stream-hz", type=float,
                        help="MIT command streaming rate in Hz")
    parser.add_argument("--gravity-scale", type=float, default=0.1)
    parser.add_argument("--gravity-sign", type=float, choices=[-1.0, 1.0], default=1.0)
    parser.add_argument("--firmware-scale", choices=["legacy", "none"], default="legacy")
    parser.add_argument("--firmware-torque-scale", type=parse_scalar_or_six,
                        help="override firmware torque scaling, one scalar or six values")
    parser.add_argument("--torque-limit", type=float, default=1.0,
                        help="absolute t_ff clamp in Nm after all scaling")
    parser.add_argument("--urdf", type=Path, default=WHOLEBODY_URDF)
    parser.add_argument("--no-gripper-urdf", action="store_true",
                        help="use assets/rcv_yor/rcv_yor_no_gripper.urdf")
    parser.add_argument("--log-dir", default="logs/fk_teleop_test_replay_gravity")
    parser.add_argument("--log-file", default=None)
    parser.add_argument("--no-home-on-exit", action="store_true")
    parser.add_argument("--no-disable-prompt", action="store_true")
    args = parser.parse_args()

    if args.trials <= 0:
        parser.error("--trials must be > 0")
    if args.home_settle < 0 or args.settle < 0:
        parser.error("settle times must be >= 0")
    if args.stream_vel is not None and args.stream_vel <= 0:
        parser.error("--stream-vel must be > 0")
    if args.stream_hz is not None and args.stream_hz <= 0:
        parser.error("--stream-hz must be > 0")
    if args.gravity_scale < 0:
        parser.error("--gravity-scale must be >= 0")
    if args.torque_limit <= 0:
        parser.error("--torque-limit must be > 0")
    if args.no_gripper_urdf:
        args.urdf = WHOLEBODY_NO_GRIPPER_URDF

    log_path = make_log_path(args.side, args.log_dir, args.log_file)
    tee = TeeLog(log_path)
    old_stdout = sys.stdout
    sys.stdout = tee

    connected = False
    enabled = False
    try:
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

        firmware_torque_scale = (
            np.asarray(args.firmware_torque_scale, dtype=float)
            if args.firmware_torque_scale is not None
            else firmware_scale_from_mode(args.firmware_scale)
        )

        arm = GravityPiperArm(
            cfg,
            side=args.side,
            urdf_path=args.urdf,
            gravity_scale=args.gravity_scale,
            gravity_sign=args.gravity_sign,
            firmware_torque_scale=firmware_torque_scale,
            torque_limit=args.torque_limit,
        )

        target = np.asarray(args.target, dtype=float)
        print(f"log file: {log_path}")
        print(f"started_at: {datetime.now().isoformat(timespec='seconds')}")
        print(f"urdf: {args.urdf}")
        print(f"mit_kp: {fmt_vec(np.asarray(cfg.mit_kp), 3)}")
        print(f"mit_kd: {fmt_vec(np.asarray(cfg.mit_kd), 3)}")
        print(f"stream_vel: {cfg.stream_vel:.3f} rad/s")
        print(f"stream_hz: {cfg.stream_hz:.1f} Hz")
        print(f"gravity_scale: {args.gravity_scale:.3f}")
        print(f"gravity_sign: {args.gravity_sign:+.1f}")
        print(f"firmware_torque_scale: {fmt_vec(firmware_torque_scale, 3)}")
        print(f"torque_limit: {args.torque_limit:.3f} Nm")
        arm.print_gravity_snapshot("target", target)

        arm.connect()
        connected = True
        print_state(arm)
        q_now = arm.get_joint_angles()
        if q_now is not None:
            arm.print_gravity_snapshot("current", q_now)

        print("WARNING: about to enable (torque ON) with experimental gravity t_ff.")
        print("         Start with low --gravity-scale and keep e-stop ready.")
        try:
            input("Press Enter to enable, or Ctrl-C to abort... ")
        except KeyboardInterrupt:
            print("\naborted before enable")
            return

        if not arm.enable():
            raise RuntimeError(f"[{arm.name}] enable() timed out")
        enabled = True
        print("enabled; starting gravity replay test.")
        replay_test(arm, target, args.trials, args.home_settle, args.settle)
        arm.print_gravity_summary()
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
