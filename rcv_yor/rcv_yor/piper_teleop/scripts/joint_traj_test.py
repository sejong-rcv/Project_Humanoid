#!/usr/bin/env python3
"""FK planning test: stream a joint-space trajectory, log tracking error.

Generates a safe min-jerk out-and-back relative to each arm's current pose
(q0 -> q0+delta -> q0), streams it via move_j at a fixed rate, and logs
commanded vs measured joint angles to report tracking error. Bimanual.

It can also replay a freedrive JSON recorded by freedrive_get_traj.py using
the MIT + Pinocchio gravity feedforward controller:

  python -m rcv_yor.piper_teleop.scripts.joint_traj_test \
      --traj-json rcv_yor/piper_teleop/logs/freedrive_traj/freedrive_left_20260619_172045.json \
      --side left --stream-hz 30 --plot

  python -m rcv_yor.piper_teleop.scripts.joint_traj_test --side both \
      --joints 6 --amp 0.2 --seg-duration 2.0 --rate 100 --plot

Safety: keep --amp small; joint limits stay enabled. Run reset_arms.py first.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import time
from pathlib import Path

import numpy as np

from rcv_yor.piper_teleop import trajectory
from rcv_yor.piper_teleop.arm import PiperArm
from rcv_yor.piper_teleop.config import ARMS, WHOLEBODY_NO_GRIPPER_URDF, WHOLEBODY_URDF
from rcv_yor.piper_teleop.scripts.fk_teleop_test_replay import (
    fmt_vec,
    parse_scalar_or_six,
)
from rcv_yor.piper_teleop.scripts.fk_teleop_test_replay_gravity import (
    GravityPiperArm,
    firmware_scale_from_mode,
)
from rcv_yor.piper_teleop.scripts.safety import home_hold_then_disable


def build_traj(arm: PiperArm, joints_1based, amp, seg, rate, cycles):
    q0 = arm.get_joint_angles()
    if q0 is None:
        raise RuntimeError(f"[{arm.name}] no joint feedback")
    delta = np.zeros(6)
    for j in joints_1based:
        delta[j - 1] = amp
    return trajectory.out_and_back(q0, delta, seg, rate, cycles)


def load_freedrive_json(path: Path) -> tuple[str | None, float | None, np.ndarray, np.ndarray]:
    data = json.loads(path.read_text(encoding="utf-8"))
    samples = data.get("samples", [])
    rows = [
        (float(s["t"]), np.asarray(s["q_rad"], dtype=float))
        for s in samples
        if s.get("valid")
        and s.get("q_rad") is not None
        and len(s["q_rad"]) == 6
        and all(v is not None for v in s["q_rad"])
    ]
    if len(rows) < 2:
        raise ValueError(f"{path} has fewer than 2 valid q_rad samples")
    t = np.asarray([r[0] for r in rows], dtype=float)
    q = np.asarray([r[1] for r in rows], dtype=float)
    t = t - t[0]
    return data.get("side"), data.get("hz"), t, q


def resample_traj(t_src: np.ndarray, q_src: np.ndarray, rate: float) -> tuple[np.ndarray, np.ndarray]:
    if rate <= 0:
        raise ValueError("rate must be > 0")
    duration = float(t_src[-1])
    n = max(int(round(duration * rate)), 1)
    t = np.arange(n + 1, dtype=float) / rate
    t[-1] = duration
    q = np.column_stack([np.interp(t, t_src, q_src[:, j]) for j in range(q_src.shape[1])])
    return t, q


def prepend_approach(
    q_now: np.ndarray,
    t_traj: np.ndarray,
    q_traj: np.ndarray,
    duration: float,
    rate: float,
) -> tuple[np.ndarray, np.ndarray]:
    if duration <= 0:
        return t_traj, q_traj
    t_app, q_app = trajectory.segment(q_now, q_traj[0], duration, rate)
    t = np.concatenate(([0.0], t_app, t_app[-1] + t_traj[1:]))
    q = np.concatenate((q_now[None, :], q_app, q_traj[1:]))
    return t, q


def command_velocity(t: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Numerical dq_cmd for MIT v_des feedforward."""
    if len(q) < 2:
        return np.zeros_like(q)
    edge_order = 2 if len(q) >= 3 else 1
    dq = np.gradient(q, t, axis=0, edge_order=edge_order)
    return np.nan_to_num(dq, nan=0.0, posinf=0.0, neginf=0.0)


def scaled_command_velocity(
    t: np.ndarray,
    q: np.ndarray,
    scale: float,
    limit: float | None,
) -> np.ndarray:
    dq = command_velocity(t, q) * float(scale)
    if limit is not None:
        dq = np.clip(dq, -float(limit), float(limit))
    return dq


def report(name, t, cmd, meas) -> None:
    err_rad = meas - cmd
    err = np.rad2deg(err_rad)  # [N, 6]
    rms = np.sqrt(np.nanmean(err**2, axis=0))
    mx = np.nanmax(np.abs(err), axis=0)
    rms_rad = np.sqrt(np.nanmean(err_rad**2, axis=0))
    mx_rad = np.nanmax(np.abs(err_rad), axis=0)
    print(f"\n[{name}] tracking error over {len(t)} samples ({t[-1]:.2f}s)")
    print(f"  RMS per joint (rad): {np.round(rms_rad, 5).tolist()}")
    print(f"  MAX per joint (rad): {np.round(mx_rad, 5).tolist()}")
    print(f"  RMS per joint (deg): {np.round(rms, 3).tolist()}")
    print(f"  MAX per joint (deg): {np.round(mx, 3).tolist()}")


def save_plot(out_dir: Path, name, t, cmd, meas, joints_1based) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(joints_1based), 1, figsize=(9, 2.5 * len(joints_1based)),
                             squeeze=False)
    for ax, j in zip(axes[:, 0], joints_1based):
        ax.plot(t, np.rad2deg(cmd[:, j - 1]), label="cmd")
        ax.plot(t, np.rad2deg(meas[:, j - 1]), label="meas", ls="--")
        ax.set_ylabel(f"j{j} (deg)")
        ax.legend(loc="best")
    axes[-1, 0].set_xlabel("t (s)")
    fig.suptitle(f"{name} joint trajectory tracking")
    out = out_dir / f"joint_traj_{name}.png"
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"  plot -> {out}")


def make_arm(
    side: str,
    cfg,
    use_gravity: bool,
    urdf_path: Path,
    gravity_scale: float,
    gravity_sign: float,
    firmware_torque_scale: np.ndarray,
    torque_limit: float,
) -> PiperArm:
    if not use_gravity:
        return PiperArm(cfg)
    return GravityPiperArm(
        cfg,
        side=side,
        urdf_path=urdf_path,
        gravity_scale=gravity_scale,
        gravity_sign=gravity_sign,
        firmware_torque_scale=firmware_torque_scale,
        torque_limit=torque_limit,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", choices=["left", "right", "both"], default="both")
    parser.add_argument("--traj-json", type=Path,
                        help="freedrive_get_traj.py JSON to replay in joint space")
    parser.add_argument("--joints", default="6",
                        help="comma-separated 1-based joints to perturb, e.g. '2,4,6'")
    parser.add_argument("--amp", type=float, default=0.2, help="perturbation (rad)")
    parser.add_argument("--seg-duration", type=float, default=2.0, help="per-segment (s)")
    parser.add_argument("--rate", type=float, default=None,
                        help="target update rate (Hz); JSON replay preserves recorded timing by default")
    parser.add_argument("--cycles", type=int, default=1)
    parser.add_argument("--approach-duration", type=float, default=3.0,
                        help="min-jerk glide from current q to JSON first q before replay")
    parser.add_argument("--stream-hz", type=float,
                        help="background MIT command streaming rate in Hz")
    parser.add_argument("--stream-vel", type=float,
                        help="target ramp speed limit in rad/s")
    parser.add_argument("--velocity-feedforward", action="store_true",
                        help="send scaled dq_cmd as MIT v_des")
    parser.add_argument("--no-velocity-feedforward", action="store_false",
                        dest="velocity_feedforward",
                        help="send MIT v_des=0")
    parser.add_argument("--velocity-ff-scale", type=float, default=0.2,
                        help="scale applied to numerical dq_cmd before v_des")
    parser.add_argument("--velocity-ff-limit", type=float, default=0.6,
                        help="absolute clamp for MIT v_des in rad/s; <=0 disables clamp")
    parser.add_argument("--mit-kp", type=parse_scalar_or_six,
                        help="MIT kp, one scalar or six joint values")
    parser.add_argument("--mit-kd", type=parse_scalar_or_six,
                        help="MIT kd, one scalar or six joint values")
    parser.add_argument("--gravity", action="store_true",
                        help="use Pinocchio gravity feedforward; implied by --traj-json")
    parser.add_argument("--gravity-scale", type=float, default=1.0)
    parser.add_argument("--gravity-sign", type=float, choices=[-1.0, 1.0], default=1.0)
    parser.add_argument("--firmware-scale", choices=["legacy", "none"], default="none")
    parser.add_argument("--firmware-torque-scale", type=parse_scalar_or_six,
                        help="override firmware torque scaling, one scalar or six values")
    parser.add_argument("--torque-limit", type=float, default=9.0,
                        help="absolute t_ff clamp in Nm after all scaling")
    parser.add_argument("--urdf", type=Path, default=WHOLEBODY_URDF)
    parser.add_argument("--no-gripper-urdf", action="store_true", default=True,
                        help="use assets/rcv_yor/rcv_yor_no_gripper.urdf (default)")
    parser.add_argument("--with-gripper-urdf", action="store_true",
                        help="use assets/rcv_yor/rcv_yor.urdf instead")
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--out", default="logs", help="output dir for npz/png")
    parser.add_argument("--home-settle", type=float, default=3.0,
                        help="settle time after returning home before disable (s)")
    parser.add_argument("--no-home-on-exit", action="store_true",
                        help="do not return to home before waiting to disable")
    parser.add_argument("--no-disable-prompt", action="store_true",
                        help="disable immediately at exit instead of waiting for Enter")
    args = parser.parse_args()

    if args.rate is not None and args.rate <= 0:
        parser.error("--rate must be > 0")
    if args.approach_duration < 0:
        parser.error("--approach-duration must be >= 0")
    if args.stream_hz is not None and args.stream_hz <= 0:
        parser.error("--stream-hz must be > 0")
    if args.stream_vel is not None and args.stream_vel <= 0:
        parser.error("--stream-vel must be > 0")
    if args.velocity_ff_scale < 0:
        parser.error("--velocity-ff-scale must be >= 0")
    if args.gravity_scale < 0:
        parser.error("--gravity-scale must be >= 0")
    if args.torque_limit <= 0:
        parser.error("--torque-limit must be > 0")
    if args.traj_json is not None and args.side == "both":
        parser.error("--traj-json supports one arm at a time; use --side left/right")
    if args.with_gripper_urdf:
        args.no_gripper_urdf = False
    if args.no_gripper_urdf:
        args.urdf = WHOLEBODY_NO_GRIPPER_URDF

    joints_1based = [int(x) for x in args.joints.split(",") if x.strip()]
    if not joints_1based:
        parser.error("--joints must contain at least one joint")
    plot_joints_1based = list(range(1, 7)) if args.traj_json is not None else joints_1based
    sides = ["left", "right"] if args.side == "both" else [args.side]

    cfgs = {}
    for side in sides:
        cfg_updates = {}
        if args.mit_kp is not None:
            cfg_updates["mit_kp"] = args.mit_kp
        if args.mit_kd is not None:
            cfg_updates["mit_kd"] = args.mit_kd
        if args.stream_vel is not None:
            cfg_updates["stream_vel"] = args.stream_vel
        if args.stream_hz is not None:
            cfg_updates["stream_hz"] = args.stream_hz
        cfgs[side] = replace(ARMS[side], **cfg_updates) if cfg_updates else ARMS[side]

    use_gravity = args.gravity or args.traj_json is not None
    firmware_torque_scale = (
        np.asarray(args.firmware_torque_scale, dtype=float)
        if args.firmware_torque_scale is not None
        else firmware_scale_from_mode(args.firmware_scale)
    )
    arms = [
        make_arm(
            side=s,
            cfg=cfgs[s],
            use_gravity=use_gravity,
            urdf_path=args.urdf,
            gravity_scale=args.gravity_scale,
            gravity_sign=args.gravity_sign,
            firmware_torque_scale=firmware_torque_scale,
            torque_limit=args.torque_limit,
        )
        for s in sides
    ]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    json_traj = None
    json_side = None
    json_hz = None
    if args.traj_json is not None:
        json_side, json_hz, json_t, json_q = load_freedrive_json(args.traj_json)
        if json_side is not None and json_side != args.side:
            parser.error(f"--traj-json side={json_side!r} does not match --side {args.side!r}")
        if args.rate is not None:
            json_t, json_q = resample_traj(json_t, json_q, args.rate)
        json_traj = (json_t, json_q)

    print(f"side={args.side} use_gravity={use_gravity}")
    if use_gravity:
        print(f"urdf: {args.urdf}")
        print(f"gravity_scale: {args.gravity_scale:.3f}")
        print(f"gravity_sign: {args.gravity_sign:+.1f}")
        print(f"firmware_torque_scale: {fmt_vec(firmware_torque_scale, 3)}")
        print(f"torque_limit: {args.torque_limit:.3f} Nm")
    if args.traj_json is not None:
        print(f"traj_json: {args.traj_json}")
        print(f"json_side={json_side} json_hz={json_hz} replay_samples={len(json_traj[0])}")
    vel_ff_limit = None if args.velocity_ff_limit <= 0 else args.velocity_ff_limit
    print(f"velocity_feedforward={args.velocity_feedforward}")
    print(f"velocity_ff_scale={args.velocity_ff_scale:.3f} velocity_ff_limit={vel_ff_limit}")

    for arm in arms:
        arm.connect()
    print("WARNING: about to enable (torque ON). Arms will HOLD current pose,")
    print("         then run a joint-space trajectory. Keep e-stop ready.")
    if args.traj_json is not None:
        print("         JSON replay will glide to the first sample before playback.")
    try:
        input("Press Enter to enable, or Ctrl-C to abort... ")
    except KeyboardInterrupt:
        print("\naborted before enable")
        for arm in arms:
            arm.disconnect()
        return
    enabled_arms: list[PiperArm] = []
    logs = {a.name: {"t": [], "cmd": [], "meas": []} for a in arms}
    try:
        for arm in arms:
            if not arm.enable():
                raise RuntimeError(f"[{arm.name}] enable() timed out")
            enabled_arms.append(arm)

        if json_traj is not None:
            trajs = {}
            for arm in arms:
                q_now = arm.get_joint_angles()
                if q_now is None:
                    raise RuntimeError(f"[{arm.name}] no joint feedback")
                replay_rate = args.rate or float(json_hz or 30.0)
                t_traj, q_traj = prepend_approach(
                    q_now,
                    json_traj[0],
                    json_traj[1],
                    args.approach_duration,
                    replay_rate,
                )
                dq_traj = scaled_command_velocity(
                    t_traj,
                    q_traj,
                    args.velocity_ff_scale,
                    vel_ff_limit,
                )
                trajs[arm.name] = (t_traj, q_traj, dq_traj)
        else:
            rate = args.rate or 100.0
            trajs = {}
            for arm in arms:
                t_traj, q_traj = build_traj(
                    arm,
                    joints_1based,
                    args.amp,
                    args.seg_duration,
                    rate,
                    args.cycles,
                )
                dq_traj = scaled_command_velocity(
                    t_traj,
                    q_traj,
                    args.velocity_ff_scale,
                    vel_ff_limit,
                )
                trajs[arm.name] = (t_traj, q_traj, dq_traj)
        n = len(next(iter(trajs.values()))[0])

        t0 = time.perf_counter()
        for i in range(n):
            for arm in arms:
                dq_des = trajs[arm.name][2][i] if args.velocity_feedforward else None
                arm.set_target(trajs[arm.name][1][i], dq_des)  # stream thread sends it
            now = time.perf_counter() - t0
            for arm in arms:
                qm = arm.get_joint_angles()
                logs[arm.name]["t"].append(now)
                logs[arm.name]["cmd"].append(trajs[arm.name][1][i])
                logs[arm.name]["meas"].append(qm if qm is not None else np.full(6, np.nan))
            if i + 1 < n:
                sleep = trajs[arms[0].name][0][i + 1] - (time.perf_counter() - t0)
                if sleep > 0:
                    time.sleep(sleep)
    finally:
        if enabled_arms:
            home_hold_then_disable(
                enabled_arms,
                home_settle_s=args.home_settle,
                home_on_exit=not args.no_home_on_exit,
                disable_prompt=not args.no_disable_prompt,
            )
        for arm in arms:
            arm.disconnect()
        print("stopped")

    for arm in arms:
        t = np.asarray(logs[arm.name]["t"])
        cmd = np.asarray(logs[arm.name]["cmd"])
        meas = np.asarray(logs[arm.name]["meas"])
        report(arm.name, t, cmd, meas)
        np.savez(out_dir / f"joint_traj_{arm.name}.npz", t=t, cmd=cmd, meas=meas,
                 dq_cmd=trajs[arm.name][2],
                 velocity_feedforward=args.velocity_feedforward,
                 velocity_ff_scale=args.velocity_ff_scale,
                 velocity_ff_limit=-1.0 if vel_ff_limit is None else vel_ff_limit,
                 joints=np.array(plot_joints_1based), traj_json=str(args.traj_json or ""))
        if args.plot:
            save_plot(out_dir, arm.name, t, cmd, meas, plot_joints_1based)
    if use_gravity:
        for arm in arms:
            if isinstance(arm, GravityPiperArm):
                arm.print_gravity_summary()


if __name__ == "__main__":
    main()
