#!/usr/bin/env python3
"""Replay an end-effector trajectory through IK using MIT + gravity control.

The intended Phase 3 path is:
  freedrive/VR ee_pose trajectory -> IK -> joint target stream -> MIT+gravity.

The IK/FK frame is the Pinocchio whole-body URDF frame, not pyAgxArm's
standalone Piper FK. This keeps IK, gravity compensation, and the tilted Piper
base installation in one model.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import time
from pathlib import Path

import numpy as np

from rcv_yor.piper_teleop.arm import PiperArm
from rcv_yor.piper_teleop.config import ARMS, WHOLEBODY_NO_GRIPPER_URDF, WHOLEBODY_URDF
from rcv_yor.piper_teleop.pin_kinematics import PinocchioArmKinematics
from rcv_yor.piper_teleop.scripts.fk_teleop_test_replay import (
    fmt_vec,
    parse_scalar_or_six,
)
from rcv_yor.piper_teleop.scripts.fk_teleop_test_replay_gravity import (
    GravityPiperArm,
    firmware_scale_from_mode,
)
from rcv_yor.piper_teleop.scripts.joint_traj_test import (
    command_velocity,
    prepend_approach,
    report as report_joint,
    save_plot as save_joint_plot,
    scaled_command_velocity,
)
from rcv_yor.piper_teleop.scripts.safety import home_hold_then_disable


PIPER_LIMITS = np.asarray(
    [
        [-2.6180, +2.1680],
        [0.0000, +3.1400],
        [-2.9670, +0.0000],
        [-1.7450, +1.7450],
        [-1.2200, +1.2200],
        [-2.0944, +2.0944],
    ],
    dtype=float,
)


def wrap_pi(x: np.ndarray) -> np.ndarray:
    return (x + np.pi) % (2.0 * np.pi) - np.pi


def load_ee_json(path: Path) -> tuple[str | None, float | None, np.ndarray, np.ndarray | None, np.ndarray | None]:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for sample in data.get("samples", []):
        if not sample.get("valid"):
            continue
        q = sample.get("q_rad")
        q_arr = None
        if q is not None and len(q) == 6 and all(v is not None for v in q):
            q_arr = np.asarray(q, dtype=float)
        ee = sample.get("ee_pose")
        ee_arr = None
        if ee is not None and len(ee) == 6 and all(v is not None for v in ee):
            ee_arr = np.asarray(ee, dtype=float)
        if ee_arr is None and q_arr is None:
            continue
        rows.append((float(sample["t"]), ee_arr, q_arr))
    if len(rows) < 2:
        raise ValueError(f"{path} has fewer than 2 valid ee_pose/q_rad samples")

    t = np.asarray([r[0] for r in rows], dtype=float)
    ee_rows = [r[1] for r in rows]
    ee = None if any(p is None for p in ee_rows) else np.asarray(ee_rows, dtype=float)
    q_rows = [r[2] for r in rows]
    q_hint = None if any(q is None for q in q_rows) else np.asarray(q_rows, dtype=float)
    t = t - t[0]
    return data.get("side"), data.get("hz"), t, ee, q_hint


def resample_pose_traj(t_src: np.ndarray, pose_src: np.ndarray, rate: float) -> tuple[np.ndarray, np.ndarray]:
    duration = float(t_src[-1])
    n = max(int(round(duration * rate)), 1)
    t = np.arange(n + 1, dtype=float) / rate
    t[-1] = duration
    pos = np.column_stack([np.interp(t, t_src, pose_src[:, j]) for j in range(3)])
    rpy_src = np.unwrap(pose_src[:, 3:], axis=0)
    rpy = np.column_stack([np.interp(t, t_src, rpy_src[:, j]) for j in range(3)])
    return t, np.column_stack((pos, wrap_pi(rpy)))


def resample_joint_traj(t_src: np.ndarray, q_src: np.ndarray, rate: float) -> tuple[np.ndarray, np.ndarray]:
    duration = float(t_src[-1])
    n = max(int(round(duration * rate)), 1)
    t = np.arange(n + 1, dtype=float) / rate
    t[-1] = duration
    q = np.column_stack([np.interp(t, t_src, q_src[:, j]) for j in range(q_src.shape[1])])
    return t, q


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


def solve_ik_one(
    kin: PinocchioArmKinematics,
    target_pose: np.ndarray,
    seed_q: np.ndarray,
    *,
    pos_weight: float,
    ori_weight: float,
    damping: float,
    fd_eps: float,
    max_iters: int,
    max_step: float,
    pos_tol: float,
    ori_tol: float,
    use_limits: bool,
) -> tuple[np.ndarray, dict]:
    q = np.asarray(seed_q, dtype=float).copy()
    if use_limits:
        q = np.clip(q, PIPER_LIMITS[:, 0], PIPER_LIMITS[:, 1])

    last_pose = kin.pose(q)
    last_res = kin.residual(last_pose, target_pose, pos_weight, ori_weight)
    for it in range(max_iters):
        pos_err = float(np.linalg.norm(last_pose[:3] - target_pose[:3]))
        ori_err = kin.orientation_error_rad(last_pose, target_pose)
        if pos_err <= pos_tol and ori_err <= ori_tol:
            return q, {
                "success": True,
                "iters": it,
                "pos_err": pos_err,
                "ori_err": ori_err,
                "res_norm": float(np.linalg.norm(last_res)),
            }

        jac = np.zeros((6, 6), dtype=float)
        for j in range(6):
            qp = q.copy()
            qp[j] += fd_eps
            if use_limits:
                qp = np.clip(qp, PIPER_LIMITS[:, 0], PIPER_LIMITS[:, 1])
            rp = kin.residual(kin.pose(qp), target_pose, pos_weight, ori_weight)
            jac[:, j] = (rp - last_res) / fd_eps

        lhs = jac.T @ jac + (damping**2) * np.eye(6)
        rhs = -jac.T @ last_res
        try:
            dq = np.linalg.solve(lhs, rhs)
        except np.linalg.LinAlgError:
            dq = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
        dq = np.clip(dq, -max_step, max_step)
        q = q + dq
        if use_limits:
            q = np.clip(q, PIPER_LIMITS[:, 0], PIPER_LIMITS[:, 1])
        last_pose = kin.pose(q)
        last_res = kin.residual(last_pose, target_pose, pos_weight, ori_weight)

    return q, {
        "success": False,
        "iters": max_iters,
        "pos_err": float(np.linalg.norm(last_pose[:3] - target_pose[:3])),
        "ori_err": kin.orientation_error_rad(last_pose, target_pose),
        "res_norm": float(np.linalg.norm(last_res)),
    }


def solve_ik_traj(
    kin: PinocchioArmKinematics,
    ee_traj: np.ndarray,
    seed_q: np.ndarray,
    args: argparse.Namespace,
    q_hint: np.ndarray | None = None,
) -> tuple[np.ndarray, list[dict]]:
    q_out = []
    infos = []
    q_seed = np.asarray(seed_q, dtype=float)
    next_print = time.perf_counter()
    for i, pose in enumerate(ee_traj):
        if args.ik_seed_source == "json":
            if q_hint is None:
                raise ValueError("--ik-seed-source json requires q_rad in the trajectory JSON")
            q_seed = q_hint[i]
        elif args.ik_seed_source == "auto" and q_hint is not None:
            q_seed = q_hint[i]
        q, info = solve_ik_one(
            kin,
            pose,
            q_seed,
            pos_weight=args.ik_pos_weight,
            ori_weight=args.ik_ori_weight,
            damping=args.ik_damping,
            fd_eps=args.ik_fd_eps,
            max_iters=args.ik_max_iters,
            max_step=args.ik_max_step,
            pos_tol=args.ik_pos_tol,
            ori_tol=np.deg2rad(args.ik_ori_tol_deg),
            use_limits=not args.no_ik_limits,
        )
        info["i"] = i
        q_out.append(q)
        infos.append(info)
        if args.ik_seed_source in ("auto", "previous"):
            q_seed = q
        now = time.perf_counter()
        if now >= next_print:
            print(
                f"[ik] {i + 1:04d}/{len(ee_traj)} "
                f"pos={info['pos_err'] * 1000.0:.2f}mm "
                f"ori={np.rad2deg(info['ori_err']):.2f}deg "
                f"ok={info['success']}",
                flush=True,
            )
            next_print = now + 1.0
    return np.asarray(q_out, dtype=float), infos


def validate_plan(
    q_cmd: np.ndarray,
    t_cmd: np.ndarray,
    q_ik: np.ndarray,
    ik_infos: list[dict],
    q_hint: np.ndarray | None,
    stream_vel: float,
    args: argparse.Namespace,
) -> tuple[bool, list[str]]:
    issues: list[str] = []
    ik_failures = sum(1 for info in ik_infos if not info["success"])
    max_ik_pos = max(info["pos_err"] for info in ik_infos)
    max_ik_ori = max(info["ori_err"] for info in ik_infos)
    if ik_failures:
        issues.append(f"IK failures: {ik_failures}/{len(ik_infos)}")
    if max_ik_pos > args.max_ik_pos_err:
        issues.append(
            f"IK max position residual {max_ik_pos * 1000.0:.1f}mm "
            f"> {args.max_ik_pos_err * 1000.0:.1f}mm"
        )
    if max_ik_ori > np.deg2rad(args.max_ik_ori_err_deg):
        issues.append(
            f"IK max orientation residual {np.rad2deg(max_ik_ori):.1f}deg "
            f"> {args.max_ik_ori_err_deg:.1f}deg"
        )

    if q_hint is not None and len(q_hint) == len(q_ik):
        diff = q_ik - q_hint
        rms = np.sqrt(np.mean(diff**2, axis=0))
        max_abs = np.max(np.abs(diff), axis=0)
        if float(np.max(rms)) > args.max_ik_vs_recorded_rms:
            issues.append(
                "IK vs recorded q RMS too large: "
                f"{fmt_vec(rms, 5)} > {args.max_ik_vs_recorded_rms:.3f} rad"
            )
        if float(np.max(max_abs)) > args.max_ik_vs_recorded_abs:
            issues.append(
                "IK vs recorded q MAX too large: "
                f"{fmt_vec(max_abs, 5)} > {args.max_ik_vs_recorded_abs:.3f} rad"
            )

    if len(q_cmd) > 1:
        step = np.max(np.abs(np.diff(q_cmd, axis=0)), axis=0)
        dt = np.diff(t_cmd)
        valid_dt = np.where(dt > 1e-6, dt, np.nan)
        speed = np.nanmax(np.abs(np.diff(q_cmd, axis=0)) / valid_dt[:, None], axis=0)
        if float(np.nanmax(step)) > args.max_cmd_step:
            issues.append(
                f"command step too large: {fmt_vec(step, 5)} "
                f"> {args.max_cmd_step:.3f} rad"
            )
        if float(np.nanmax(speed)) > args.max_cmd_speed:
            issues.append(
                f"command speed too large: {fmt_vec(speed, 4)} "
                f"> {args.max_cmd_speed:.3f} rad/s"
            )
        if float(np.nanmax(speed)) > stream_vel + 1e-9 and not args.allow_slow_stream:
            issues.append(
                f"stream_vel {stream_vel:.3f} rad/s is slower than command speed "
                f"{fmt_vec(speed, 4)}; tracking will lag. Increase --stream-vel "
                "or pass --allow-slow-stream deliberately."
            )
    return not issues, issues


def report_ee(
    name: str,
    kin: PinocchioArmKinematics,
    t: np.ndarray,
    target_pose: np.ndarray,
    measured_pose: np.ndarray,
    ik_pose: np.ndarray,
) -> None:
    pos_err = np.linalg.norm(measured_pose[:, :3] - target_pose[:, :3], axis=1)
    ori_err = np.asarray(
        [kin.orientation_error_rad(m, target) for m, target in zip(measured_pose, target_pose)],
        dtype=float,
    )
    ik_pos_err = np.linalg.norm(ik_pose[:, :3] - target_pose[:, :3], axis=1)
    ik_ori_err = np.asarray(
        [kin.orientation_error_rad(p, target) for p, target in zip(ik_pose, target_pose)],
        dtype=float,
    )
    print(f"\n[{name}] ee tracking over {len(t)} samples ({t[-1]:.2f}s)")
    print(
        "  measured position error(mm): "
        f"mean={np.nanmean(pos_err) * 1000.0:.3f} "
        f"rms={np.sqrt(np.nanmean(pos_err**2)) * 1000.0:.3f} "
        f"max={np.nanmax(pos_err) * 1000.0:.3f}"
    )
    print(
        "  measured orientation error(deg): "
        f"mean={np.rad2deg(np.nanmean(ori_err)):.3f} "
        f"rms={np.rad2deg(np.sqrt(np.nanmean(ori_err**2))):.3f} "
        f"max={np.rad2deg(np.nanmax(ori_err)):.3f}"
    )
    print(
        "  IK residual position(mm): "
        f"mean={np.nanmean(ik_pos_err) * 1000.0:.3f} "
        f"max={np.nanmax(ik_pos_err) * 1000.0:.3f}"
    )
    print(
        "  IK residual orientation(deg): "
        f"mean={np.rad2deg(np.nanmean(ik_ori_err)):.3f} "
        f"max={np.rad2deg(np.nanmax(ik_ori_err)):.3f}"
    )


def save_ee_plot(out_dir: Path, name: str, t: np.ndarray, target_pose: np.ndarray, measured_pose: np.ndarray) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ["x", "y", "z", "roll", "pitch", "yaw"]
    fig, axes = plt.subplots(6, 1, figsize=(10, 13), squeeze=False)
    for i, ax in enumerate(axes[:, 0]):
        if i < 3:
            ax.plot(t, target_pose[:, i], label="target")
            ax.plot(t, measured_pose[:, i], label="measured", ls="--")
            ax.set_ylabel(f"{labels[i]} (m)")
        else:
            ax.plot(t, np.rad2deg(target_pose[:, i]), label="target")
            ax.plot(t, np.rad2deg(measured_pose[:, i]), label="measured", ls="--")
            ax.set_ylabel(f"{labels[i]} (deg)")
        ax.legend(loc="best")
    axes[-1, 0].set_xlabel("t (s)")
    fig.suptitle(f"{name} ee trajectory tracking")
    fig.tight_layout()
    out = out_dir / f"ee_traj_{name}.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"  ee plot -> {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", choices=["left", "right"], default="left")
    parser.add_argument("--traj-json", type=Path, required=True,
                        help="freedrive_get_traj.py JSON containing ee_pose")
    parser.add_argument("--rate", type=float,
                        help="target update rate (Hz); preserves recorded timing by default")
    parser.add_argument("--approach-duration", type=float, default=3.0)
    parser.add_argument("--stream-hz", type=float, default=30.0)
    parser.add_argument("--stream-vel", type=float)
    parser.add_argument("--velocity-feedforward", action="store_true",
                        help="send scaled dq_cmd as MIT v_des")
    parser.add_argument("--no-velocity-feedforward", action="store_false",
                        dest="velocity_feedforward",
                        help="send MIT v_des=0")
    parser.add_argument("--velocity-ff-scale", type=float, default=0.2,
                        help="scale applied to numerical dq_cmd before v_des")
    parser.add_argument("--velocity-ff-limit", type=float, default=0.6,
                        help="absolute clamp for MIT v_des in rad/s; <=0 disables clamp")
    parser.add_argument("--mit-kp", type=parse_scalar_or_six)
    parser.add_argument("--mit-kd", type=parse_scalar_or_six)
    parser.add_argument("--gravity", action="store_true", default=True)
    parser.add_argument("--no-gravity", action="store_false", dest="gravity")
    parser.add_argument("--gravity-scale", type=float, default=1.0)
    parser.add_argument("--gravity-sign", type=float, choices=[-1.0, 1.0], default=1.0)
    parser.add_argument("--firmware-scale", choices=["legacy", "none"], default="none")
    parser.add_argument("--firmware-torque-scale", type=parse_scalar_or_six)
    parser.add_argument("--torque-limit", type=float, default=9.0)
    parser.add_argument("--urdf", type=Path, default=WHOLEBODY_URDF)
    parser.add_argument("--no-gripper-urdf", action="store_true", default=True)
    parser.add_argument("--with-gripper-urdf", action="store_true")
    parser.add_argument("--ee-frame",
                        help="Pinocchio frame to track; default is <side>_tcp")
    parser.add_argument("--use-json-ee-pose", action="store_false", dest="recompute_ee_from_q",
                        help="use JSON ee_pose directly instead of recomputing it from q_rad")
    parser.set_defaults(recompute_ee_from_q=True)
    parser.add_argument("--ik-pos-weight", type=float, default=1.0)
    parser.add_argument("--ik-ori-weight", type=float, default=0.20)
    parser.add_argument("--ik-damping", type=float, default=0.05)
    parser.add_argument("--ik-fd-eps", type=float, default=1e-4)
    parser.add_argument("--ik-max-iters", type=int, default=12)
    parser.add_argument("--ik-max-step", type=float, default=0.08)
    parser.add_argument("--ik-pos-tol", type=float, default=0.003,
                        help="IK position tolerance in meters")
    parser.add_argument("--ik-ori-tol-deg", type=float, default=2.0)
    parser.add_argument("--no-ik-limits", action="store_true")
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--out", default="logs/ee_traj_replay")
    parser.add_argument("--execute", action="store_true",
                        help="actually enable torque and replay; default is validate-only")
    parser.add_argument("--allow-unsafe-ik", action="store_true",
                        help="allow replay even if IK safety checks fail")
    parser.add_argument("--allow-slow-stream", action="store_true",
                        help="allow replay when stream_vel is slower than the planned trajectory")
    parser.add_argument("--ik-seed-source", choices=["auto", "json", "previous"], default="auto",
                        help="auto/json uses recorded q_rad as IK seed when available")
    parser.add_argument("--max-ik-pos-err", type=float, default=0.020,
                        help="block replay if IK residual exceeds this position error (m)")
    parser.add_argument("--max-ik-ori-err-deg", type=float, default=10.0,
                        help="block replay if IK residual exceeds this orientation error")
    parser.add_argument("--max-ik-vs-recorded-rms", type=float, default=0.050,
                        help="block replay if IK q differs from recorded q RMS by more than this rad")
    parser.add_argument("--max-ik-vs-recorded-abs", type=float, default=0.150,
                        help="block replay if IK q differs from recorded q max abs by more than this rad")
    parser.add_argument("--max-cmd-step", type=float, default=0.120,
                        help="block replay if adjacent command step exceeds this rad")
    parser.add_argument("--max-cmd-speed", type=float, default=1.800,
                        help="block replay if command speed exceeds this rad/s")
    parser.add_argument("--home-settle", type=float, default=3.0)
    parser.add_argument("--no-home-on-exit", action="store_true")
    parser.add_argument("--no-disable-prompt", action="store_true")
    args = parser.parse_args()

    if args.rate is not None and args.rate <= 0:
        parser.error("--rate must be > 0")
    if args.approach_duration < 0:
        parser.error("--approach-duration must be >= 0")
    if args.stream_hz <= 0:
        parser.error("--stream-hz must be > 0")
    if args.stream_vel is not None and args.stream_vel <= 0:
        parser.error("--stream-vel must be > 0")
    if args.velocity_ff_scale < 0:
        parser.error("--velocity-ff-scale must be >= 0")
    if args.gravity_scale < 0:
        parser.error("--gravity-scale must be >= 0")
    if args.torque_limit <= 0:
        parser.error("--torque-limit must be > 0")
    if args.ik_max_iters <= 0:
        parser.error("--ik-max-iters must be > 0")
    if args.ik_max_step <= 0:
        parser.error("--ik-max-step must be > 0")
    if args.max_ik_pos_err <= 0:
        parser.error("--max-ik-pos-err must be > 0")
    if args.max_ik_ori_err_deg <= 0:
        parser.error("--max-ik-ori-err-deg must be > 0")
    if args.max_ik_vs_recorded_rms <= 0:
        parser.error("--max-ik-vs-recorded-rms must be > 0")
    if args.max_ik_vs_recorded_abs <= 0:
        parser.error("--max-ik-vs-recorded-abs must be > 0")
    if args.max_cmd_step <= 0:
        parser.error("--max-cmd-step must be > 0")
    if args.max_cmd_speed <= 0:
        parser.error("--max-cmd-speed must be > 0")
    if args.with_gripper_urdf:
        args.no_gripper_urdf = False
    if args.no_gripper_urdf:
        args.urdf = WHOLEBODY_NO_GRIPPER_URDF

    kin = PinocchioArmKinematics(args.urdf, args.side, args.ee_frame)
    json_side, json_hz, t_ee, ee_traj, q_hint = load_ee_json(args.traj_json)
    if json_side is not None and json_side != args.side:
        parser.error(f"--traj-json side={json_side!r} does not match --side {args.side!r}")
    if args.rate is not None:
        if q_hint is not None:
            t_resampled, q_hint = resample_joint_traj(t_ee, q_hint, args.rate)
        if args.recompute_ee_from_q:
            if q_hint is None:
                parser.error("--recompute-ee-from-q needs valid q_rad in the JSON")
            t_ee = t_resampled
            ee_traj = np.asarray([kin.pose(q) for q in q_hint], dtype=float)
        else:
            if ee_traj is None:
                parser.error("--use-json-ee-pose requested, but JSON has no valid ee_pose")
            t_ee, ee_traj = resample_pose_traj(t_ee, ee_traj, args.rate)
    elif args.recompute_ee_from_q:
        if q_hint is None:
            parser.error("--recompute-ee-from-q needs valid q_rad in the JSON")
        ee_traj = np.asarray([kin.pose(q) for q in q_hint], dtype=float)
    elif ee_traj is None:
        parser.error("--use-json-ee-pose requested, but JSON has no valid ee_pose")

    cfg_updates = {"stream_hz": args.stream_hz}
    if args.stream_vel is not None:
        cfg_updates["stream_vel"] = args.stream_vel
    if args.mit_kp is not None:
        cfg_updates["mit_kp"] = args.mit_kp
    if args.mit_kd is not None:
        cfg_updates["mit_kd"] = args.mit_kd
    cfg = replace(ARMS[args.side], **cfg_updates)
    firmware_torque_scale = (
        np.asarray(args.firmware_torque_scale, dtype=float)
        if args.firmware_torque_scale is not None
        else firmware_scale_from_mode(args.firmware_scale)
    )
    vel_ff_limit = None if args.velocity_ff_limit <= 0 else args.velocity_ff_limit
    arm = make_arm(
        args.side,
        cfg,
        args.gravity,
        args.urdf,
        args.gravity_scale,
        args.gravity_sign,
        firmware_torque_scale,
        args.torque_limit,
    )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    connected = False
    enabled = False
    logs = {"t": [], "cmd": [], "meas": [], "target_pose": [], "measured_pose": [], "ik_pose": []}
    try:
        print(f"side={args.side} traj_json={args.traj_json}")
        print(f"json_hz={json_hz} replay_samples={len(t_ee)} stream_hz={cfg.stream_hz:.1f}")
        print(f"urdf={args.urdf}")
        print(f"ee_frame={kin.frame_name} recompute_ee_from_q={args.recompute_ee_from_q}")
        print(f"gravity={args.gravity} scale={args.gravity_scale:.3f} torque_limit={args.torque_limit:.3f}")
        print(f"firmware_torque_scale={fmt_vec(firmware_torque_scale, 3)}")
        print(f"velocity_feedforward={args.velocity_feedforward}")
        print(f"velocity_ff_scale={args.velocity_ff_scale:.3f} velocity_ff_limit={vel_ff_limit}")
        arm.connect()
        connected = True
        q_now = arm.get_joint_angles()
        if q_now is None:
            raise RuntimeError(f"[{arm.name}] no joint feedback")
        print(f"[{arm.name}] current q(rad) = {fmt_vec(q_now, 4)}")
        print("[ik] solving full ee trajectory before torque enable...")
        q_ik, ik_infos = solve_ik_traj(kin, ee_traj, q_now, args, q_hint=q_hint)
        ik_failures = sum(1 for info in ik_infos if not info["success"])
        max_ik_pos = max(info["pos_err"] for info in ik_infos)
        max_ik_ori = max(info["ori_err"] for info in ik_infos)
        print(
            f"[ik] done: failures={ik_failures}/{len(ik_infos)} "
            f"max_pos={max_ik_pos * 1000.0:.2f}mm "
            f"max_ori={np.rad2deg(max_ik_ori):.2f}deg"
        )
        if q_hint is not None and len(q_hint) == len(q_ik):
            diff = q_ik - q_hint
            print(f"[ik] vs recorded q rms(rad)={fmt_vec(np.sqrt(np.mean(diff**2, axis=0)), 5)}")

        replay_rate = args.rate or float(json_hz or 30.0)
        t_cmd, q_cmd = prepend_approach(q_now, t_ee, q_ik, args.approach_duration, replay_rate)
        dq_raw = command_velocity(t_cmd, q_cmd)
        dq_cmd = scaled_command_velocity(t_cmd, q_cmd, args.velocity_ff_scale, vel_ff_limit)
        ee_cmd = np.asarray([kin.pose(q) for q in q_cmd], dtype=float)
        if args.approach_duration > 0:
            t_pose = np.concatenate((t_cmd[: len(t_cmd) - len(ee_traj)], args.approach_duration + t_ee))
            pose_cmd = np.concatenate((ee_cmd[: len(t_cmd) - len(ee_traj)], ee_traj))
        else:
            t_pose = t_ee
            pose_cmd = ee_traj

        ok, issues = validate_plan(q_cmd, t_cmd, q_ik, ik_infos, q_hint, cfg.stream_vel, args)
        print("\n[safety] offline IK/command validation")
        print(f"  execute_requested: {args.execute}")
        print(f"  allow_unsafe_ik:   {args.allow_unsafe_ik}")
        print(f"  result:            {'PASS' if ok else 'BLOCK'}")
        if issues:
            for issue in issues:
                print(f"  - {issue}")

        np.savez(
            out_dir / f"ee_traj_{arm.name}_plan.npz",
            t_cmd=t_cmd,
            q_cmd=q_cmd,
            dq_raw=dq_raw,
            dq_cmd=dq_cmd,
            velocity_feedforward=args.velocity_feedforward,
            velocity_ff_scale=args.velocity_ff_scale,
            velocity_ff_limit=-1.0 if vel_ff_limit is None else vel_ff_limit,
            ee_cmd=ee_cmd,
            target_pose=pose_cmd,
            q_ik=q_ik,
            q_hint=np.asarray([]) if q_hint is None else q_hint,
            ik_success=np.asarray([info["success"] for info in ik_infos], dtype=bool),
            ik_pos_err=np.asarray([info["pos_err"] for info in ik_infos], dtype=float),
            ik_ori_err=np.asarray([info["ori_err"] for info in ik_infos], dtype=float),
            traj_json=str(args.traj_json),
        )
        print(f"[safety] plan saved -> {out_dir / f'ee_traj_{arm.name}_plan.npz'}")
        if args.plot:
            q_hint_for_plot = q_hint if q_hint is not None and len(q_hint) == len(q_ik) else q_ik
            save_joint_plot(out_dir, f"{arm.name}_ik_plan", t_ee, q_ik, q_hint_for_plot, list(range(1, 7)))

        if not args.execute:
            print("[safety] validate-only mode. Add --execute only after reviewing the plan.")
            return
        if not ok and not args.allow_unsafe_ik:
            print("[safety] blocked. Fix IK/frame/seed, or pass --allow-unsafe-ik deliberately.")
            return

        print("WARNING: about to enable (torque ON). Arm will HOLD current pose,")
        print("         then follow IK joint targets from the ee trajectory. Keep e-stop ready.")
        print(f"         velocity_feedforward={args.velocity_feedforward}")
        input("Press Enter to enable, or Ctrl-C to abort... ")
        if not arm.enable():
            raise RuntimeError(f"[{arm.name}] enable() timed out")
        enabled = True

        t0 = time.perf_counter()
        n = len(t_cmd)
        for i in range(n):
            dq_des = dq_cmd[i] if args.velocity_feedforward else None
            arm.set_target(q_cmd[i], dq_des)
            now = time.perf_counter() - t0
            qm = arm.get_joint_angles()
            if qm is None:
                qm = np.full(6, np.nan)
                measured_pose = np.full(6, np.nan)
            else:
                measured_pose = kin.pose(qm)
            logs["t"].append(now)
            logs["cmd"].append(q_cmd[i])
            logs["meas"].append(qm)
            logs["target_pose"].append(pose_cmd[min(i, len(pose_cmd) - 1)])
            logs["measured_pose"].append(measured_pose)
            logs["ik_pose"].append(ee_cmd[i])
            if i + 1 < n:
                sleep = t_cmd[i + 1] - (time.perf_counter() - t0)
                if sleep > 0:
                    time.sleep(sleep)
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
        if connected:
            arm.disconnect()
            print("stopped")

    if not logs["t"]:
        return
    t = np.asarray(logs["t"], dtype=float)
    cmd = np.asarray(logs["cmd"], dtype=float)
    meas = np.asarray(logs["meas"], dtype=float)
    target_pose = np.asarray(logs["target_pose"], dtype=float)
    measured_pose = np.asarray(logs["measured_pose"], dtype=float)
    ik_pose = np.asarray(logs["ik_pose"], dtype=float)
    report_joint(arm.name, t, cmd, meas)
    report_ee(arm.name, kin, t, target_pose, measured_pose, ik_pose)
    np.savez(
        out_dir / f"ee_traj_{arm.name}.npz",
        t=t,
        cmd=cmd,
        meas=meas,
        target_pose=target_pose,
        measured_pose=measured_pose,
        ik_pose=ik_pose,
        dq_raw=dq_raw[: len(t)],
        dq_cmd=dq_cmd[: len(t)],
        velocity_feedforward=args.velocity_feedforward,
        velocity_ff_scale=args.velocity_ff_scale,
        velocity_ff_limit=-1.0 if vel_ff_limit is None else vel_ff_limit,
        traj_json=str(args.traj_json),
    )
    if args.plot:
        save_joint_plot(out_dir, arm.name, t, cmd, meas, list(range(1, 7)))
        save_ee_plot(out_dir, arm.name, t, target_pose, measured_pose)
    if isinstance(arm, GravityPiperArm):
        arm.print_gravity_summary()


if __name__ == "__main__":
    main()
