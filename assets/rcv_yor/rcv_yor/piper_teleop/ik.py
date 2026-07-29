"""Inverse kinematics helpers for Piper end-effector pose targets.

This module uses Pinocchio for FK/residuals and solves IK with a small
finite-difference damped least-squares loop.
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from rcv_yor.piper_teleop.pin_kinematics import PinocchioArmKinematics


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
