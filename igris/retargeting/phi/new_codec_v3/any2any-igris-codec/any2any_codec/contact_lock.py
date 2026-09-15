"""Foot trajectory tracking + stance-foot locking by a 6-dof leg IK.

GMR's principle applied to the legs: the whole G1 motion is scaled *uniformly* by the leg-length ratio (root and
feet alike, so every foot target is reachable by construction), and the IGRIS leg joints are solved so that
    "source" : both feet follow  leg_scale · (G1 ankle position)  on every frame  (z mapped so that a G1 sole on
               the ground becomes an IGRIS sole on the ground; never below the ground)
    "onset"  : additionally, on G1 contact segments the foot xy is pinned to its touch-down spot (zero sliding),
               ramped in/out over `ramp` swing frames
The foot *orientation* is kept as produced by the previous steps (codec + flattening on contact). Joints are solved
by damped least squares on the 6-D pose error, warm-started from the codec solution, projected on the joint limits.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as R

from . import robots as rb
from .fk import igris_tree
from .ground import IGRIS_SOLE, contact_segments, lock_weight
from .stance import IGRIS_LEGS

LEG_JOINTS = {
    "l": ["l_hip_pitch", "l_hip_roll", "l_hip_yaw", "l_knee_pitch", "l_ankle_pitch", "l_ankle_roll"],
    "r": ["r_hip_pitch", "r_hip_roll", "r_hip_yaw", "r_knee_pitch", "r_ankle_pitch", "r_ankle_roll"],
}


def _foot_pose(tree, q, foot_idx):
    pos, rot = tree.fk(q)
    return pos[:, foot_idx], rot[:, foot_idx]


KNEE_MIN = 0.30      # rad: keep the knee off the straight-leg singularity (reach capped ~8 mm; sweep: 0.12 -> 13 jump frames, 0.30 -> 4)


def leg_ik(q, side, target_pos, target_rot, iters=10, damping=1e-2, tol=1e-5, step_max=0.5, rot_weight=0.5,
           knee_min=KNEE_MIN):
    """Solve the 6 leg joints of `side` so that the foot body pose (root frame) matches (target_pos (T,3),
    target_rot (T,3,3)). Damped least squares (λ=1e-2 keeps unreachable targets well-behaved: closest position,
    exact orientation weighted by rot_weight). Returns (q_new, position error (T,), rotation error (T,))."""
    tree = igris_tree()
    lim = np.array(tree.joint_limits, copy=True)
    q = np.array(q, float, copy=True)
    T = len(q)
    jidx = np.array([rb.IGRIS_IDX[n] for n in LEG_JOINTS[side]])
    lim[jidx[3], 0] = max(lim[jidx[3], 0], knee_min)                              # stay off the straight-leg singularity
    foot = tree.body_index(IGRIS_LEGS[side][2])
    eps = 1e-6
    # geometric knee warm start: the foot height is second order in the knee angle near a straight leg, so the
    # linearised solver stalls at the knee limit there; the 2-link law of cosines gives the right knee directly.
    hip, L1, L2, phi0 = _leg_geometry(tree, side)
    target_pos = np.array(target_pos, float, copy=True)
    d = np.linalg.norm(target_pos - hip, axis=1)
    d_max = np.sqrt(L1 ** 2 + L2 ** 2 - 2 * L1 * L2 * np.cos(phi0 - knee_min))   # reach with the knee at knee_min
    far = d > d_max
    if far.any():                                                                  # pull the target toward the hip
        target_pos[far] = hip + (target_pos[far] - hip) * (d_max / d[far])[:, None]
        d = np.minimum(d, d_max)
    cphi = np.clip((L1 ** 2 + L2 ** 2 - d ** 2) / (2 * L1 * L2), -1.0, 1.0)
    knee = jidx[3]
    q[:, knee] = np.clip(phi0 - np.arccos(cphi), lim[knee, 0], lim[knee, 1])
    for _ in range(iters):
        p, Rm = _foot_pose(tree, q, foot)
        e_pos = target_pos - p
        e_rot = R.from_matrix(np.einsum("tij,tkj->tik", target_rot, Rm)).as_rotvec()   # target · currentᵀ
        err = np.concatenate([e_pos, rot_weight * e_rot], 1)                           # (T,6)
        if np.abs(err).max() < tol:
            break
        J = np.zeros((T, 6, 6))
        for k, j in enumerate(jidx):                                                   # finite-difference Jacobian
            qd = q.copy()
            qd[:, j] += eps
            pd, Rd = _foot_pose(tree, qd, foot)
            J[:, :3, k] = (pd - p) / eps
            J[:, 3:, k] = rot_weight * R.from_matrix(np.einsum("tij,tkj->tik", Rd, Rm)).as_rotvec() / eps
        # damped least squares: dq = Jᵀ (J Jᵀ + λI)⁻¹ e
        JJt = np.einsum("tik,tjk->tij", J, J) + damping * np.eye(6)
        dq = np.einsum("tki,tk->ti", J, np.linalg.solve(JJt, err[..., None])[..., 0])
        dq = np.clip(dq, -step_max, step_max)
        q[:, jidx] = np.clip(q[:, jidx] + dq, lim[jidx, 0], lim[jidx, 1])
    p, Rm = _foot_pose(tree, q, foot)
    e_pos = np.linalg.norm(target_pos - p, axis=1)
    e_rot = R.from_matrix(np.einsum("tij,tkj->tik", target_rot, Rm)).magnitude()
    return q, e_pos, e_rot


_GEOM = {}


def _leg_geometry(tree, side):
    """(hip centre (root frame), thigh length, shank length, knee interior angle at q=0) from the zero pose."""
    if side not in _GEOM:
        pos, _ = tree.fk(np.zeros((1, 29)))
        hip = pos[0, tree.body_index(IGRIS_LEGS[side][1])]                      # hip bracket = hip pitch/roll centre
        knee = pos[0, tree.body_index(f"{side}_lower_leg")]
        ankle = pos[0, tree.body_index(IGRIS_LEGS[side][2])]
        L1, L2, d0 = np.linalg.norm(knee - hip), np.linalg.norm(ankle - knee), np.linalg.norm(ankle - hip)
        phi0 = np.arccos(np.clip((L1 ** 2 + L2 ** 2 - d0 ** 2) / (2 * L1 * L2), -1, 1))
        _GEOM[side] = (hip, L1, L2, phi0)
    return _GEOM[side]


G1_SOLE_DEPTH, IGRIS_SOLE_DEPTH = 0.035, 0.071          # ankle-to-sole distance at the flat pose


def foot_z_map(z_g1_ankle, leg_scale):
    """G1 ankle height -> IGRIS ankle height: leg scaled uniformly, sole depths swapped (ground stays ground)."""
    return leg_scale * (z_g1_ankle - G1_SOLE_DEPTH) + IGRIS_SOLE_DEPTH


def track_feet(q_ig, root_pos, root_rot_xyzw, contact, g1_ankle_world, leg_scale, mode="onset", ramp=5, iters=10,
               fallback_mm=(10.0, 30.0), dip_smooth=9):
    """Leg IK on the feet.  mode="onset": only on contact frames (+ramp) the foot is pinned at one spot (mean of the
    scaled source footprint over the segment) with the sole on the ground; swing keeps the codec pose.
    mode="source": every frame follows the leg-scaled G1 ankle trajectory (only sensible for walking-like clips).
    Frames whose IK residual exceeds fallback_mm blend back to the codec pose (ramp between the two thresholds).
    g1_ankle_world: (T,2,3) G1 ankle positions (world). Returns (q, info)."""
    tree = igris_tree()
    q = np.array(q_ig, float, copy=True)
    Rr = R.from_quat(np.asarray(root_rot_xyzw, float)).as_matrix()
    root_pos = np.array(root_pos, float, copy=True)
    info = {}
    if mode not in ("onset", "source"):
        raise ValueError(mode)
    # pass 1: targets per foot, and the root height the pinned feet allow (pelvis dips instead of feet floating)
    targets, weights, R_curs = {}, {}, {}
    root_z_max = np.full(len(q), np.inf)
    for k, s in enumerate(("l", "r")):
        foot = tree.body_index(IGRIS_LEGS[s][2])
        p_cur, R_cur = _foot_pose(tree, q, foot)                        # root frame (orientation is kept)
        p_w = root_pos + np.einsum("tij,tj->ti", Rr, p_cur)
        R_w = np.einsum("tij,tjk->tik", Rr, R_cur)
        z_floor = -np.einsum("tij,kj->tki", R_w, IGRIS_SOLE)[..., 2].min(1)   # ankle z with the lowest corner at z=0
        if mode == "source":
            base = np.empty_like(p_cur)
            base[:, :2] = leg_scale * g1_ankle_world[:, k, :2]
            base[:, 2] = np.maximum(foot_z_map(g1_ankle_world[:, k, 2], leg_scale), z_floor)
        else:
            base = p_w                                                    # codec foot (no change outside contact)
        w = lock_weight(contact[:, k], ramp)
        pinned = base.copy()
        for a, b in contact_segments(contact[:, k]):
            pinned[a:b, 2] = z_floor[a:b]                                 # planted: sole exactly on the ground
            spot = (leg_scale * g1_ankle_world[a:b, k, :2]).mean(0)      # one spot: mean of the source footprint
            pinned[max(a - ramp, 0):min(b + ramp, len(w)), :2] = spot
        target = base + w[:, None] * (pinned - base)
        # reach constraint on the root height for pinned frames: |target - hip| <= d_max (knee >= KNEE_MIN)
        hip_r, L1, L2, phi0 = _leg_geometry(tree, s)
        d_max = np.sqrt(L1 ** 2 + L2 ** 2 - 2 * L1 * L2 * np.cos(phi0 - KNEE_MIN))
        hip_w = root_pos + np.einsum("tij,j->ti", Rr, hip_r)
        horiz = np.linalg.norm(target[:, :2] - hip_w[:, :2], axis=1)
        dz = np.sqrt(np.maximum(d_max ** 2 - horiz ** 2, 0.0))          # max hip height above the target
        cand = root_pos[:, 2] + (target[:, 2] + dz - hip_w[:, 2])
        on = w > 0.5
        root_z_max[on] = np.minimum(root_z_max[on], cand[on])
        targets[s], weights[s], R_curs[s] = target, w, R_cur
    dip = np.minimum(root_z_max - root_pos[:, 2], 0.0)                  # <= 0 where the pelvis must come down
    dip = np.where(np.isfinite(dip), dip, 0.0)
    if len(dip) >= dip_smooth > 1:                                        # smooth in time: no per-frame on/off jumps
        k = np.ones(dip_smooth) / dip_smooth
        pad = np.pad(dip, (dip_smooth // 2, dip_smooth - 1 - dip_smooth // 2), mode="edge")
        dip = np.convolve(pad, k, mode="valid")
    root_pos[:, 2] += dip
    # pass 2: IK per foot
    for k, s in enumerate(("l", "r")):
        foot = tree.body_index(IGRIS_LEGS[s][2])
        jidx = np.array([rb.IGRIS_IDX[n] for n in LEG_JOINTS[s]])
        target, w, R_cur = targets[s], weights[s], R_curs[s]
        if mode == "onset":                                               # unpinned frames follow the (dipped) root
            p_cur, _ = _foot_pose(tree, q, foot)
            p_w = root_pos + np.einsum("tij,tj->ti", Rr, p_cur)
            target = np.where((w > 1e-9)[:, None], target, p_w)
        sel = w > 1e-9 if mode == "onset" else np.ones(len(q), bool)
        if not sel.any():
            info[s] = {"frames": 0, "pos_err_mm_mean": 0.0, "pos_err_mm_max": 0.0, "rot_err_deg_mean": 0.0, "fallback_frames": 0}
            continue
        tgt_root = np.einsum("tji,tj->ti", Rr[sel], target[sel] - root_pos[sel])
        q_sel, ep, er = leg_ik(q[sel], s, tgt_root, R_cur[sel], iters=iters)
        lo, hi = fallback_mm
        f = np.clip((ep * 1000 - lo) / (hi - lo), 0.0, 1.0)             # 0 = keep IK, 1 = codec pose
        q_sel[:, jidx] = (1 - f)[:, None] * q_sel[:, jidx] + f[:, None] * q[sel][:, jidx]
        q[sel] = q_sel
        info[s] = {"frames": int(sel.sum()), "pos_err_mm_mean": float(ep.mean() * 1000), "pos_err_mm_max": float(ep.max() * 1000),
                   "rot_err_deg_mean": float(np.degrees(er.mean())), "fallback_frames": int((f > 0).sum())}
    info["root_dip_mm_max"] = float(-dip.min() * 1000)
    return q, root_pos, info


lock_feet = track_feet
