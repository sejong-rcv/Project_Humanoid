"""Stance-width (hip-width) compensation.

G1's hips are 0.233 m apart, IGRIS-C's 0.179 m. Copying hip-roll angles therefore pulls the IGRIS feet
~54 mm together ("catwalk" gait). Instead of preserving the thigh roll we preserve the *lateral foot position
relative to the pelvis* (optionally scaled), by re-solving the hip roll in closed form and restoring the foot
orientation with the ankle joints.

For both robots the chain above the hip roll is a pure rotation about +y (hip pitch, and G1's 10° tilt), so
    y_foot(r) = y_hip + w_y cos r − w_z sin r ,   w = R_preᵀ (p_foot(r=0) − p_hip)
which gives r = ±acos(C / |w_yz|) − atan2(w_z, w_y) with C = y_target − y_hip (branch nearest the structural roll).
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as R

from . import robots as rb
from .fk import g1_tree, igris_tree

# (roll joint, roll body, ankle body, [ankle pitch joint, ankle roll joint], hip pitch joint)
IGRIS_LEGS = {
    "l": ("l_hip_roll", "l_hip_bracket", "l_foot_original", "l_ankle_pitch", "l_ankle_roll"),
    "r": ("r_hip_roll", "r_hip_bracket", "r_foot_original", "r_ankle_pitch", "r_ankle_roll"),
}
G1_LEGS = {
    "l": ("left_hip_roll_joint", "left_hip_roll_link", "left_ankle_roll_link", "left_ankle_pitch_joint", "left_ankle_roll_joint"),
    "r": ("right_hip_roll_joint", "right_hip_roll_link", "right_ankle_roll_link", "right_ankle_pitch_joint", "right_ankle_roll_joint"),
}


def foot_y(tree, q, legs):
    """Lateral (y) ankle position in the root frame for both legs -> (T,2) [left, right]."""
    pos, _ = tree.fk(q)
    return np.stack([pos[:, tree.body_index(legs[s][2]), 1] for s in ("l", "r")], 1)


def _solve_roll(tree, q, legs, y_target, jidx, ref_rot=None):
    """Return q with hip rolls re-solved so that ankle y == y_target (T,2), and ankles adjusted to keep the foot
    rotation (ref_rot: {side: (T,3,3)}; default = foot rotation of the incoming q)."""
    q = np.array(q, float, copy=True)
    T = len(q)
    if ref_rot is None:
        _, rot_ref = tree.fk(q)
        ref_rot = {s: rot_ref[:, tree.body_index(legs[s][2])] for s in ("l", "r")}
    for k, s in enumerate(("l", "r")):
        roll_j, roll_b, foot_b, ap_j, ar_j = legs[s]
        ir, ib, ifoot = jidx[roll_j], tree.body_index(roll_b), tree.body_index(foot_b)
        q0 = q.copy()
        q0[:, ir] = 0.0
        pos0, rot0 = tree.fk(q0)
        R_pre = rot0[:, ib]                                  # roll body frame with r = 0
        assert np.abs(R_pre[:, 1, :] - np.array([0, 1, 0])).max() < 1e-6, "pre-roll chain must be a y-rotation"
        w = np.einsum("tji,tj->ti", R_pre, pos0[:, ifoot] - pos0[:, ib])
        C = y_target[:, k] - pos0[:, ib, 1]
        amp = np.hypot(w[:, 1], w[:, 2])
        phi = np.arctan2(w[:, 2], w[:, 1])
        ac = np.arccos(np.clip(C / np.maximum(amp, 1e-9), -1.0, 1.0))
        cands = np.stack([ac - phi, -ac - phi], 1)
        cands = (cands + np.pi) % (2 * np.pi) - np.pi
        r_struct = q[:, ir]
        pick = np.argmin(np.abs(cands - r_struct[:, None]), 1)
        q[:, ir] = cands[np.arange(T), pick]
    return solve_ankle(tree, q, legs, jidx, ref_rot)


def solve_ankle(tree, q, legs, jidx, ref_rot):
    """Set ankle pitch/roll of both legs so that the foot rotation (root frame) matches ref_rot[side] (T,3,3):
    R_shank · Ry(ap) · Rx(ar) = R_ref.  The yaw residual cannot be produced by a 2-dof ankle and is dropped."""
    q = np.array(q, float, copy=True)
    for s in ("l", "r"):
        _, _, foot_b, ap_j, ar_j = legs[s]
        ifoot, ia_p, ia_r = tree.body_index(foot_b), jidx[ap_j], jidx[ar_j]
        qa = q.copy()
        qa[:, ia_p] = 0.0
        qa[:, ia_r] = 0.0
        _, rot_a = tree.fk(qa)
        R_shank = rot_a[:, ifoot]                            # foot body frame with both ankle joints at 0
        rel = R.from_matrix(np.einsum("tji,tjk->tik", R_shank, ref_rot[s]))
        e = rel.as_euler("YXZ")
        q[:, ia_p], q[:, ia_r] = e[:, 0], e[:, 1]
    return q


def match_stance_igris(q_ig, q_g1, scale):
    """Decode side: set IGRIS hip rolls so that IGRIS ankle y == scale · (G1 ankle y)."""
    y_t = scale * foot_y(g1_tree(), q_g1, G1_LEGS)
    return _solve_roll(igris_tree(), q_ig, IGRIS_LEGS, y_t, rb.IGRIS_IDX)


def match_stance_g1(q_g1, q_ig, scale):
    """Encode side: set G1 hip rolls so that G1 ankle y == (IGRIS ankle y) / scale, ankles so that the G1 foot
    rotation equals the IGRIS foot rotation (the two foot frames coincide under the exact alignment)."""
    y_t = foot_y(igris_tree(), q_ig, IGRIS_LEGS) / scale
    _, rot = igris_tree().fk(q_ig)
    ref = {s: rot[:, igris_tree().body_index(IGRIS_LEGS[s][2])] for s in ("l", "r")}
    return _solve_roll(g1_tree(), q_g1, G1_LEGS, y_t, rb.G1_IDX, ref_rot=ref)


STANCE_JOINTS_IGRIS = [rb.IGRIS_IDX[n] for n in ("l_hip_roll", "r_hip_roll", "l_ankle_pitch", "l_ankle_roll", "r_ankle_pitch", "r_ankle_roll")]
