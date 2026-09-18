"""Ground-contact and foot/ankle stabilisation for decoded motions (GMR-inspired, learning-free).

What GMR (Araújo, Ze et al. 2025, arXiv 2510.02252; github YanjieZe/GMR) does for feet, and what we take from it:
  * root translation is scaled *uniformly* so the feet do not slide  -> we scale root xy by the leg-length ratio
    (the quantity that actually determines where the copied leg angles put the feet), not by the pelvis-height ratio;
  * after retargeting, FK -> lowest body height is subtracted from the root so nothing floats / penetrates
    -> we do it per frame with the real sole geometry: the IGRIS lowest sole corner tracks the G1 lowest sole
    corner height (contact frames land exactly on the ground, jumps keep their clearance); GMR's whole-clip
    constant offset is available as ground="global";
  * joint velocity limit (3π rad/s, mink.VelocityLimit)  -> rate limiter on the decoded joint trajectory;
  * feet are tracked in orientation by the IK  -> on contact frames (detected on the G1 source: sole low and
    slow) we re-solve the IGRIS ankle so the sole is flat on the ground (yaw kept), blended in/out over a few
    frames so no jump is introduced.

Sole corner geometry (metres, in the ankle/foot body frame):
  G1    ankle_roll_link : 4 collision spheres r=0.005 at z=-0.03 -> sole z = -0.035, x ∈ [-0.05, 0.12], y ±0.025/0.03
  IGRIS l_foot_original : foot_original.stl (scale 0.01) bbox     -> sole z = -0.071, x ∈ [-0.0517, 0.1476], y ±0.0346
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as R

from . import robots as rb
from .fk import g1_tree, igris_tree
from .stance import G1_LEGS, IGRIS_LEGS, solve_ankle

G1_SOLE = np.array([[-0.05, 0.025, -0.035], [-0.05, -0.025, -0.035], [0.12, 0.03, -0.035], [0.12, -0.03, -0.035]])
IGRIS_SOLE = np.array([[-0.0517, 0.0346, -0.071], [-0.0517, -0.0346, -0.071], [0.1476, 0.0346, -0.071], [0.1476, -0.0346, -0.071]])
G1_FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
IGRIS_FEET = ("l_foot_original", "r_foot_original")


def _xyzw_to_wxyz(q):
    return np.asarray(q, float)[:, [3, 0, 1, 2]]


def sole_points_world(tree, q, root_pos, root_rot_xyzw, feet, pts):
    """(T, 2 feet, 4 corners, 3) world positions of the sole corners."""
    pos, rot = tree.fk(q, root_pos, _xyzw_to_wxyz(root_rot_xyzw))
    out = []
    for f in feet:
        i = tree.body_index(f)
        out.append(pos[:, i][:, None, :] + np.einsum("tij,kj->tki", rot[:, i], pts))
    return np.stack(out, 1)


def g1_sole(q_g1, root_pos, root_rot_xyzw):
    return sole_points_world(g1_tree(), q_g1, root_pos, root_rot_xyzw, G1_FEET, G1_SOLE)


def igris_sole(q_ig, root_pos, root_rot_xyzw):
    return sole_points_world(igris_tree(), q_ig, root_pos, root_rot_xyzw, IGRIS_FEET, IGRIS_SOLE)


def contact_from_source(sole, fps, h_max=0.02, v_max=0.25):
    """Per-foot contact flags (T,2) from sole corner positions: lowest corner within h_max of the ground and the
    foot centre moving slower than v_max (m/s). Velocity uses a central difference."""
    z = sole[..., 2].min(2)
    c = sole.mean(2)
    v = np.zeros(z.shape)
    if len(z) > 1:
        v[1:-1] = np.linalg.norm(c[2:, :, :2] - c[:-2, :, :2], axis=-1) * fps / 2
        v[0], v[-1] = v[1], v[-2]
    return (z < h_max) & (v < v_max)


def contact_segments(flag):
    """[(start, end)) index ranges of consecutive True values."""
    out, start = [], None
    for t, f in enumerate(np.asarray(flag, bool)):
        if f and start is None:
            start = t
        if not f and start is not None:
            out.append((start, t))
            start = None
    if start is not None:
        out.append((start, len(flag)))
    return out


def clean_contact(contact, foot_xy=None, min_len=3, max_gap=2, merge_dist=0.015, release_early=3):
    """Merge contact segments separated by <= max_gap frames when the foot did not move across the gap
    (foot_xy (T,2,2), < merge_dist), then drop segments shorter than min_len (per foot)."""
    contact = np.array(contact, bool, copy=True)
    for k in range(contact.shape[1]):
        segs = contact_segments(contact[:, k])
        for (a0, b0), (a1, b1) in zip(segs[:-1], segs[1:]):
            moved = foot_xy is not None and np.linalg.norm(foot_xy[a1, k] - foot_xy[b0 - 1, k]) > merge_dist
            if a1 - b0 <= max_gap and not moved:
                contact[b0:a1, k] = True
        for a, b in contact_segments(contact[:, k]):
            if b - a < min_len:
                contact[a:b, k] = False
            elif release_early and b - a > min_len + release_early:
                contact[b - release_early:b, k] = False                  # toe-off: the foot is already unloading
    return contact


def lock_weight(flag, ramp=3):
    """1 on every contact frame; ramps linearly to 0 over `ramp` frames *outside* the contact segment."""
    flag = np.asarray(flag, bool)
    w = flag.astype(float)
    T = len(flag)
    for a, b in contact_segments(flag):
        for k in range(1, ramp + 1):
            v = 0.5 * (1.0 + np.cos(np.pi * k / (ramp + 1)))            # cosine ramp (smooth start/end)
            if a - k >= 0:
                w[a - k] = max(w[a - k], v)
            if b - 1 + k < T:
                w[b - 1 + k] = max(w[b - 1 + k], v)
    return w


def smooth_weight(flag, ramp=3):
    """0/1 flags -> weight in [0,1] ramping linearly over `ramp` frames at each transition (T,)."""
    w = flag.astype(float)
    if ramp <= 1:
        return w
    k = np.ones(ramp) / ramp
    out = np.convolve(w, k, mode="same")
    return np.clip(out, 0, 1)


def root_z_track(q_ig, root_pos_ig, root_rot_xyzw, target_low):
    """Set root z so that the IGRIS lowest sole corner height equals target_low (T,)."""
    sole = igris_sole(q_ig, root_pos_ig, root_rot_xyzw)
    low = sole[..., 2].min(axis=(1, 2))
    out = np.array(root_pos_ig, float, copy=True)
    out[:, 2] += target_low - low
    return out


def root_z_global(q_ig, root_pos_ig, root_rot_xyzw, clearance=0.0):
    """GMR-style: subtract the clip minimum sole height (one constant), so the lowest point touches the ground."""
    sole = igris_sole(q_ig, root_pos_ig, root_rot_xyzw)
    out = np.array(root_pos_ig, float, copy=True)
    out[:, 2] += clearance - sole[..., 2].min()
    return out


def flatten_feet_on_contact(q_ig, root_rot_xyzw, contact, ramp=3, pitch_only=False):
    """Blend the IGRIS foot orientation toward 'sole flat on the ground' (yaw kept) on contact frames."""
    tree = igris_tree()
    q = np.array(q_ig, float, copy=True)
    Rroot = R.from_quat(np.asarray(root_rot_xyzw, float))
    _, rot = tree.fk(q)                                   # root-frame body rotations
    ref = {}
    for k, s in enumerate(("l", "r")):
        i = tree.body_index(IGRIS_LEGS[s][2])
        Rw = Rroot * R.from_matrix(rot[:, i])             # world foot rotation
        yaw = np.arctan2(Rw.as_matrix()[:, 1, 0], Rw.as_matrix()[:, 0, 0])
        flat = R.from_euler("z", yaw[:, None])                     # same heading, zero roll/pitch
        w = lock_weight(contact[:, k], ramp)          # flat on every contact frame, ramped outside
        # slerp between current and flat by weight w (per frame)
        delta = Rw.inv() * flat
        rv = delta.as_rotvec() * w[:, None]
        Rw_new = Rw * R.from_rotvec(rv)
        ref[s] = (Rroot.inv() * Rw_new).as_matrix()       # back to root frame for the ankle solve
    return solve_ankle(tree, q, IGRIS_LEGS, rb.IGRIS_IDX, ref)


def velocity_limit(q, fps, vmax=3 * np.pi):
    """Rate limiter: |q[t]-q[t-1]| <= vmax/fps (GMR uses a 3π rad/s velocity limit inside its IK)."""
    q = np.array(q, float, copy=True)
    step = vmax / fps
    for t in range(1, len(q)):
        d = np.clip(q[t] - q[t - 1], -step, step)
        q[t] = q[t - 1] + d
    return q


def foot_metrics(sole, contact, fps):
    """Ground-quality numbers for a sole trajectory (T,2,4,3) with contact flags (T,2)."""
    z = sole[..., 2]
    low = z.min(2)                                                        # (T,2)
    c = sole.mean(2)
    v = np.zeros(low.shape)
    if len(low) > 1:
        v[1:] = np.linalg.norm(np.diff(c[..., :2], axis=0), axis=-1) * fps
    n = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    # sole tilt from the plane through the 4 corners (deg)
    a = sole[:, :, 2] - sole[:, :, 0]
    b = sole[:, :, 1] - sole[:, :, 0]
    nrm = np.cross(a, b)
    nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True) + 1e-12
    tilt = np.degrees(np.arccos(np.clip(np.abs(nrm[..., 2]), 0, 1)))
    cm = contact.astype(bool)
    return {
        "sole_min_mm": float(low.min() * 1000),
        "penetration_frac": float((low < -0.005).mean()),
        "float_on_contact_mm": float(np.mean(low[cm]) * 1000) if cm.any() else float("nan"),
        "float_on_contact_p90_mm": float(np.percentile(low[cm], 90) * 1000) if cm.any() else float("nan"),
        "slide_on_contact_mm_s": float(np.mean(v[cm]) * 1000) if cm.any() else float("nan"),
        "tilt_on_contact_deg": float(np.mean(tilt[cm])) if cm.any() else float("nan"),
        "contact_frac": float(cm.mean()),
    }
