"""Any2Any kinematic alignment between Unitree G1 (source policy space) and IGRIS-C (target).

Paper (arXiv 2605.23733 §3.3.1):  Φ_r = J_r · D_r⁻¹ · S_r ,  Φ_r⁺ = S_rᵀ · D_r · J_r⁻¹
    S  sparse scattering (joint correspondence, pad / drop)
    D  decoupling of inclined joint axes (linear H = [[cos α, 0], [∓sin α, 1]] blocks)
    J  closed-chain Jacobian (identity here: both robots are serial)

This instance (all parameters read from the robot assets, nothing fitted):
    decode : q_igris = A · q_g1 + b          (policy output  -> target robot)
    encode : q_g1    = A⁻¹ · (q_igris − b)   (target observation -> policy input)

  * S is generalised to a *signed* permutation (IGRIS waist axes point the other way; the wrist twist
    axes are antiparallel), and a zero-pose offset b is added (G1's zero pose has the elbow bent 90°,
    IGRIS's arm hangs straight). Both are structural facts of the URDF/MJCF, in the spirit of the paper.
  * D has three kinds of block: G1 hip-roll link tilted about y (roll/yaw mixing), G1 shoulder-pitch link
    tilted about x (pitch->yaw coupling — the paper's H block), and the wrist order swap induced by the
    elbow offset.  mode="linear" uses the paper's first-order matrices; mode="exact" replaces each block by
    the closed-form Euler re-extraction of the same link rotation (nonlinear but still learning-free).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

from . import robots as rb
from .fk import g1_tree, igris_tree

MODES = ("S", "linear", "exact")


# ---------------------------------------------------------------- structural parameters from the assets
def _body_rotvec(tree, name):
    b = tree.bodies[tree.body_index(name)]
    return R.from_quat(b.quat[[1, 2, 3, 0]]).as_rotvec()


def _signed_angle_about_y(u, v):
    """angle θ with Ry(θ)·u ∥ v (u, v in the xz-plane)."""
    return float(np.arctan2(u[2] * v[0] - u[0] * v[2], u[0] * v[0] + u[2] * v[2]))


@dataclass
class Structure:
    shoulder_tilt: float       # G1 shoulder_pitch_link tilt about x (left; right is −)
    hip_tilt: float            # G1 hip_roll_link tilt about y (same sign both legs)
    elbow_offset: float        # q_igris_elbow = q_g1_elbow + elbow_offset
    waist_sign: float          # IGRIS waist axes vs G1 (−1)
    wrist_twist_sign: float    # IGRIS wrist_yaw (twist) vs G1 wrist_roll (twist)
    wrist_fwd_sign: float      # IGRIS wrist_roll vs G1 wrist_yaw
    pelvis_scale: float        # IGRIS / G1 standing pelvis height
    leg_scale: float           # IGRIS / G1 hip→ankle length (zero pose)
    # zero-pose sagittal tilt (rad, about +y, from straight-down) of segments: [thigh, shank, upper_arm]
    seg_tilt_g1: tuple = (0.0, 0.0, 0.0)
    seg_tilt_igris: tuple = (0.0, 0.0, 0.0)

    @classmethod
    def from_assets(cls):
        g, ig = g1_tree(), igris_tree()
        sh = _body_rotvec(g, "left_shoulder_pitch_link")
        hip = _body_rotvec(g, "left_hip_roll_link")
        assert abs(sh[1]) < 1e-3 and abs(sh[2]) < 1e-3 and abs(hip[0]) < 1e-9 and abs(hip[2]) < 1e-9
        # elbow: G1 forearm direction at zero vs IGRIS forearm direction at zero (both in the elbow frame)
        pg, rg = g.fk(np.zeros((1, 29)))
        pi, ri = ig.fk(np.zeros((1, 29)))
        fg = pg[0, g.body_index("left_wrist_yaw_link")] - pg[0, g.body_index("left_elbow_link")]
        fi = pi[0, ig.body_index("l_wrist_connector")] - pi[0, ig.body_index("l_elbow_bracket")]
        fg = rg[0, g.body_index("left_elbow_link")].T @ fg
        fi = ri[0, ig.body_index("l_elbow_bracket")].T @ fi
        theta_g1 = _signed_angle_about_y(fg, fi)          # G1 elbow angle that reaches the IGRIS zero forearm
        elbow_offset = -theta_g1
        # frame relation between G1 forearm (at that elbow angle) and IGRIS forearm: C = Ry(theta_g1)
        C = R.from_euler("y", theta_g1).as_matrix()
        twist = np.sign(float((C @ np.array([1.0, 0, 0])) @ np.array([0, 0, 1.0])))   # G1 x-axis vs IGRIS z-axis
        fwd = np.sign(float((C @ np.array([0, 0, 1.0])) @ np.array([1.0, 0, 0])))     # G1 z-axis vs IGRIS x-axis
        waist_axes = [ig.bodies[ig.body_index(n)].axis for n in ("waist_follower", "waist_frame", "torso")]
        wsign = float(np.sign(sum(a.sum() for a in waist_axes)))
        leg_g = pg[0, g.body_index("left_hip_pitch_link"), 2] - pg[0, g.body_index("left_ankle_roll_link"), 2]
        leg_i = pi[0, ig.body_index("l_hip_frame"), 2] - pi[0, ig.body_index("l_foot_original"), 2]

        def tilt(pos, tree, a, b):        # sagittal tilt of segment a->b about +y, measured from straight down
            v = pos[0, tree.body_index(b)] - pos[0, tree.body_index(a)]
            return _signed_angle_about_y(np.array([0.0, 0.0, -1.0]), np.array([v[0], 0.0, v[2]]))
        seg_g = (tilt(pg, g, "left_hip_pitch_link", "left_knee_link"), tilt(pg, g, "left_knee_link", "left_ankle_pitch_link"),
                 tilt(pg, g, "left_shoulder_pitch_link", "left_elbow_link"))
        seg_i = (tilt(pi, ig, "l_hip_frame", "l_lower_leg"), tilt(pi, ig, "l_lower_leg", "l_ankle_frame"),
                 tilt(pi, ig, "l_shoulder_frame", "l_elbow_bracket"))
        return cls(shoulder_tilt=float(sh[0]), hip_tilt=float(hip[1]), elbow_offset=float(elbow_offset),
                   waist_sign=wsign, wrist_twist_sign=float(twist), wrist_fwd_sign=float(fwd),
                   pelvis_scale=rb.IGRIS_PELVIS_HEIGHT / rb.G1_PELVIS_HEIGHT, leg_scale=float(leg_i / leg_g),
                   seg_tilt_g1=tuple(float(x) for x in seg_g), seg_tilt_igris=tuple(float(x) for x in seg_i))

    def segment_offsets(self):
        """Joint offsets (IGRIS side) that make the zero-pose *segment directions* coincide instead of the link frames.
        A +y hinge adds to the segment's zero tilt, so equal absolute tilt needs q_ig = q_g1 + (tilt0_g1 − tilt0_ig) for
        that segment, minus the offsets already applied upstream in the chain; the ankle cancels the sum (foot stays level)."""
        d = [g - i for i, g in zip(self.seg_tilt_igris, self.seg_tilt_g1)]     # thigh, shank, upper arm
        hip, knee = d[0], d[1] - d[0]
        return {"hip_pitch": hip, "knee_pitch": knee, "ankle_pitch": -(hip + knee), "shoulder_pitch": d[2]}


# ---------------------------------------------------------------- Euler helpers (branch chosen nearest a guess)
def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _euler_nearest(rot, seq, guess):
    """Both Tait-Bryan solutions of rot.as_euler(seq); per frame pick the one nearest `guess` (T,3)."""
    e1 = rot.as_euler(seq)
    e2 = np.stack([_wrap(e1[:, 0] + np.pi), np.pi - e1[:, 1], _wrap(e1[:, 2] + np.pi)], -1)
    e2[:, 1] = _wrap(e2[:, 1])
    d1 = np.abs(_wrap(e1 - guess)).sum(-1)
    d2 = np.abs(_wrap(e2 - guess)).sum(-1)
    return np.where((d2 < d1)[:, None], e2, e1)


def _rot(seq, *angles):
    return R.from_euler(seq, np.stack([np.asarray(a, float) for a in angles], -1))


# ---------------------------------------------------------------- codec
@dataclass
class Codec:
    mode: str = "exact"
    st: Structure = field(default_factory=Structure.from_assets)
    offsets: str = "frame"               # "frame": link frames coincide at zero | "segment": segment directions coincide
    stance: str = "foot"                 # "roll": copy hip roll | "foot": preserve lateral ankle position (hip-width compensation)
    stance_scale: float = 1.0            # target = stance_scale · (G1 ankle y): 1.0 = same absolute stance width as G1
    res_a: np.ndarray | None = None      # optional per-joint residual affine on the IGRIS side (data-fitted)
    res_b: np.ndarray | None = None

    def __post_init__(self):
        assert self.mode in MODES, self.mode
        self.A, self.b = self._build_linear(with_D=self.mode != "S")
        self.A_inv = np.linalg.inv(self.A)
        assert self.stance in ("roll", "foot"), self.stance
        self.stance_scale = float(self.stance_scale)
        self._seg_b = np.zeros(29)
        if self.offsets == "segment":
            for s in ("l", "r"):
                for jn, off in self.st.segment_offsets().items():
                    self._seg_b[rb.IGRIS_IDX[f"{s}_{jn}"]] = off
        if self.res_a is not None:
            self.res_a, self.res_b = np.asarray(self.res_a, float), np.asarray(self.res_b, float)
        self.ig_lim = igris_tree().joint_limits
        self.g1_lim = g1_tree().joint_limits

    @property
    def has_residual(self):
        return self.res_a is not None

    # ----- linear part: A = D · Σ · P
    def _build_linear(self, with_D=True):
        st = self.st
        P = np.zeros((29, 29))                       # scattering: IGRIS row <- G1 column
        for ig_name, g1_name in rb.IGRIS_TO_G1.items():
            P[rb.IGRIS_IDX[ig_name], rb.G1_IDX[g1_name]] = 1.0
        sign = np.ones(29)
        b = np.zeros(29)
        for n in ("waist_pitch", "waist_roll", "waist_yaw"):
            sign[rb.IGRIS_IDX[n]] = st.waist_sign
        seg = st.segment_offsets() if self.offsets == "segment" else {}
        for s in ("l", "r"):
            sign[rb.IGRIS_IDX[f"{s}_wrist_yaw"]] = st.wrist_twist_sign
            sign[rb.IGRIS_IDX[f"{s}_wrist_roll"]] = st.wrist_fwd_sign
            b[rb.IGRIS_IDX[f"{s}_elbow_pitch"]] = st.elbow_offset
            for jn, off in seg.items():
                b[rb.IGRIS_IDX[f"{s}_{jn}"]] += off
        D = np.eye(29)
        if with_D:
            for s, sgn in (("l", 1.0), ("r", -1.0)):
                th = sgn * st.shoulder_tilt                      # paper eq.(3): H = [[cos, 0], [±sin, 1]]
                p, y = rb.IGRIS_IDX[f"{s}_shoulder_pitch"], rb.IGRIS_IDX[f"{s}_shoulder_yaw"]
                D[p, p] = np.cos(th)
                D[y, p] = np.sin(th)
                al = st.hip_tilt                                  # roll/yaw mixing by the hip-roll link tilt
                r, yy = rb.IGRIS_IDX[f"{s}_hip_roll"], rb.IGRIS_IDX[f"{s}_hip_yaw"]
                D[r, r], D[r, yy] = np.cos(al), np.sin(al)
                D[yy, r], D[yy, yy] = -np.sin(al), np.cos(al)
        return D @ np.diag(sign) @ P, b

    # ----- public API (T,29) arrays, G1 = MuJoCo order, IGRIS = Newton DFS order
    def _decode_structural(self, q):
        lin = q @ self.A.T + self.b
        out = self._exact_groups(q, lin, forward=True) if self.mode == "exact" else lin
        if self.mode == "exact":
            out = out + self._seg_b           # segment offsets on IGRIS pitch joints (zero when offsets="frame")
        return out

    def _encode_structural(self, q):
        lin = (q - self.b) @ self.A_inv.T                      # b already carries the segment offsets
        return self._exact_groups(q - self._seg_b, lin, forward=False) if self.mode == "exact" else lin

    def decode(self, q_g1):
        q = np.atleast_2d(np.asarray(q_g1, float))
        out = self._decode_structural(q)
        if self.stance == "foot":
            from .stance import match_stance_igris
            out = match_stance_igris(out, q, self.stance_scale)
        return out * self.res_a + self.res_b if self.has_residual else out

    def encode(self, q_ig, iters=4):
        q = np.atleast_2d(np.asarray(q_ig, float))
        if self.has_residual:
            q = (q - self.res_b) / self.res_a
        if self.stance != "foot":
            return self._encode_structural(q)
        # The stance step replaced IGRIS hip roll / ankles; the structural inverse of the hip group needs the
        # *structural* roll (else it leaks into G1 hip pitch/yaw through the 10° mixing). Fixed-point iteration:
        # G1 <- structural⁻¹(IGRIS with structural roll) -> solve G1 roll/ankles from the foot -> structural roll.
        from .stance import match_stance_g1, STANCE_JOINTS_IGRIS
        q_mod = q.copy()
        for _ in range(iters):
            out = match_stance_g1(self._encode_structural(q_mod), q, self.stance_scale)
            q_mod = q.copy()
            q_mod[:, STANCE_JOINTS_IGRIS] = self._decode_structural(out)[:, STANCE_JOINTS_IGRIS]
        return out

    def decode_vel(self, qd_g1):
        return np.atleast_2d(np.asarray(qd_g1, float)) @ self.A.T

    def encode_vel(self, qd_ig):
        return np.atleast_2d(np.asarray(qd_ig, float)) @ self.A_inv.T

    def decode_root(self, root_pos, root_quat_xyzw):
        p = np.array(root_pos, float, copy=True)
        p *= self.st.pelvis_scale
        return p, np.asarray(root_quat_xyzw, float)

    def encode_root(self, root_pos, root_quat_xyzw):
        p = np.array(root_pos, float, copy=True)
        p /= self.st.pelvis_scale
        return p, np.asarray(root_quat_xyzw, float)

    # ----- whole-motion decode with ground / foot stabilisation (GMR-inspired, see ground.py)
    def decode_motion(self, q_g1, root_pos_g1, root_rot_xyzw, fps, xy_scale="leg", ground="track", foot_flat=True,
                      foot_lock="onset", vel_limit=3 * np.pi, clip=True, contact_h=0.02, contact_v=0.25, ramp=8,
                      post_ik_vel_limit=False, return_info=False):
        """G1 motion (dof, root) -> IGRIS motion (dof, root_pos, root_rot). Steps:
        decode joints -> [foot flat on source-contact frames] -> [velocity limit] -> [clip limits]
        -> root xy scaled by xy_scale ("leg": leg-length ratio, no sliding; "pelvis": pelvis-height ratio; float)
        -> root z: "leg"   = leg-length-ratio scaling of the G1 root height (uniform scaling, GMR; foot-depth corrected)
                   "track" = IGRIS lowest sole corner follows max(G1 lowest sole corner, 0) per frame,
                   "global" = one constant so the clip minimum touches the ground (GMR), "none" = pelvis scale
        -> [foot_lock: 6-dof leg IK — "source": both feet follow the leg-scaled G1 ankle trajectory (reachable by
            construction with ground="leg"); "onset": + stance foot pinned at its touch-down spot (zero sliding);
            None = off]."""
        from . import ground as G
        q_g1 = np.atleast_2d(np.asarray(q_g1, float))
        root_pos_g1 = np.asarray(root_pos_g1, float)
        root_rot = np.asarray(root_rot_xyzw, float)
        q = self.decode(q_g1)
        sole_g1 = G.g1_sole(q_g1, root_pos_g1, root_rot)
        contact = G.clean_contact(G.contact_from_source(sole_g1, fps, contact_h, contact_v), sole_g1.mean(2)[..., :2])
        if foot_flat:
            q = G.flatten_feet_on_contact(q, root_rot, contact, ramp)
        if vel_limit:                       # before the root/ground steps so that they see the final joint values
            q = G.velocity_limit(q, fps, vel_limit)
        if clip:
            q = self.clip_igris(q)
        s_xy = {"leg": self.st.leg_scale, "pelvis": self.st.pelvis_scale}.get(xy_scale, xy_scale)
        pos = np.array(root_pos_g1, float, copy=True)
        pos[:, :2] *= float(s_xy)
        if ground == "leg":
            from .contact_lock import foot_z_map
            pos[:, 2] = foot_z_map(pos[:, 2], self.st.leg_scale)      # same affine map as for the feet
        else:
            pos[:, 2] *= self.st.pelvis_scale
        if ground == "track":
            pos = G.root_z_track(q, pos, root_rot, np.maximum(sole_g1[..., 2].min(axis=(1, 2)), 0.0))
        elif ground == "global":
            pos = G.root_z_global(q, pos, root_rot)
        info = {}
        if foot_lock:
            from .contact_lock import track_feet
            from .fk import g1_tree
            gp, _ = g1_tree().fk(q_g1, root_pos_g1, root_rot[:, [3, 0, 1, 2]])
            g1_ankle = np.stack([gp[:, g1_tree().body_index(n)] for n in G.G1_FEET], 1)
            q, pos, info = track_feet(q, pos, root_rot, contact, g1_ankle, float(s_xy), mode=foot_lock, ramp=ramp)
            if post_ik_vel_limit:           # NOT default: a post-hoc rate limiter breaks the foot constraints
                q = G.velocity_limit(q, fps, vel_limit)
            # safety net: never penetrate — raise the root where the lowest sole corner is still below the ground
            low = G.igris_sole(q, pos, root_rot)[..., 2].min(axis=(1, 2))
            pos[:, 2] -= np.minimum(low, 0.0)
        if return_info:
            return q, pos, root_rot, contact, info
        return q, pos, root_rot, contact

    def clip_igris(self, q_ig):
        return np.clip(q_ig, self.ig_lim[:, 0], self.ig_lim[:, 1])

    # ----- exact closed-form blocks (waist, shoulders, hips, wrists)
    def _exact_groups(self, q_in, lin, forward):
        st = self.st
        if forward:
            lin = lin - self._seg_b           # group blocks are extracted without the segment offsets (added after)
        out = lin.copy()
        G, I = rb.G1_IDX, rb.IGRIS_IDX
        gi = lambda *names: [q_in[:, G[n]] for n in names]     # noqa: E731
        ii = lambda *names: [q_in[:, I[n]] for n in names]     # noqa: E731
        if forward:   # G1 -> IGRIS
            # waist: G1 Rz(Y)Rx(Rr)Ry(P) == IGRIS Ry(-p)Rx(-r)Rz(-y)
            Y, Rr, P = gi("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")
            cols = [I["waist_pitch"], I["waist_roll"], I["waist_yaw"]]
            e = _euler_nearest(_rot("ZXY", Y, Rr, P), "YXZ", st.waist_sign * lin[:, cols])
            out[:, cols] = st.waist_sign * e
            for s, S, sgn in (("l", "left", 1.0), ("r", "right", -1.0)):
                th = sgn * st.shoulder_tilt
                # shoulder: G1 Rx(θ)Ry(p)Rx(r−θ)Rz(y) == IGRIS Ry(p')Rx(r')Rz(y')
                p, r, y = gi(f"{S}_shoulder_pitch_joint", f"{S}_shoulder_roll_joint", f"{S}_shoulder_yaw_joint")
                cols = [I[f"{s}_shoulder_pitch"], I[f"{s}_shoulder_roll"], I[f"{s}_shoulder_yaw"]]
                Rm = _rot("x", np.full(len(p), th)) * _rot("YXZ", p, r - th, y)
                out[:, cols] = _euler_nearest(Rm, "YXZ", lin[:, cols])
                # hip: G1 Ry(p)Ry(α)Rx(r)Rz(y)Ry(−α) == IGRIS Ry(p')Rx(r')Rz(y')
                p, r, y = gi(f"{S}_hip_pitch_joint", f"{S}_hip_roll_joint", f"{S}_hip_yaw_joint")
                cols = [I[f"{s}_hip_pitch"], I[f"{s}_hip_roll"], I[f"{s}_hip_yaw"]]
                Rm = _rot("YXZ", p + st.hip_tilt, r, y) * _rot("y", np.full(len(p), -st.hip_tilt))
                out[:, cols] = _euler_nearest(Rm, "YXZ", lin[:, cols])
                # wrist: IGRIS R = C · [Rx(ρ)Ry(π)Rz(ψ)] · Cᵀ, C = Ry(−elbow_offset); IGRIS chain Rz(yaw)Rx(roll)Ry(pitch)
                ro, pi_, ya = gi(f"{S}_wrist_roll_joint", f"{S}_wrist_pitch_joint", f"{S}_wrist_yaw_joint")
                C = _rot("y", np.full(len(ro), -st.elbow_offset))
                Rm = C * _rot("XYZ", ro, pi_, ya) * C.inv()
                cols = [I[f"{s}_wrist_yaw"], I[f"{s}_wrist_roll"], I[f"{s}_wrist_pitch"]]
                out[:, cols] = _euler_nearest(Rm, "ZXY", lin[:, cols])
        else:         # IGRIS -> G1
            p, r, y = ii("waist_pitch", "waist_roll", "waist_yaw")
            cols = [G["waist_yaw_joint"], G["waist_roll_joint"], G["waist_pitch_joint"]]
            Rm = _rot("YXZ", st.waist_sign * p, st.waist_sign * r, st.waist_sign * y)   # IGRIS axes = waist_sign·(y,x,z)
            out[:, cols] = _euler_nearest(Rm, "ZXY", lin[:, cols])
            for s, S, sgn in (("l", "left", 1.0), ("r", "right", -1.0)):
                th = sgn * st.shoulder_tilt
                p, r, y = ii(f"{s}_shoulder_pitch", f"{s}_shoulder_roll", f"{s}_shoulder_yaw")
                cols = [G[f"{S}_shoulder_pitch_joint"], G[f"{S}_shoulder_roll_joint"], G[f"{S}_shoulder_yaw_joint"]]
                Rm = _rot("x", np.full(len(p), -th)) * _rot("YXZ", p, r, y)
                e = _euler_nearest(Rm, "YXZ", lin[:, cols] - np.array([0, th, 0]))
                out[:, cols] = e + np.array([0, th, 0])
                p, r, y = ii(f"{s}_hip_pitch", f"{s}_hip_roll", f"{s}_hip_yaw")
                cols = [G[f"{S}_hip_pitch_joint"], G[f"{S}_hip_roll_joint"], G[f"{S}_hip_yaw_joint"]]
                Rm = _rot("YXZ", p, r, y) * _rot("y", np.full(len(p), st.hip_tilt))
                e = _euler_nearest(Rm, "YXZ", lin[:, cols] + np.array([st.hip_tilt, 0, 0]))
                out[:, cols] = e - np.array([st.hip_tilt, 0, 0])
                ya, ro, pi_ = ii(f"{s}_wrist_yaw", f"{s}_wrist_roll", f"{s}_wrist_pitch")
                C = _rot("y", np.full(len(ya), -st.elbow_offset))
                Rm = C.inv() * _rot("ZXY", ya, ro, pi_) * C
                cols = [G[f"{S}_wrist_roll_joint"], G[f"{S}_wrist_pitch_joint"], G[f"{S}_wrist_yaw_joint"]]
                out[:, cols] = _euler_nearest(Rm, "XYZ", lin[:, cols])
        return out

    # ----- serialisation
    def to_dict(self):
        return {
            "format": "any2any-g1-igris/1", "mode": self.mode, "offsets": self.offsets,
            "stance": self.stance, "stance_scale": self.stance_scale,
            "source": {"robot": "unitree_g1", "joints": list(rb.G1_JOINTS), "asset": str(rb.G1_MJCF)},
            "target": {"robot": "igris_c", "joints": list(rb.IGRIS_JOINTS),
                       "joints_mjcf": [rb.IGRIS_MJCF_NAME[n] for n in rb.IGRIS_JOINTS], "asset": str(rb.IGRIS_URDF)},
            "structure": self.st.__dict__,
            "correspondence": rb.IGRIS_TO_G1,
            "A": self.A.tolist(), "b": self.b.tolist(),
            "root": {"xy_scale": self.st.pelvis_scale, "z_scale": self.st.pelvis_scale},
            "residual": None if not self.has_residual else {"a": self.res_a.tolist(), "b": self.res_b.tolist()},
        }

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), indent=1))

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text())
        res = d.get("residual") or {}
        st = {k: (tuple(v) if isinstance(v, list) else v) for k, v in d["structure"].items()}
        return cls(mode=d["mode"], st=Structure(**st), offsets=d.get("offsets", "frame"),
                   stance=d.get("stance", "roll"), stance_scale=d.get("stance_scale", 1.0), res_a=res.get("a"), res_b=res.get("b"))
