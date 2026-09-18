"""Dependency-free forward kinematics for MJCF (G1) and URDF (IGRIS-C) trees.

A KinematicTree is a DFS-ordered list of bodies. Each body has a fixed transform relative to its
parent (pos, quat wxyz) and at most one hinge joint (axis in the body frame, applied *after* the fixed
transform, as in MuJoCo / URDF child-frame convention). Fixed URDF joints become bodies without a hinge.

Conventions: quaternions wxyz internally (pkl root_rot is xyzw — convert at the boundary).
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R


@dataclass
class Body:
    name: str
    parent: int                    # index into tree.bodies, -1 for root
    pos: np.ndarray                # (3,) offset in parent frame
    quat: np.ndarray               # (4,) wxyz orientation in parent frame
    joint: str | None = None       # hinge joint name
    axis: np.ndarray | None = None # (3,) in body frame
    limits: tuple | None = None    # (lo, hi)


@dataclass
class KinematicTree:
    bodies: list = field(default_factory=list)

    @property
    def body_names(self):
        return [b.name for b in self.bodies]

    @property
    def joint_names(self):
        return [b.joint for b in self.bodies if b.joint is not None]

    @property
    def joint_limits(self):
        return np.array([b.limits for b in self.bodies if b.joint is not None], dtype=np.float64)

    def body_index(self, name):
        return self.body_names.index(name)

    def fk(self, dof, root_pos=None, root_quat_wxyz=None):
        """dof (T,J) in self.joint_names order -> (pos (T,B,3), rotmat (T,B,3,3)) in world frame.

        root_pos/root_quat default to identity (then results are root-frame = local_body_pos)."""
        dof = np.atleast_2d(np.asarray(dof, dtype=np.float64))
        T, J = dof.shape
        assert J == len(self.joint_names), f"dof {J} != joints {len(self.joint_names)}"
        B = len(self.bodies)
        pos = np.zeros((T, B, 3))
        rot = np.zeros((T, B, 3, 3))
        rp = np.zeros((T, 3)) if root_pos is None else np.broadcast_to(np.asarray(root_pos, float), (T, 3))
        if root_quat_wxyz is None:
            rr = np.broadcast_to(np.eye(3), (T, 3, 3))
        else:
            q = np.broadcast_to(np.asarray(root_quat_wxyz, float), (T, 4))
            rr = R.from_quat(q[:, [1, 2, 3, 0]]).as_matrix()
        j = 0
        for i, b in enumerate(self.bodies):
            if b.parent < 0:
                pos[:, i] = rp
                rot[:, i] = rr
                continue
            pp, pr = pos[:, b.parent], rot[:, b.parent]
            fixed = R.from_quat(b.quat[[1, 2, 3, 0]]).as_matrix()
            pos[:, i] = pp + np.einsum("tij,j->ti", pr, b.pos)
            r_i = pr @ fixed
            if b.joint is not None:
                hinge = R.from_rotvec(np.outer(dof[:, j], b.axis)).as_matrix()
                r_i = r_i @ hinge
                j += 1
            rot[:, i] = r_i
        return pos, rot

    def local_body_pos(self, dof, names_or_map):
        """Root-relative positions in the root frame, for a list of body names or (name, src_body, offset)."""
        pos, rot = self.fk(dof)
        out = []
        for item in names_or_map:
            if isinstance(item, str):
                src, off = item, None
            else:
                _, src, off = item
            i = self.body_index(src)
            p = pos[:, i]
            if off is not None:
                p = p + np.einsum("tij,j->ti", rot[:, i], np.asarray(off, float))
            out.append(p)
        return np.stack(out, axis=1)


# ---------------------------------------------------------------- MJCF (G1)
def _f(s, n, default=None):
    if s is None:
        return np.array(default, dtype=np.float64)
    return np.array([float(x) for x in s.split()], dtype=np.float64)


def load_mjcf(path) -> KinematicTree:
    root = ET.parse(str(path)).getroot()
    tree = KinematicTree()

    def walk(elem, parent):
        b = Body(elem.get("name"), parent, _f(elem.get("pos"), 3, [0, 0, 0]), _f(elem.get("quat"), 4, [1, 0, 0, 0]))
        joints = elem.findall("joint")
        hinges = [j for j in joints if j.get("type", "hinge") == "hinge"]
        assert len(hinges) <= 1, f"{b.name}: multiple hinges unsupported"
        if hinges:
            j = hinges[0]
            b.joint = j.get("name")
            b.axis = _f(j.get("axis"), 3, [0, 0, 1])
            b.axis = b.axis / np.linalg.norm(b.axis)
            rng = j.get("range")
            b.limits = tuple(float(x) for x in rng.split()) if rng else (-np.inf, np.inf)
        if parent < 0:
            b.pos[:] = 0.0            # free-base root: world pose supplied at FK time
        tree.bodies.append(b)
        idx = len(tree.bodies) - 1
        for c in elem.findall("body"):
            walk(c, idx)

    wb = root.find("worldbody")
    tops = wb.findall("body")
    assert len(tops) == 1, "expected a single root body"
    walk(tops[0], -1)
    return tree


# ---------------------------------------------------------------- URDF (IGRIS-C)
def load_urdf(path) -> KinematicTree:
    """DFS over URDF; children visited in joint file order (matches Newton's joint/dof ordering)."""
    root = ET.parse(str(path)).getroot()
    joints = root.findall("joint")
    children = {}
    for j in joints:
        children.setdefault(j.find("parent").get("link"), []).append(j)
    link_names = [l.get("name") for l in root.findall("link")]
    child_links = {j.find("child").get("link") for j in joints}
    roots = [l for l in link_names if l not in child_links]
    assert len(roots) == 1, roots
    tree = KinematicTree()
    tree.bodies.append(Body(roots[0], -1, np.zeros(3), np.array([1.0, 0, 0, 0])))

    def walk(link, parent):
        for j in children.get(link, []):
            o = j.find("origin")
            xyz = _f(o.get("xyz") if o is not None else None, 3, [0, 0, 0])
            rpy = _f(o.get("rpy") if o is not None else None, 3, [0, 0, 0])
            q = R.from_euler("xyz", rpy).as_quat()[[3, 0, 1, 2]]
            b = Body(j.find("child").get("link"), parent, xyz, q)
            if j.get("type") in ("revolute", "continuous"):
                b.joint = j.get("name")
                ax = j.find("axis")
                b.axis = _f(ax.get("xyz") if ax is not None else None, 3, [1, 0, 0])
                b.axis = b.axis / np.linalg.norm(b.axis)
                lim = j.find("limit")
                b.limits = ((float(lim.get("lower", "-inf")), float(lim.get("upper", "inf"))) if lim is not None
                            else (-np.inf, np.inf))
            elif j.get("type") != "fixed":
                raise ValueError(f"unsupported joint type {j.get('type')} ({j.get('name')})")
            tree.bodies.append(b)
            walk(b.name, len(tree.bodies) - 1)

    walk(roots[0], 0)
    return tree


_CACHE = {}


def g1_tree():
    from .robots import G1_MJCF, G1_JOINTS
    if "g1" not in _CACHE:
        t = load_mjcf(G1_MJCF)
        assert tuple(t.joint_names) == G1_JOINTS, t.joint_names
        _CACHE["g1"] = t
    return _CACHE["g1"]


def igris_tree():
    from .robots import IGRIS_URDF, IGRIS_JOINTS
    if "igris" not in _CACHE:
        t = load_urdf(IGRIS_URDF)
        assert tuple(t.joint_names) == IGRIS_JOINTS, t.joint_names
        _CACHE["igris"] = t
    return _CACHE["igris"]
