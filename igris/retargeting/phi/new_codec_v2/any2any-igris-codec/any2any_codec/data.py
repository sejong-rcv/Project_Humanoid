"""Loading frame-aligned (G1, IGRIS-C) motion pairs from the bones dataset."""
from __future__ import annotations

import json
import pickle
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import robots as rb


@dataclass
class Pair:
    name: str
    fps: float
    q_g1: np.ndarray            # (T,29)
    q_ig: np.ndarray            # (T,29)
    root_g1: np.ndarray         # (T,3)
    root_ig: np.ndarray
    rot_g1: np.ndarray          # (T,4) xyzw
    rot_ig: np.ndarray
    lbp_ig: np.ndarray          # (T,34,3) root-frame body positions (GT)
    lbp_g1: np.ndarray          # (T,30,3)
    rank: int | None = None

    @property
    def T(self):
        return len(self.q_g1)


def load_pkl(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def load_pair(g1_path, ig_path, name=None, rank=None) -> Pair | None:
    try:
        g, i = load_pkl(g1_path), load_pkl(ig_path)
    except Exception:
        return None
    if len(g["dof_pos"]) != len(i["dof_pos"]) or g["dof_pos"].shape[1] != 29 or i["dof_pos"].shape[1] != 29:
        return None
    if list(i["link_body_list"]) != list(rb.IGRIS_LINK_BODY_LIST) or list(g["link_body_list"]) != list(rb.G1_LINK_BODY_LIST):
        return None
    return Pair(name or Path(ig_path).stem, float(i["fps"]), np.asarray(g["dof_pos"], float), np.asarray(i["dof_pos"], float),
                np.asarray(g["root_pos"], float), np.asarray(i["root_pos"], float),
                np.asarray(g["root_rot"], float), np.asarray(i["root_rot"], float),
                np.asarray(i["local_body_pos"], float), np.asarray(g["local_body_pos"], float), rank)


def load_pair10(root=rb.PAIR10_DIR):
    man = json.loads((root / "manifest.json").read_text())
    out = []
    for m in man["motions"]:
        p = load_pair(root / "unitree_g1" / m["name"], root / "igris_c" / m["name"], m["name"][:-4], m["rank"])
        if p is not None:
            out.append(p)
    return out


def sample_big(n, seed=0, exclude=(), root=rb.DATASET_ROOT, max_frames=3000):
    """Random n clips (by name) present in both g1_retargeted and igris_retargeted, skipping `exclude` names."""
    ig_dir, g1_dir = root / "igris_retargeted", root / "g1_retargeted"
    names = sorted(p.name for p in ig_dir.glob("*.pkl"))
    rng = random.Random(seed)
    rng.shuffle(names)
    out = []
    for nm in names:
        if nm[:-4] in exclude or not (g1_dir / nm).exists():
            continue
        p = load_pair(g1_dir / nm, ig_dir / nm, nm[:-4])
        if p is None:
            continue
        if p.T > max_frames:      # keep evaluation cost bounded; long idle clips add little
            sl = slice(0, max_frames)
            p = Pair(p.name, p.fps, p.q_g1[sl], p.q_ig[sl], p.root_g1[sl], p.root_ig[sl], p.rot_g1[sl], p.rot_ig[sl],
                     p.lbp_ig[sl], p.lbp_g1[sl])
        out.append(p)
        if len(out) == n:
            break
    return out


def concat(pairs, attr):
    return np.concatenate([getattr(p, attr) for p in pairs], axis=0)
