"""Convert a G1 motion pkl (bones schema) into an IGRIS-C motion pkl with the codec.

    python -m any2any_codec.convert --codec codec/phi_g1_to_igris_exact.json in_g1.pkl out_igris.pkl
    python -m any2any_codec.convert --codec ... --in_dir g1_dir --out_dir igris_dir

Output schema matches the dataset: fps, root_pos, root_rot (xyzw), dof_pos (29, Newton DFS order),
local_body_pos (T,34,3) via FK, link_body_list.
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np

from . import robots as rb
from .codec import Codec
from .fk import igris_tree


def convert_dict(d, codec, clip_limits=True, ground=True, **kw):
    """ground=True runs the GMR-inspired motion pipeline (foot flat on contact, velocity limit, leg-ratio xy,
    ground-tracking root z); ground=False is the plain per-frame codec + pelvis-scaled root."""
    if ground:
        q, root_pos, root_rot, contact = codec.decode_motion(np.asarray(d["dof_pos"], float), np.asarray(d["root_pos"], float),
                                                             np.asarray(d["root_rot"], float), float(d["fps"]), clip=clip_limits, **kw)
    else:
        q = codec.decode(np.asarray(d["dof_pos"], float))
        if clip_limits:
            q = codec.clip_igris(q)
        root_pos, root_rot = codec.decode_root(np.asarray(d["root_pos"], float), np.asarray(d["root_rot"], float))
        contact = None
    out = {
        "fps": float(d["fps"]), "root_pos": root_pos, "root_rot": root_rot, "dof_pos": q,
        "local_body_pos": igris_tree().local_body_pos(q, rb.IGRIS_TARGET_LINKS).astype(np.float32),
        "link_body_list": list(rb.IGRIS_LINK_BODY_LIST),
        "codec": {"format": "any2any-g1-igris/1", "mode": codec.mode, "stance": codec.stance, "residual": codec.has_residual,
                  "ground_pipeline": bool(ground)},
    }
    if contact is not None:
        out["foot_contact"] = contact.astype(np.uint8)
    return out


def convert_file(src, dst, codec, clip_limits=True, ground=True):
    with open(src, "rb") as f:
        d = pickle.load(f)
    out = convert_dict(d, codec, clip_limits, ground)
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "wb") as f:
        pickle.dump(out, f)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", nargs="?")
    ap.add_argument("dst", nargs="?")
    ap.add_argument("--in_dir")
    ap.add_argument("--out_dir")
    ap.add_argument("--codec", default="codec/phi_g1_to_igris_exact_foot.json")
    ap.add_argument("--no_clip", action="store_true")
    ap.add_argument("--no_ground", action="store_true", help="skip the ground/foot stabilisation pipeline")
    a = ap.parse_args()
    codec = Codec.load(a.codec)
    if a.in_dir:
        srcs = sorted(Path(a.in_dir).glob("*.pkl"))
        for s in srcs:
            convert_file(s, Path(a.out_dir) / s.name, codec, not a.no_clip, not a.no_ground)
        print(f"converted {len(srcs)} files -> {a.out_dir}")
    else:
        out = convert_file(a.src, a.dst, codec, not a.no_clip, not a.no_ground)
        print(f"{a.src} -> {a.dst}: {len(out['dof_pos'])} frames")


if __name__ == "__main__":
    main()
