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


def convert_dict(d, codec, clip_limits=True):
    q = codec.decode(np.asarray(d["dof_pos"], float))
    if clip_limits:
        q = codec.clip_igris(q)
    root_pos, root_rot = codec.decode_root(np.asarray(d["root_pos"], float), np.asarray(d["root_rot"], float))
    return {
        "fps": float(d["fps"]), "root_pos": root_pos, "root_rot": root_rot, "dof_pos": q,
        "local_body_pos": igris_tree().local_body_pos(q, rb.IGRIS_TARGET_LINKS).astype(np.float32),
        "link_body_list": list(rb.IGRIS_LINK_BODY_LIST),
        "codec": {"format": "any2any-g1-igris/1", "mode": codec.mode, "residual": codec.has_residual},
    }


def convert_file(src, dst, codec, clip_limits=True):
    with open(src, "rb") as f:
        d = pickle.load(f)
    out = convert_dict(d, codec, clip_limits)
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
    ap.add_argument("--codec", default="codec/phi_g1_to_igris_exact.json")
    ap.add_argument("--no_clip", action="store_true")
    a = ap.parse_args()
    codec = Codec.load(a.codec)
    if a.in_dir:
        srcs = sorted(Path(a.in_dir).glob("*.pkl"))
        for s in srcs:
            convert_file(s, Path(a.out_dir) / s.name, codec, not a.no_clip)
        print(f"converted {len(srcs)} files -> {a.out_dir}")
    else:
        out = convert_file(a.src, a.dst, codec, not a.no_clip)
        print(f"{a.src} -> {a.dst}: {len(out['dof_pos'])} frames")


if __name__ == "__main__":
    main()
