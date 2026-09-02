#!/usr/bin/env python3
"""Convert our pelvis-retargeted IGRIS-C motions -> SONIC motion-lib PKL format.

Source (GMR pelvis retarget, one PKL per clip)::

    {fps: float,
     root_pos:        (T, 3)      float,   # world root translation
     root_rot:        (T, 4)      float,   # WXYZ (MuJoCo convention)
     dof_pos:         (T, 29)     float,   # MuJoCo joint order (= MJCF DFS order)
     local_body_pos:  (T, 34, 3)  float,   # root-relative body pos (validation only)
     link_body_list:  [34 names]}          # == MJCF body DFS order

SONIC motion-lib entry (single-item dict ``{motion_key: entry}`` per PKL; the
loader keys each motion by the *file basename*, takes ``dict.values()[0]`` and
reads only ``root_trans_offset`` / ``pose_aa`` / ``fps`` for the robot-FK path --
verified in gear_sonic/utils/motion_lib/motion_lib_base.py:load_motion_with_skeleton)::

    root_trans_offset: (T, 3)      float32  # = source root_pos (world)
    pose_aa:           (T, 34, 3)  float32  # axis-angle per body (see below)
    dof:               (T, 29)     float32  # raw source dof (mujoco order); NOT read by loader
    root_rot:          (T, 4)      float32  # XYZW (scipy); NOT read by loader
    smpl_joints:       (T, 24, 3)  float32  # placeholder zeros; see note below
    fps:               float

pose_aa semantics (verified against Humanoid_Batch.fk_batch, geometry match 7e-7):
    * index 0            = root orientation as rotvec (scipy Rotation.as_rotvec)
    * index b (1..33)    = that body's local hinge rotation as axis-angle
                           = joint_axis * dof   (signed MJCF/mujoco axis)
                         = [0,0,0] for the 4 jointless bodies
                           (Left_Hand, Right_Hand, Link_Neck_Yaw, Link_Neck_Pitch)
    The loader recovers dof internally as pose_aa.sum(-1)[actuated_bodies], which
    canonicalizes each angle to the *positive* axis direction -- this matches an
    Isaac Lab USD import of the same MJCF, so no per-joint sign fixup is needed.
    The 3 negative-axis waist joints therefore have loader-dof = -source_dof,
    which is the correct convention (do NOT "fix" it).

smpl_joints note: the motion-lib loads SMPL joints for its SMPL encoder from a
    SEPARATE ``smpl_motion_file`` keyed by clip name, NOT from this entry field
    (motion_lib_base.py reads curr_smpl_data["smpl_joints"], never entry["smpl_joints"]).
    We therefore ship a documented zeros placeholder here, which the robot/g1
    encoder path tolerates fully. Building the real SMPL-joint file requires the
    SMPL-X body model + AMASS params and is a separate artifact (out of scope).

Run in the ``gmr`` conda env (mujoco/numpy/scipy/joblib). No Isaac, no GPU.
"""
from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path

import joblib
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

HERE = Path(__file__).resolve().parent
IGRIS = HERE.parent  # .../Project_Humanoid/igris
DEFAULT_MJCF = IGRIS / "retargeting/GMR/assets/robros_igris_c_v2_pelvis/igris_c_v2_pelvis.xml"
DEFAULT_INPUTS = [
    IGRIS / "retargeting/phi/igris",
    IGRIS / "retargeting/retargeted_pelvis",
]
DEFAULT_OUTPUT = IGRIS / "retargeting/sonic_motions/igris_c"

NUM_DOF = 29
NUM_BODIES = 34  # base_link + 29 jointed + 4 jointless (2 hands, neck yaw/pitch)


def mjcf_dof_spec(mjcf_path):
    """Per-joint (pose_aa body index, signed unit axis, dof column) from the MJCF.

    Uses MuJoCo as the source of truth for body/joint order and axes -- validated
    to equal Humanoid_Batch's parse (body_names, dof_axis) exactly.

    Returns:
        n_bodies: number of bodies excluding the world body (= pose_aa dim 1).
        specs: list of (body_idx0, axis(3,), dof_col) for each non-free joint,
               ordered by dof column (= mujoco joint order = source dof_pos order).
    """
    m = mujoco.MjModel.from_xml_path(str(mjcf_path))
    n_bodies = m.nbody - 1  # drop world body (id 0)
    specs = []
    dof_col = 0
    for j in range(m.njnt):
        if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            continue
        body_idx0 = int(m.jnt_bodyid[j]) - 1  # pose_aa index (base_link -> 0)
        axis = np.asarray(m.jnt_axis[j], dtype=np.float32).copy()
        specs.append((body_idx0, axis, dof_col))
        dof_col += 1
    assert dof_col == NUM_DOF, f"expected {NUM_DOF} hinge joints, got {dof_col}"
    assert n_bodies == NUM_BODIES, f"expected {NUM_BODIES} bodies, got {n_bodies}"
    return n_bodies, specs


def convert_sequence(src: dict, specs, n_bodies: int, quat_order: str = "wxyz") -> dict:
    """Convert one source pelvis-retarget dict to a SONIC motion-lib entry."""
    root_pos = np.asarray(src["root_pos"], dtype=np.float32)          # (T,3) world
    # quat_order: producers differ — soma_to_gmr-era inputs store wxyz, retarget_shard (GMR pelvis
    # batch) stores xyzw. Feeding xyzw through the wxyz swap double-swaps the root orientation and the
    # output FKs to folded-leg garbage (found 0831: igris_c_v15_bend ee_body_pos 0.95 at spawn).
    root_rot_wxyz = np.asarray(src["root_rot"], dtype=np.float64)     # (T,4) in `quat_order`
    dof = np.asarray(src["dof_pos"], dtype=np.float32)                # (T,29) mj order
    T = root_pos.shape[0]
    assert dof.shape == (T, NUM_DOF), f"dof shape {dof.shape}"
    assert root_rot_wxyz.shape == (T, 4)

    # scipy uses xyzw; source stores wxyz -> reorder for both rotvec and entry root_rot.
    if quat_order == "wxyz":
        root_rot_xyzw = root_rot_wxyz[:, [1, 2, 3, 0]]
    else:  # already xyzw
        root_rot_xyzw = root_rot_wxyz
    root_rotvec = R.from_quat(root_rot_xyzw).as_rotvec().astype(np.float32)  # (T,3)

    pose_aa = np.zeros((T, n_bodies, 3), dtype=np.float32)
    pose_aa[:, 0, :] = root_rotvec
    for body_idx0, axis, dof_col in specs:
        pose_aa[:, body_idx0, :] = axis[None, :] * dof[:, dof_col : dof_col + 1]

    return {
        "root_trans_offset": root_pos,                                # (T,3) f32
        "pose_aa": pose_aa,                                           # (T,34,3) f32  <- FK reference
        "dof": dof,                                                   # (T,29) f32  raw mj (unused by loader)
        "root_rot": root_rot_xyzw.astype(np.float32),                # (T,4) xyzw   (unused by loader)
        "smpl_joints": np.zeros((T, 24, 3), dtype=np.float32),       # placeholder (see module docstring)
        "fps": float(src["fps"]),
    }


def assert_entry(entry: dict, key: str):
    """Cheap schema check on a converted entry (runs at convert time)."""
    T = entry["root_trans_offset"].shape[0]
    assert entry["root_trans_offset"].shape == (T, 3)
    assert entry["pose_aa"].shape == (T, NUM_BODIES, 3)
    assert entry["dof"].shape == (T, NUM_DOF)
    assert entry["root_rot"].shape == (T, 4)
    assert entry["smpl_joints"].shape == (T, 24, 3)
    for f in ("root_trans_offset", "pose_aa", "dof", "root_rot"):
        assert entry[f].dtype == np.float32, f"{key}:{f} dtype {entry[f].dtype}"
        assert np.isfinite(entry[f]).all(), f"{key}:{f} has non-finite values"
    assert entry["fps"] > 0, f"{key}: bad fps {entry['fps']}"


def unique_key(src_path: Path, roots) -> str:
    """Filename-safe unique motion key from the source path (loader keys by basename,
    so keys must be globally unique across nested subdirs)."""
    for root in roots:
        try:
            rel = src_path.resolve().relative_to(Path(root).resolve())
            return str(rel.with_suffix("")).replace(os.sep, "__")
        except ValueError:
            continue
    return src_path.stem


def iter_source_pkls(inputs):
    for inp in inputs:
        inp = Path(inp)
        if inp.is_file() and inp.suffix == ".pkl":
            yield inp
        elif inp.is_dir():
            for f in sorted(glob.glob(str(inp / "**" / "*.pkl"), recursive=True)):
                yield Path(f)


def main():
    ap = argparse.ArgumentParser(description="pelvis-retarget PKL -> SONIC motion-lib PKL")
    ap.add_argument("--input", nargs="*", default=[str(p) for p in DEFAULT_INPUTS],
                    help="source PKL dirs/files (pelvis retarget)")
    ap.add_argument("--output", default=str(DEFAULT_OUTPUT), help="output dir for SONIC PKLs")
    ap.add_argument("--mjcf", default=str(DEFAULT_MJCF), help="FK MJCF (joint axes/order)")
    ap.add_argument("--root-quat-order", choices=["wxyz", "xyzw"], default="wxyz",
                    help="source root_rot convention (retarget_shard outputs xyzw)")
    ap.add_argument("--fk-check", type=int, default=0,
                    help="run real Humanoid_Batch.fk_batch geometry check on first N clips")
    args = ap.parse_args()

    n_bodies, specs = mjcf_dof_spec(args.mjcf)
    roots = [p for p in args.input if Path(p).is_dir()]
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    srcs = list(iter_source_pkls(args.input))
    print(f"MJCF {args.mjcf}: {n_bodies} bodies, {NUM_DOF} dof")
    print(f"Found {len(srcs)} source clips -> {out_dir}")

    keys_seen, converted, skipped = {}, 0, []
    for src_path in srcs:
        key = unique_key(src_path, roots)
        if key in keys_seen:
            skipped.append((str(src_path), f"duplicate key {key} (also {keys_seen[key]})"))
            continue
        try:
            src = joblib.load(src_path)
            entry = convert_sequence(src, specs, n_bodies, quat_order=args.root_quat_order)
            assert_entry(entry, key)
        except Exception as e:  # noqa: BLE001
            skipped.append((str(src_path), repr(e)))
            continue
        joblib.dump({key: entry}, out_dir / f"{key}.pkl", compress=3)
        keys_seen[key] = str(src_path)
        converted += 1

    print(f"\nConverted {converted}/{len(srcs)} clips; skipped {len(skipped)}")
    for p, why in skipped:
        print(f"  SKIP {p}: {why}")

    if args.fk_check:
        fk_check(list(keys_seen.items())[: args.fk_check], out_dir, args.mjcf, specs)


def fk_check(items, out_dir, mjcf, specs):
    """Round-trip converted PKLs through the *real* SONIC FK and compare body
    positions to the source local_body_pos. Stubs open3d (mesh loading is only
    used for fix_height != no_fix and is irrelevant to FK geometry)."""
    import sys
    import types

    if "open3d" not in sys.modules:
        o3d = types.ModuleType("open3d")
        io = types.ModuleType("open3d.io")
        io.read_triangle_mesh = lambda *a, **k: None
        o3d.io = io
        sys.modules["open3d"], sys.modules["open3d.io"] = o3d, io

    import omegaconf
    import torch

    mjcf = Path(mjcf)
    cfg = omegaconf.OmegaConf.create(
        {"asset": {"assetRoot": str(mjcf.parent) + "/", "assetFileName": mjcf.name,
                   "urdfFileName": ""}, "extend_config": []}
    )
    from gear_sonic.utils.motion_lib import torch_humanoid_batch as thb

    hb = thb.Humanoid_Batch(cfg)
    print("\n[fk-check] real fk_batch geometry vs source local_body_pos:")
    for key, src_path in items:
        entry = next(iter(joblib.load(out_dir / f"{key}.pkl").values()))
        src = joblib.load(src_path)
        pose_aa = torch.from_numpy(entry["pose_aa"])[None].float()
        trans = torch.from_numpy(entry["root_trans_offset"])[None].float()
        mp = hb.fk_batch(pose_aa, trans, return_full=True, fps=entry["fps"],
                         target_fps=entry["fps"], interpolate_data=False)
        gt = mp["global_translation"][0].numpy()
        rr = R.from_quat(entry["root_rot"]).as_matrix()  # entry root_rot is xyzw
        rel = np.einsum("tij,tbj->tbi", np.transpose(rr, (0, 2, 1)), gt - gt[:, 0:1])
        err = np.abs(rel - np.asarray(src["local_body_pos"])).max()
        print(f"  {key[:60]:60s} bodypos maxerr={err:.2e}  {'OK' if err < 1e-4 else 'FAIL'}")


if __name__ == "__main__":
    main()
