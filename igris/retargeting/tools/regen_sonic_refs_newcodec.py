"""Regenerate SONIC-format IGRIS reference motions from G1 clips via the user's NEW any2any codec.

The soma-retargeted IGRIS references have a pathologically narrow 7.8cm stance (an artifact of the old
data-fit codec's hip_yaw offset + soma IK) that no controller can hold -> feet slide out -> foot_pos
termination -> 0% survival. This rebuilds the references G1-consistently: each G1 pair-corpus clip is
decoded through the new structural codec (exact) into IGRIS joint space (12cm stance), then packaged in
the SONIC motion_lib schema.

Schema (validated against the existing refs, reconstruction err 9.5e-7):
  {root_trans_offset (T,3), pose_aa (T,34,3), dof (T,29 igris_c.xml order), root_rot (T,4 xyzw),
   smpl_joints (T,24,3 zeros), fps}
  pose_aa[0] = rotvec(root_rot); pose_aa[b] = joint_axis[b] * dof[joint_of[b]]; welded bodies = 0.
  The joint->body map + axes come from poseaa_map.npz (extracted from the existing refs).

Run in the `gmr` conda env.
"""
import os
import pickle
import sys

import joblib
import numpy as np
from scipy.spatial import transform

IG = "/home/rcv/workspace/Project_Humanoid/igris"
CODEC_DIR = f"{IG}/retargeting/phi/new_codec/any2any-igris-codec"
sys.path.insert(0, CODEC_DIR)
sys.path.insert(0, f"{IG}/retargeting/tools")
import mujoco  # noqa: E402
import motion_common as mc  # noqa: E402
from any2any_codec import fk, robots  # noqa: E402

# bypass the codec's hardcoded URDF (decode needs only the prebuilt A + geometry)
class _Dummy:
    joint_limits = np.stack([np.full(29, -np.pi), np.full(29, np.pi)], 1)
fk._CACHE["igris"] = _Dummy()
fk._CACHE["g1"] = _Dummy()
from any2any_codec.codec import Codec  # noqa: E402

MAP = np.load("/home/rcv/.claude/jobs/e96e0320/tmp/poseaa_map.npz")
BODY_TO_JOINT = MAP["body_to_joint"]          # (34,) -1 for root+welded
BODY_AXIS = MAP["body_axis"]                   # (34,3)
NUM_BODIES = int(MAP["num_bodies"])            # 34


def build_pose_aa(dof_mjcf, root_rot_xyzw):
    """dof in igris_c.xml order (T,29), root_rot xyzw -> pose_aa (T,34,3)."""
    T = len(dof_mjcf)
    pa = np.zeros((T, NUM_BODIES, 3), dtype=np.float32)
    pa[:, 0, :] = transform.Rotation.from_quat(root_rot_xyzw).as_rotvec()
    for b in range(1, NUM_BODIES):
        j = int(BODY_TO_JOINT[b])
        if j >= 0:
            pa[:, b, :] = dof_mjcf[:, j][:, None] * BODY_AXIS[b][None, :]
    return pa


def main():
    variant = sys.argv[1] if len(sys.argv) > 1 else "exact"
    out_dir = sys.argv[2] if len(sys.argv) > 2 else f"{IG}/retargeting/sonic_motions/igris_c_newcodec"
    os.makedirs(out_dir, exist_ok=True)
    phi = Codec.load(f"{CODEC_DIR}/codec/phi_g1_to_igris_{variant}.json")

    # g1 pkl cols -> robots.G1_JOINTS order
    g1m = mujoco.MjModel.from_xml_path(f"{IG}/retargeting/GMR/assets/unitree_g1/g1_mocap_29dof_with_hands.xml")
    g1_names = mc.mjcf_joint_names(g1m)
    g1_col = [g1_names.index(n) for n in robots.G1_JOINTS]

    # new-codec IGRIS_JOINTS order -> igris_c.xml (ref dof) order, by MJCF name
    igref = mujoco.MjModel.from_xml_path(f"{IG}/GR00T-WholeBodyControl/gear_sonic/data/assets/robot_description/mjcf/igris_c.xml")
    ref_names = mc.mjcf_joint_names(igref)                 # 29, igris_c.xml order
    dec_to_ref = [robots.IGRIS_JOINTS.index({v: k for k, v in robots.IGRIS_MJCF_NAME.items()}[n]) for n in ref_names]

    import glob
    g1_pkls = sorted(glob.glob(f"{IG}/retargeting/phi/g1/**/*.pkl", recursive=True))
    n = 0
    for gp in g1_pkls:
        rel = os.path.relpath(gp, f"{IG}/retargeting/phi/g1").replace("/", "__").replace(".pkl", "")
        try:
            g1 = pickle.load(open(gp, "rb"))
        except Exception:
            continue
        q_g1 = np.asarray(g1["dof_pos"], float)[:, g1_col]        # (T,29) G1_JOINTS order
        q_ig = phi.decode(q_g1)[:, dec_to_ref]                    # (T,29) igris_c.xml order
        root_pos, root_rot = phi.decode_root(np.asarray(g1["root_pos"], float), np.asarray(g1["root_rot"], float))
        root_rot = np.asarray(root_rot, float)                    # xyzw
        T = len(q_ig)
        entry = {
            "root_trans_offset": root_pos.astype(np.float32),
            "pose_aa": build_pose_aa(q_ig, root_rot),
            "dof": q_ig.astype(np.float32),
            "root_rot": root_rot.astype(np.float32),
            "smpl_joints": np.zeros((T, 24, 3), dtype=np.float32),
            "fps": float(g1["fps"]),
        }
        joblib.dump({rel: entry}, f"{out_dir}/{rel}.pkl")
        n += 1
    print(f"regenerated {n} SONIC refs (variant={variant}) -> {out_dir}")


if __name__ == "__main__":
    main()
