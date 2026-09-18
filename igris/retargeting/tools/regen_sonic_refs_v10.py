"""ref_v10 references: v3 codec exact_foot + decode_motion (GMR-style grounding + foot-flat + foot-lock +
velocity limit) -> SONIC motion_lib schema. No hip abduction (abduction broke trackability in ref_v8).

v3's decode_motion builds the whole motion with the built-in foot pipeline (ground='track', foot_flat=True,
foot_lock='onset', xy_scale='leg') — fixing the broken foot contact, foot tilt, and foot sliding that the
manual v8 grounding could not. stance='foot' matches G1's stance (trackable by the frozen policy).

Run in `gmr`. Output: retargeting/sonic_motions/igris_c_v10/*.pkl (joblib, SONIC schema).
"""
import os
import sys

os.environ["IGRIS_URDF"] = "/home/rcv/.claude/jobs/e96e0320/tmp/igris_29_fixed.urdf"
import glob
import pickle

import joblib
import numpy as np
from scipy.spatial import transform

IG = "/home/rcv/workspace/Project_Humanoid/igris"
CODEC_DIR = f"{IG}/retargeting/phi/new_codec_v3/any2any-igris-codec"
sys.path.insert(0, CODEC_DIR)
sys.path.insert(0, f"{IG}/retargeting/tools")
import mujoco  # noqa: E402
import motion_common as mc  # noqa: E402
from any2any_codec import robots  # noqa: E402
from any2any_codec.codec import Codec  # noqa: E402

OUT_DIR = sys.argv[1] if len(sys.argv) > 1 else f"{IG}/retargeting/sonic_motions/igris_c_v10"
MAP = np.load("/home/rcv/.claude/jobs/e96e0320/tmp/poseaa_map.npz")
BODY_TO_JOINT, BODY_AXIS, NUM_BODIES = MAP["body_to_joint"], MAP["body_axis"], int(MAP["num_bodies"])

G1M = mujoco.MjModel.from_xml_path(f"{IG}/retargeting/GMR/assets/unitree_g1/g1_mocap_29dof_with_hands.xml")
G1_NAMES = mc.mjcf_joint_names(G1M)
G1_COL = [G1_NAMES.index(n) for n in robots.G1_JOINTS]
REFM = mujoco.MjModel.from_xml_path(f"{IG}/GR00T-WholeBodyControl/gear_sonic/data/assets/robot_description/mjcf/igris_c.xml")
REF_NAMES = mc.mjcf_joint_names(REFM)
DEC_TO_REF = [robots.IGRIS_JOINTS.index({v: k for k, v in robots.IGRIS_MJCF_NAME.items()}[n]) for n in REF_NAMES]


def build_pose_aa(dof_ref, root_rot):
    T = len(dof_ref); pa = np.zeros((T, NUM_BODIES, 3), dtype=np.float32)
    pa[:, 0, :] = transform.Rotation.from_quat(root_rot).as_rotvec()
    for b in range(1, NUM_BODIES):
        j = int(BODY_TO_JOINT[b])
        if j >= 0:
            pa[:, b, :] = dof_ref[:, j][:, None] * BODY_AXIS[b][None, :]
    return pa


def main():
    phi = Codec.load(f"{CODEC_DIR}/codec/phi_g1_to_igris_exact_foot.json")
    os.makedirs(OUT_DIR, exist_ok=True)
    n = 0
    for gp in sorted(glob.glob(f"{IG}/retargeting/phi/g1/**/*.pkl", recursive=True)):
        rel = os.path.relpath(gp, f"{IG}/retargeting/phi/g1").replace("/", "__").replace(".pkl", "")
        try:
            g1 = pickle.load(open(gp, "rb"))
        except Exception:
            continue
        q_g1 = np.asarray(g1["dof_pos"], float)[:, G1_COL]
        q_ig, root_pos, root_rot, _contact = phi.decode_motion(
            q_g1, np.asarray(g1["root_pos"], float), np.asarray(g1["root_rot"], float), float(g1["fps"]))
        q_ref = np.asarray(q_ig)[:, DEC_TO_REF]                  # igris_c.xml order
        root_rot = np.asarray(root_rot, float)
        T = len(q_ref)
        entry = {"root_trans_offset": np.asarray(root_pos, float).astype(np.float32),
                 "pose_aa": build_pose_aa(q_ref, root_rot), "dof": q_ref.astype(np.float32),
                 "root_rot": root_rot.astype(np.float32), "smpl_joints": np.zeros((T, 24, 3), dtype=np.float32),
                 "fps": float(g1["fps"])}
        joblib.dump({rel: entry}, f"{OUT_DIR}/{rel}.pkl")
        n += 1
    print(f"ref_v10: regenerated {n} refs (v3 exact_foot + decode_motion grounding/flat/lock) -> {OUT_DIR}")


if __name__ == "__main__":
    main()
