"""ref_v8 references: G1 -> new codec (exact_foot, G1-matched stance) -> +5deg hip abduction (parallel
gait, feet stop crossing centerline) -> foot grounding (lowest sole to z=0), packaged as SONIC motion_lib.

Fixes on top of ref_v6/v7: (a) foot-ground contact was broken (soles ~9cm off, config fix_height=no_fix
so uncorrected) -> per-frame root-z grounding; (b) feet converged/crossed like a runway walk -> hip-roll
abduction (+L/-R) so both feet track forward on parallel lines.

The runtime linear codec is bijective, so it round-trips ANY reference back to itself (enc then dec = id)
-> this reference stays consistent with the deployed obs/action codec regardless of the exact_foot base.

Run in `gmr`. Output: retargeting/sonic_motions/igris_c_v8/*.pkl (joblib, SONIC schema).
"""
import os
import sys

os.environ["IGRIS_URDF"] = "/home/rcv/.claude/jobs/e96e0320/tmp/igris_29_fixed.urdf"  # 29-joint fixed-hands/neck
import glob
import pickle

import joblib
import numpy as np
from scipy.spatial import transform

IG = "/home/rcv/workspace/Project_Humanoid/igris"
CODEC_DIR = f"{IG}/retargeting/phi/new_codec_v2/any2any-igris-codec"
sys.path.insert(0, CODEC_DIR)
sys.path.insert(0, f"{IG}/retargeting/tools")
import mujoco  # noqa: E402
import motion_common as mc  # noqa: E402
from any2any_codec import robots  # noqa: E402
from any2any_codec.codec import Codec  # noqa: E402

ABDUCT_DEG = float(sys.argv[1]) if len(sys.argv)>1 else 5.0
OUT_DIR = sys.argv[2] if len(sys.argv)>2 else f"{IG}/retargeting/sonic_motions/igris_c_v8"

MAP = np.load("/home/rcv/.claude/jobs/e96e0320/tmp/poseaa_map.npz")
BODY_TO_JOINT, BODY_AXIS, NUM_BODIES = MAP["body_to_joint"], MAP["body_axis"], int(MAP["num_bodies"])

# models
G1M = mujoco.MjModel.from_xml_path(f"{IG}/retargeting/GMR/assets/unitree_g1/g1_mocap_29dof_with_hands.xml")
G1_NAMES = mc.mjcf_joint_names(G1M)
G1_COL = [G1_NAMES.index(n) for n in robots.G1_JOINTS]
REFM = mujoco.MjModel.from_xml_path(f"{IG}/GR00T-WholeBodyControl/gear_sonic/data/assets/robot_description/mjcf/igris_c.xml")
REF_NAMES = mc.mjcf_joint_names(REFM)                      # igris_c.xml order (ref dof + pose_aa)
DEC_TO_REF = [robots.IGRIS_JOINTS.index({v: k for k, v in robots.IGRIS_MJCF_NAME.items()}[n]) for n in REF_NAMES]
HRL_REF, HRR_REF = REF_NAMES.index("Joint_Hip_Roll_Left"), REF_NAMES.index("Joint_Hip_Roll_Right")

# grounding FK on the pelvis model (mc.MJCF_PATH); remap ref-order dof -> pelvis-model order by name
PELM = mujoco.MjModel.from_xml_path(str(mc.MJCF_PATH))
PEL_D = mujoco.MjData(PELM)
PEL_NAMES = mc.mjcf_joint_names(PELM)
REF_TO_PEL = [REF_NAMES.index(n) for n in PEL_NAMES]        # pelvis dof[k] = ref_dof[REF_TO_PEL[k]]
LID = mujoco.mj_name2id(PELM, mujoco.mjtObj.mjOBJ_BODY, "Link_Ankle_Roll_Left")
RID = mujoco.mj_name2id(PELM, mujoco.mjtObj.mjOBJ_BODY, "Link_Ankle_Roll_Right")
FG = {b: [g for g in range(PELM.ngeom) if PELM.geom_bodyid[g] == b and (PELM.geom_contype[g] or PELM.geom_conaffinity[g])]
      for b in (LID, RID)}


def _sole(bid):
    return min((PEL_D.geom_xpos[g][2] - PELM.geom_rbound[g] for g in FG[bid]), default=PEL_D.xpos[bid][2])


def ground_root(dof_ref, root_pos, root_rot):
    """Per-frame shift root_pos[:,2] so the lowest foot sole touches z=0."""
    rp = root_pos.copy()
    for t in range(len(dof_ref)):
        q = np.zeros(PELM.nq); q[:3] = rp[t]; rr = root_rot[t]; q[3:7] = rr[[3, 0, 1, 2]]
        q[7:] = dof_ref[t][REF_TO_PEL]
        PEL_D.qpos[:] = q; mujoco.mj_forward(PELM, PEL_D)
        rp[t, 2] -= min(_sole(LID), _sole(RID))
    return rp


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
        q_ref = phi.decode(q_g1)[:, DEC_TO_REF]                 # igris_c.xml order
        q_ref[:, HRL_REF] += np.deg2rad(ABDUCT_DEG)             # +L abduction (parallel gait)
        q_ref[:, HRR_REF] -= np.deg2rad(ABDUCT_DEG)             # -R abduction
        root_pos, root_rot = phi.decode_root(np.asarray(g1["root_pos"], float), np.asarray(g1["root_rot"], float))
        root_rot = np.asarray(root_rot, float)
        root_pos = ground_root(q_ref, np.asarray(root_pos, float), root_rot)
        T = len(q_ref)
        entry = {"root_trans_offset": root_pos.astype(np.float32), "pose_aa": build_pose_aa(q_ref, root_rot),
                 "dof": q_ref.astype(np.float32), "root_rot": root_rot.astype(np.float32),
                 "smpl_joints": np.zeros((T, 24, 3), dtype=np.float32), "fps": float(g1["fps"])}
        joblib.dump({rel: entry}, f"{OUT_DIR}/{rel}.pkl")
        n += 1
    print(f"ref_v8: regenerated {n} refs (exact_foot + {ABDUCT_DEG}deg abduct + grounded) -> {OUT_DIR}")


if __name__ == "__main__":
    main()
