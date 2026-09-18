"""Robot constants: joint orders, asset paths, body mappings for G1 and IGRIS-C.

Everything here is read from the assets the bones dataset was retargeted with:
  G1    : newton asset  unitree_g1/mjcf/g1_29dof_rev_1_0.xml   (dof = MuJoCo tree order)
  IGRIS : soma-retargeter igris_c_rcv_hand_pelvis_fixed_hands.urdf (dof = Newton DFS order)
"""
from __future__ import annotations

import glob
import os
from pathlib import Path

HOME = Path(os.environ.get("HOME", "/home/ykkim"))

DATASET_ROOT = Path(os.environ.get("BONES_DATA", "/DATA/dataset/bones/data"))
PAIR10_DIR = DATASET_ROOT / "pair_10"


def _find_g1_mjcf() -> Path:
    env = os.environ.get("G1_MJCF")
    if env:
        return Path(env)
    hits = sorted(glob.glob(str(HOME / ".cache/newton/newton-assets_unitree_g1_*/unitree_g1/mjcf/g1_29dof_rev_1_0.xml")))
    if hits:
        return Path(hits[0])
    return HOME / "workspace/GR00T-WholeBodyControl/gear_sonic/data/robots/g1/g1_29dof.xml"


G1_MJCF = _find_g1_mjcf()
IGRIS_URDF = Path(os.environ.get(
    "IGRIS_URDF",
    HOME / "workspace/soma-retargeter/igris_c_description/urdf/igris_c_rcv_hand_pelvis_fixed_hands.urdf"))

# ---------------------------------------------------------------- G1 (29, MuJoCo tree order)
G1_JOINTS = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)
G1_IDX = {n: i for i, n in enumerate(G1_JOINTS)}
G1_ROOT_BODY = "pelvis"
G1_PELVIS_HEIGHT = 0.793          # MJCF keyframe / body pos z

# ---------------------------------------------------------------- IGRIS-C (29, Newton DFS order of URDF)
IGRIS_JOINTS = (
    "waist_pitch", "waist_roll", "waist_yaw",
    "l_shoulder_pitch", "l_shoulder_roll", "l_shoulder_yaw", "l_elbow_pitch",
    "l_wrist_yaw", "l_wrist_roll", "l_wrist_pitch",
    "r_shoulder_pitch", "r_shoulder_roll", "r_shoulder_yaw", "r_elbow_pitch",
    "r_wrist_yaw", "r_wrist_roll", "r_wrist_pitch",
    "l_hip_pitch", "l_hip_roll", "l_hip_yaw", "l_knee_pitch", "l_ankle_pitch", "l_ankle_roll",
    "r_hip_pitch", "r_hip_roll", "r_hip_yaw", "r_knee_pitch", "r_ankle_pitch", "r_ankle_roll",
)
IGRIS_IDX = {n: i for i, n in enumerate(IGRIS_JOINTS)}
IGRIS_ROOT_LINK = "base_link"
IGRIS_PELVIS_HEIGHT = 0.8926      # pelvis MJCF keyframe z

# MJCF-style names used by the policy / SDK (Joint_* naming) for the same 29 joints
IGRIS_MJCF_NAME = {}
for _s, _S in (("l", "Left"), ("r", "Right")):
    IGRIS_MJCF_NAME.update({
        f"{_s}_hip_pitch": f"Joint_Hip_Pitch_{_S}", f"{_s}_hip_roll": f"Joint_Hip_Roll_{_S}",
        f"{_s}_hip_yaw": f"Joint_Hip_Yaw_{_S}", f"{_s}_knee_pitch": f"Joint_Knee_Pitch_{_S}",
        f"{_s}_ankle_pitch": f"Joint_Ankle_Pitch_{_S}", f"{_s}_ankle_roll": f"Joint_Ankle_Roll_{_S}",
        f"{_s}_shoulder_pitch": f"Joint_Shoulder_Pitch_{_S}", f"{_s}_shoulder_roll": f"Joint_Shoulder_Roll_{_S}",
        f"{_s}_shoulder_yaw": f"Joint_Shoulder_Yaw_{_S}", f"{_s}_elbow_pitch": f"Joint_Elbow_Pitch_{_S}",
        f"{_s}_wrist_yaw": f"Joint_Wrist_Yaw_{_S}", f"{_s}_wrist_roll": f"Joint_Wrist_Roll_{_S}",
        f"{_s}_wrist_pitch": f"Joint_Wrist_Pitch_{_S}",
    })
IGRIS_MJCF_NAME.update({"waist_pitch": "Joint_Waist_Pitch", "waist_roll": "Joint_Waist_Roll", "waist_yaw": "Joint_Waist_Yaw"})

# link_body_list of the IGRIS pkl -> (URDF link, local offset) — copied from soma-retargeter app/smpl_to_igris_pkl.py
IGRIS_TARGET_LINKS = (
    ("base_link", "base_link", None),
    ("Link_Waist_Pitch", "waist_follower", None),
    ("Link_Waist_Roll", "waist_frame", None),
    ("Link_Waist_Yaw", "torso", None),
    ("Link_Shoulder_Pitch_Left", "l_shoulder_frame", None),
    ("Link_Shoulder_Roll_Left", "l_shoulder_bracket", None),
    ("Link_Shoulder_Yaw_Left", "l_upper_arm", None),
    ("Link_Elbow_Pitch_Left", "l_elbow_bracket", None),
    ("Link_Wrist_Yaw_Left", "l_forearm", None),
    ("Link_Wrist_Roll_Left", "l_wrist_rod", None),
    ("Link_Wrist_Pitch_Left", "l_wrist_connector", None),
    ("Left_Hand", "l_wrist_connector", (0.0, 0.0109, -0.024)),
    ("Link_Shoulder_Pitch_Right", "r_shoulder_frame", None),
    ("Link_Shoulder_Roll_Right", "r_shoulder_bracket", None),
    ("Link_Shoulder_Yaw_Right", "r_upper_arm", None),
    ("Link_Elbow_Pitch_Right", "r_elbow_bracket", None),
    ("Link_Wrist_Yaw_Right", "r_forearm", None),
    ("Link_Wrist_Roll_Right", "r_wrist_rod", None),
    ("Link_Wrist_Pitch_Right", "r_wrist_connector", None),
    ("Right_Hand", "r_wrist_connector", (0.0, -0.0109, -0.024)),
    ("Link_Neck_Yaw", "torso", (0.0, 0.0, 0.357)),
    ("Link_Neck_Pitch", "torso", (0.0, 0.0, 0.357)),
    ("Link_Hip_Pitch_Left", "l_hip_frame", None),
    ("Link_Hip_Roll_Left", "l_hip_bracket", None),
    ("Link_Hip_Yaw_Left", "l_upper_leg", None),
    ("Link_Knee_Pitch_Left", "l_lower_leg", None),
    ("Link_Ankle_Pitch_Left", "l_ankle_frame", None),
    ("Link_Ankle_Roll_Left", "l_foot_original", None),
    ("Link_Hip_Pitch_Right", "r_hip_frame", None),
    ("Link_Hip_Roll_Right", "r_hip_bracket", None),
    ("Link_Hip_Yaw_Right", "r_upper_leg", None),
    ("Link_Knee_Pitch_Right", "r_lower_leg", None),
    ("Link_Ankle_Pitch_Right", "r_ankle_frame", None),
    ("Link_Ankle_Roll_Right", "r_foot_original", None),
)
IGRIS_LINK_BODY_LIST = tuple(t[0] for t in IGRIS_TARGET_LINKS)

# G1 pkl link_body_list = MJCF body DFS order (30 bodies)
G1_LINK_BODY_LIST = (
    "pelvis", "left_hip_pitch_link", "left_hip_roll_link", "left_hip_yaw_link", "left_knee_link",
    "left_ankle_pitch_link", "left_ankle_roll_link", "right_hip_pitch_link", "right_hip_roll_link",
    "right_hip_yaw_link", "right_knee_link", "right_ankle_pitch_link", "right_ankle_roll_link",
    "waist_yaw_link", "waist_roll_link", "torso_link", "left_shoulder_pitch_link", "left_shoulder_roll_link",
    "left_shoulder_yaw_link", "left_elbow_link", "left_wrist_roll_link", "left_wrist_pitch_link",
    "left_wrist_yaw_link", "right_shoulder_pitch_link", "right_shoulder_roll_link", "right_shoulder_yaw_link",
    "right_elbow_link", "right_wrist_roll_link", "right_wrist_pitch_link", "right_wrist_yaw_link",
)

# Semantic correspondence IGRIS joint -> G1 joint (name level). Wrist yaw/roll cross (axis naming differs).
IGRIS_TO_G1 = {"waist_pitch": "waist_pitch_joint", "waist_roll": "waist_roll_joint", "waist_yaw": "waist_yaw_joint"}
for _s, _S in (("l", "left"), ("r", "right")):
    IGRIS_TO_G1.update({
        f"{_s}_hip_pitch": f"{_S}_hip_pitch_joint", f"{_s}_hip_roll": f"{_S}_hip_roll_joint",
        f"{_s}_hip_yaw": f"{_S}_hip_yaw_joint", f"{_s}_knee_pitch": f"{_S}_knee_joint",
        f"{_s}_ankle_pitch": f"{_S}_ankle_pitch_joint", f"{_s}_ankle_roll": f"{_S}_ankle_roll_joint",
        f"{_s}_shoulder_pitch": f"{_S}_shoulder_pitch_joint", f"{_s}_shoulder_roll": f"{_S}_shoulder_roll_joint",
        f"{_s}_shoulder_yaw": f"{_S}_shoulder_yaw_joint", f"{_s}_elbow_pitch": f"{_S}_elbow_joint",
        f"{_s}_wrist_yaw": f"{_S}_wrist_roll_joint",      # crossed
        f"{_s}_wrist_roll": f"{_S}_wrist_yaw_joint",      # crossed
        f"{_s}_wrist_pitch": f"{_S}_wrist_pitch_joint",
    })
assert len(IGRIS_TO_G1) == 29 and set(IGRIS_TO_G1) == set(IGRIS_JOINTS) and set(IGRIS_TO_G1.values()) == set(G1_JOINTS)
