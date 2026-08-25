"""IGRIS-C 배포 자산(wrist_hand_independent USD) + 암시 PD 액추에이터 (MVP).

액추에이터 게인은 igris_c_teleop/assets/igris_c.py 와 동일(= robros_lab IGRISC_EXPLICIT_ACTUATOR 의
stiffness/damping/armature/limit, 지연·슬랙·점성마찰 제외). 로브로스 배포 모델은 DelayedDCMotorWithSlack
으로 학습됐으므로 실기 전에는 별도 포팅이 필요하다(스펙 §2 범위 밖).
"""
from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

IGRIS_C_USD = (
    "/home/rcv/workspace/Project_Humanoid/igris/igris_c_isaacsim_public/source/robros_lab/robros_lab/assets/robots/"
    "robros/igris_c/from_urdf/usd/extras/wrist_hand_independent/igris_c.usd"
)

# 학생 정책 관절 23 정식 순서 (robros_lab student_contract.py / student_130.onnx joint_names)
STUDENT_JOINT_NAMES = (
    "Joint_Shoulder_Pitch_Left", "Joint_Shoulder_Pitch_Right", "Joint_Waist_Yaw",
    "Joint_Shoulder_Roll_Left", "Joint_Shoulder_Roll_Right", "Joint_Waist_Roll",
    "Joint_Shoulder_Yaw_Left", "Joint_Shoulder_Yaw_Right", "Joint_Waist_Pitch",
    "Joint_Elbow_Pitch_Left", "Joint_Elbow_Pitch_Right",
    "Joint_Hip_Pitch_Left", "Joint_Hip_Pitch_Right", "Joint_Hip_Roll_Left", "Joint_Hip_Roll_Right",
    "Joint_Hip_Yaw_Left", "Joint_Hip_Yaw_Right", "Joint_Knee_Pitch_Left", "Joint_Knee_Pitch_Right",
    "Joint_Ankle_Pitch_Left", "Joint_Ankle_Pitch_Right", "Joint_Ankle_Roll_Left", "Joint_Ankle_Roll_Right",
)
# 추적 바디 14 (C++ kMotionBodyNames / ONNX resolved_body_names 순서). [0] 은 articulation root = 앵커.
TRACK_BODY_NAMES = (
    "base_link", "Left_Hand", "Right_Hand",
    "Link_Ankle_Roll_Left", "Link_Ankle_Roll_Right",
    "Link_Elbow_Pitch_Left", "Link_Elbow_Pitch_Right",
    "Link_Shoulder_Pitch_Left", "Link_Shoulder_Pitch_Right",
    "Link_Knee_Pitch_Left", "Link_Knee_Pitch_Right",
    "Link_Hip_Pitch_Left", "Link_Hip_Pitch_Right",
    "Link_Neck_Pitch",
)
BODY_NAME_PATTERNS = (".*base_link.*", ".*Hand.*", ".*Ankle_Roll.*", ".*Elbow.*",
                      ".*Shoulder_Pitch.*", ".*Knee.*", ".*Hip_Pitch.*", ".*Neck_Pitch.*")
ANCHOR_BODY_NAME = "base_link"
# 접촉 허용 바디(발·손·손가락) 외 전부 undesired: 부정 전방탐색 정규식
CONTACT_ALLOWED_REGEX = r"^(?!Link_Ankle_Roll_(Left|Right)$)(?!(Left|Right)_Hand$)(?![lr]_(thumb|index|middle|ring|little)_).+$"
EE_BODY_NAMES = ("Link_Ankle_Roll_Left", "Link_Ankle_Roll_Right", "Left_Hand", "Right_Hand")

IGRIS_C_WBT_ACTUATORS = {
    "hip_knee": ImplicitActuatorCfg(
        joint_names_expr=[".*Hip_Pitch.*", ".*Knee.*"],
        stiffness=118.435253, damping=15.079645,
        armature={".*Hip_Pitch.*": 0.3, ".*Knee.*": 0.18},
        effort_limit_sim=150.0, velocity_limit_sim=10.4720,
    ),
    "hip_roll": ImplicitActuatorCfg(
        joint_names_expr=[".*Hip_Roll.*"],
        stiffness=122.136354, damping=10.367256, armature=0.06,
        effort_limit_sim=120.0, velocity_limit_sim=13.2994,
    ),
    "yaw_shoulder_elbow": ImplicitActuatorCfg(
        joint_names_expr=[".*Hip_Yaw.*", ".*Waist_Yaw.*", ".*_Shoulder_.*", ".*_Elbow_.*"],
        stiffness=121.514570, damping=6.077864, armature=0.02,
        effort_limit_sim=60.0, velocity_limit_sim=16.0221,
    ),
    "pla": ImplicitActuatorCfg(
        joint_names_expr=[".*Ankle.*", ".*Waist_Roll.*", ".*Waist_Pitch.*"],
        stiffness={".*Waist_Roll.*": 660.634418, ".*Waist_Pitch.*": 230.579719,
                   ".*Ankle_Pitch.*": 93.373568, ".*Ankle_Roll.*": 77.634366},
        damping={".*Waist_Roll.*": 34.67, ".*Waist_Pitch.*": 12.10,
                 ".*Ankle_Pitch.*": 14.863025, ".*Ankle_Roll.*": 12.355893},
        armature={".*Waist_Roll.*": 0.114, ".*Waist_Pitch.*": 0.047,
                  ".*Ankle_Pitch.*": 0.14, ".*Ankle_Roll.*": 0.12},
        effort_limit_sim={".*Waist_Roll.*": 217.0253, ".*Waist_Pitch.*": 120.0,
                          ".*Ankle_Pitch.*": 163.1163, ".*Ankle_Roll.*": 148.7251},
        velocity_limit_sim={".*Waist_Roll.*": 8.6608, ".*Waist_Pitch.*": 15.6655,
                            ".*Ankle_Pitch.*": 18.1383, ".*Ankle_Roll.*": 19.8934},
    ),
    # 손목·손가락: USD 저작 드라이브 게인 사용(액션 없음 → default 유지)
    "wrist": ImplicitActuatorCfg(joint_names_expr=["Joint_Wrist_.*"], stiffness=None, damping=None),
    "hands": ImplicitActuatorCfg(joint_names_expr=["[lr]_[0-9]+_joint_.*"], stiffness=None, damping=None),
}

IGRIS_C_WBT_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path=IGRIS_C_USD,
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False, retain_accelerations=False, linear_damping=0.0, angular_damping=0.0,
            max_linear_velocity=1000.0, max_angular_velocity=1000.0, max_depenetration_velocity=1.0),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True, solver_position_iteration_count=8, solver_velocity_iteration_count=4),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.961),
        joint_pos={
            ".*Hip_Pitch.*": -0.2, ".*Hip_Roll.*": 0.0, ".*Hip_Yaw.*": 0.0, ".*Knee_Pitch.*": 0.3,
            ".*Ankle_Pitch.*": -0.1, ".*Ankle_Roll.*": 0.0, ".*Waist.*": 0.0,
            "Joint_Shoulder_Pitch_.*": 0.13, "Joint_Shoulder_Roll_Left": 0.13, "Joint_Shoulder_Roll_Right": -0.13,
            "Joint_Shoulder_Yaw_.*": 0.0, "Joint_Elbow_Pitch_.*": -0.3,
            "Joint_Wrist_Yaw_.*": 0.0, "Joint_Wrist_Pitch_.*": 0.0,
            "Joint_Wrist_Roll_Left": 0.523598776, "Joint_Wrist_Roll_Right": -0.523598776,
            "[lr]_[0-9]+_joint_.*": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    actuators=IGRIS_C_WBT_ACTUATORS,
    soft_joint_pos_limit_factor=0.98,
)
