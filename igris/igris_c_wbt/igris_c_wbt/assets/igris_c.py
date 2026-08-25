"""IGRIS-C 배포 자산(wrist_hand_independent USD) + 암시 PD 액추에이터 (MVP).

액추에이터 게인은 igris_c_teleop/assets/igris_c.py 와 동일(= robros_lab IGRISC_EXPLICIT_ACTUATOR 의
stiffness/damping/armature/limit, 지연·슬랙·점성마찰 제외). 로브로스 배포 모델은 DelayedDCMotorWithSlack
으로 학습됐으므로 실기 전에는 별도 포팅이 필요하다(스펙 §2 범위 밖).
"""
from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.actuators import DelayedPDActuatorCfg, ImplicitActuatorCfg

from igris_c_wbt.actuators import DelayedDCMotorWithSlackCfg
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


# ---------------------------------------------------------------- 배포 게인 (sim_local/action_wrist_hold.yaml kp/kd 를 관절별로)
# C++ 노드가 LowCmd 로 보내는 PD 게인. 학습 stiffness(explicit 값)와 허리·고관절 yaw·어깨·팔꿈치·발목에서 크게 다르다
# (60.76 vs 121.5, 100 vs 660/231, 55 vs 93/78). 배포 sim(MuJoCo+컨트롤러)과 같은 PD 로 학습하기 위한 cfg.
DEPLOY_KP = {".*Waist_Yaw.*": 60.757285, ".*Waist_Roll.*": 100.0, ".*Waist_Pitch.*": 100.0,
             ".*Hip_Pitch.*": 118.435253, ".*Hip_Roll.*": 122.136354, ".*Hip_Yaw.*": 60.757285, ".*Knee.*": 118.435253,
             ".*Ankle_Pitch.*": 55.0, ".*Ankle_Roll.*": 55.0,
             ".*_Shoulder_.*": 60.757285, ".*_Elbow_.*": 60.757285, "Joint_Wrist_.*": 30.0}
DEPLOY_KD = {".*Waist_Yaw.*": 4.297699, ".*Waist_Roll.*": 5.5, ".*Waist_Pitch.*": 5.5,
             ".*Hip_Pitch.*": 15.079645, ".*Hip_Roll.*": 10.367256, ".*Hip_Yaw.*": 4.297699, ".*Knee.*": 15.079645,
             ".*Ankle_Pitch.*": 9.0, ".*Ankle_Roll.*": 9.0,
             ".*_Shoulder_.*": 4.297699, ".*_Elbow_.*": 4.297699, "Joint_Wrist_.*": 3.0}


def _with_deploy_gains(actuators: dict) -> dict:
    out = {}
    for name, cfg in actuators.items():
        if name == "hands":
            out[name] = cfg
            continue
        kp = {k: v for k, v in DEPLOY_KP.items() if any(_re.fullmatch(k, j) or _re.match(k, j) for j in _expand(cfg.joint_names_expr))}
        kd = {k: v for k, v in DEPLOY_KD.items() if k in kp}
        out[name] = cfg.replace(stiffness=kp, damping=kd)
    return out


import re as _re  # noqa: E402

_JOINT_UNIVERSE = STUDENT_JOINT_NAMES + ("Joint_Wrist_Yaw_Left", "Joint_Wrist_Roll_Left", "Joint_Wrist_Pitch_Left",
                                         "Joint_Wrist_Yaw_Right", "Joint_Wrist_Roll_Right", "Joint_Wrist_Pitch_Right")


def _expand(exprs):
    return [j for j in _JOINT_UNIVERSE if any(_re.fullmatch(e, j) for e in exprs)]


IGRIS_C_WBT_DEPLOY_ACTUATORS = _with_deploy_gains(IGRIS_C_WBT_ACTUATORS)
IGRIS_C_WBT_DEPLOY_CFG = IGRIS_C_WBT_CFG.replace(actuators=IGRIS_C_WBT_DEPLOY_ACTUATORS)


# ---------------------------------------------------------------- 배포 게인 + 지연 무작위화 explicit PD
# sim_local(C++ 컨트롤러)은 DDS→300 Hz 제어→MuJoCo 경로라 수십 ms 지연이 있고, 지연 0 으로 학습한 학생은 100 ms 지연에서
# 생존 0 % 였다. 로브로스도 explicit DC모터 + 지연(0~10 물리스텝)으로 학습했다. 여기서는 Isaac Lab 3.0 내장
# DelayedPDActuator(IdealPD: τ = kp·e − kd·q̇, effort 클리핑)에 0~MAX_DELAY_STEPS(물리 200 Hz) 지연을 env 별로 무작위화한다.
MAX_DELAY_STEPS = 20   # = 100 ms
DEPLOY_EFFORT = {".*Hip_Pitch.*": 150.0, ".*Knee.*": 150.0, ".*Hip_Roll.*": 120.0,
                 ".*Hip_Yaw.*": 60.0, ".*Waist_Yaw.*": 60.0, ".*_Shoulder_.*": 60.0, ".*_Elbow_.*": 60.0,
                 ".*Waist_Roll.*": 217.0253, ".*Waist_Pitch.*": 120.0, ".*Ankle_Pitch.*": 163.1163, ".*Ankle_Roll.*": 148.7251,
                 "Joint_Wrist_.*": 30.0}


def _delayed(cfg: ImplicitActuatorCfg, kp: dict, kd: dict) -> DelayedPDActuatorCfg:
    joints = _expand(cfg.joint_names_expr)
    eff = {k: v for k, v in DEPLOY_EFFORT.items() if any(_re.fullmatch(k, j) for j in joints)}
    return DelayedPDActuatorCfg(joint_names_expr=cfg.joint_names_expr, stiffness=kp, damping=kd, armature=cfg.armature,
                                effort_limit=eff, effort_limit_sim=eff, velocity_limit_sim=cfg.velocity_limit_sim,
                                min_delay=0, max_delay=MAX_DELAY_STEPS)


IGRIS_C_WBT_DELAY_ACTUATORS = {
    name: (cfg if name == "hands" else _delayed(cfg, cfg.stiffness, cfg.damping))
    for name, cfg in IGRIS_C_WBT_DEPLOY_ACTUATORS.items()
}
IGRIS_C_WBT_DELAY_CFG = IGRIS_C_WBT_CFG.replace(actuators=IGRIS_C_WBT_DELAY_ACTUATORS)


# ---------------------------------------------------------------- 로브로스 배포 동역학 (DelayedDCMotorWithSlack)
# igris_c_isaacsim_public/.../robros_lab/assets/robots/robros.py IGRISC_EXPLICIT_ACTUATOR 를 값 그대로 이식.
# student_130 이 학습된 바로 그 액추에이터(지연 10 물리스텝 + 토크-속도 포락선 + 피드백 슬랙). 손목·손가락은
# USD 저작 게인(암시). MAX_DELAY 10 스텝 @ sim 200 Hz = 50 ms.
IGRIS_C_DC_ACTUATORS = {
    "X12-150": DelayedDCMotorWithSlackCfg(
        joint_names_expr=[".*Hip_Pitch.*", ".*Knee.*"],
        velocity_limit=10.4720, velocity_rated=10.4720, torque_rated=50.0, torque_limit=150.0,
        stiffness={".*.*": 118.435253}, damping={".*.*": 15.079645},
        armature={".*Hip_Pitch.*": 0.3, ".*Knee.*": 0.18},
        friction={".*Hip_Pitch.*": 0.5, ".*Knee.*": 0.5},
        viscous_friction={".*Hip_Pitch.*": 2.4, ".*Knee.*": 2.2},
        slack_range={".*Hip_Pitch.*": (0.02, 0.05), ".*Knee_Pitch.*": (0.02, 0.05)},
        max_delay=10,
    ),
    "X8-120": DelayedDCMotorWithSlackCfg(
        joint_names_expr=[".*Hip_Roll.*"],
        velocity_limit=13.2994, velocity_rated=13.2994, torque_rated=43.0, torque_limit=120.0,
        stiffness=122.136354, damping=10.367256, armature=0.06, friction=0.1, viscous_friction=3.0,
        slack_range={".*Hip_Roll.*": (0.0, 0.02)}, max_delay=10,
    ),
    "X6-60": DelayedDCMotorWithSlackCfg(
        joint_names_expr=[".*Hip_Yaw.*", ".*Waist_Yaw.*", ".*_Shoulder_.*", ".*_Elbow_.*"],
        velocity_limit=16.0221, velocity_rated=16.0221, torque_rated=20.0, torque_limit=60.0,
        stiffness={".*.*": 121.514570}, damping={".*.*": 6.077864}, armature={".*.*": 0.02},
        friction={".*.*": 1.01}, viscous_friction={".*.*": 1.8}, slack_range={".*.*": (0.0, 0.02)}, max_delay=10,
    ),
    "PLA": DelayedDCMotorWithSlackCfg(
        joint_names_expr=[".*Ankle.*", ".*Waist_Roll.*", ".*Waist_Pitch.*"],
        velocity_limit={".*Waist_Roll.*": 8.6608, ".*Waist_Pitch.*": 15.6655, ".*Ankle_Pitch.*": 18.1383, ".*Ankle_Roll.*": 19.8934},
        velocity_rated={".*Waist_Roll.*": 8.6608, ".*Waist_Pitch.*": 15.6655, ".*Ankle_Pitch.*": 18.1383, ".*Ankle_Roll.*": 19.8934},
        torque_rated={".*Waist_Roll.*": 72.3418, ".*Waist_Pitch.*": 40.0, ".*Ankle_Pitch.*": 54.3721, ".*Ankle_Roll.*": 49.5750},
        torque_limit={".*Waist_Roll.*": 217.0253, ".*Waist_Pitch.*": 120.0, ".*Ankle_Pitch.*": 163.1163, ".*Ankle_Roll.*": 148.7251},
        stiffness={".*Waist_Roll.*": 660.634418, ".*Waist_Pitch.*": 230.579719, ".*Ankle_Pitch.*": 93.373568, ".*Ankle_Roll.*": 77.634366},
        damping={".*Waist_Roll.*": 34.67, ".*Waist_Pitch.*": 12.10, ".*Ankle_Pitch.*": 14.863025, ".*Ankle_Roll.*": 12.355893},
        armature={".*Waist_Roll.*": 0.114, ".*Waist_Pitch.*": 0.047, ".*Ankle_Pitch.*": 0.14, ".*Ankle_Roll.*": 0.12},
        friction={".*Waist_Roll.*": 3.6, ".*Waist_Pitch.*": 1.2, ".*Ankle_Pitch.*": 0.5, ".*Ankle_Roll.*": 0.5},
        viscous_friction={".*Waist_Roll.*": 7.5, ".*Waist_Pitch.*": 2.5, ".*Ankle_Pitch.*": 0.1, ".*Ankle_Roll.*": 0.1},
        slack_range={".*Waist_Roll.*": (0.0, 0.02), ".*Waist_Pitch.*": (0.0, 0.02), ".*Ankle_Pitch.*": (0.02, 0.05), ".*Ankle_Roll.*": (0.02, 0.04)},
        max_delay=10,
    ),
    # 손목·손가락: USD 저작 드라이브(암시)
    "wrist": ImplicitActuatorCfg(joint_names_expr=["Joint_Wrist_.*"], stiffness=None, damping=None),
    "hands": ImplicitActuatorCfg(joint_names_expr=["[lr]_[0-9]+_joint_.*"], stiffness=None, damping=None),
}
IGRIS_C_WBT_DC_CFG = IGRIS_C_WBT_CFG.replace(actuators=IGRIS_C_DC_ACTUATORS)
