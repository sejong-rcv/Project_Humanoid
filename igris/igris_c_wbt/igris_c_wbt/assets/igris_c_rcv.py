"""IGRIS-C 새 USD(`igris_c_isaacsim_public/usd/igris_c_rcv_hand.usd`, 2026-08-26 변환) 자산.
골반(`pelvis`) 루트 + description 소문자 이름 + RCV 손(전부 고정) 구조라, 학습·배포 계약(`Joint_*`/`Link_*`, 앵커 `base_link`=몸통)은
그대로 두고 이름 매핑으로 연결한다. 관절 각도 규약은 옛 모델과 동일(허리 체인은 뒤집혔지만 USD 가 조인트 프레임을 180° 돌려 축을
반전 → 같은 각도), 추적 바디 14개의 링크 프레임은 q=0 에서 옛 링크와 일치(joint p0 대조). USD 에 드라이브가 없어(kp None)
손목·목은 명시 게인(100/1 = 옛 USD 저작값·conversion config.yaml 의도값) 을 준다.
"""
from __future__ import annotations

import dataclasses

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

from igris_c_wbt.assets.igris_c import IGRIS_C_DC_ACTUATORS, IGRIS_C_WBT_CFG

import os
# 기본 = 원본 USD. RL 용 오버라이드 레이어(make_rl_overlay.py 산출, 손 1강체 + 최소 충돌 모델)로 평가하려면
#   IGRIS_C_RCV_USD=.../igris_c_isaacsim_public/usd/igris_c_rcv_hand_rl.usda
IGRIS_C_RCV_USD = os.environ.get("IGRIS_C_RCV_USD", "/home/rcv/workspace/Project_Humanoid/igris/igris_c_isaacsim_public/usd/igris_c_rcv_hand.usd")

_SIDE = {"Left": "l", "Right": "r"}
# 계약 관절 이름(Joint_X_Side) → 새 USD 이름(side_x). 23 정책 관절 + 손목 6.
JOINT_NAME_MAP = {}
for _j in ("Shoulder_Pitch", "Shoulder_Roll", "Shoulder_Yaw", "Elbow_Pitch", "Wrist_Yaw", "Wrist_Roll", "Wrist_Pitch",
           "Hip_Pitch", "Hip_Roll", "Hip_Yaw", "Knee_Pitch", "Ankle_Pitch", "Ankle_Roll"):
    for _side, _s in _SIDE.items():
        JOINT_NAME_MAP[f"Joint_{_j}_{_side}"] = f"{_s}_{_j.lower()}"
for _j in ("Waist_Yaw", "Waist_Roll", "Waist_Pitch"):
    JOINT_NAME_MAP[f"Joint_{_j}"] = _j.lower()

# 계약 바디 이름 → 새 USD 링크. 옛 `Link_X` = Joint_X 의 자식 링크 ↔ 새 USD 에서 같은 조인트의 자식.
BODY_NAME_MAP = {"base_link": "torso", "Link_Neck_Pitch": "head", "Link_Waist_Pitch": "pelvis"}
for _side, _s in _SIDE.items():
    BODY_NAME_MAP.update({
        f"{_side}_Hand": f"{_s}_hand_root",
        f"Link_Ankle_Roll_{_side}": f"{_s}_foot_original",
        f"Link_Elbow_Pitch_{_side}": f"{_s}_elbow_bracket",
        f"Link_Shoulder_Pitch_{_side}": f"{_s}_shoulder_frame",
        f"Link_Knee_Pitch_{_side}": f"{_s}_lower_leg",
        f"Link_Hip_Pitch_{_side}": f"{_s}_hip_frame",
    })
RESET_ROOT_BODY_NAME = "Link_Waist_Pitch"   # NPZ 에서 골반 = 옛 Link_Waist_Pitch → 새 articulation root `pelvis`
CONTACT_ALLOWED_REGEX_RCV = r"^(?![lr]_foot_original$)(?![lr]_hand_.*).+$"

# 액추에이터 정규식(옛 이름 기준) → 새 이름 정규식
_EXPR_MAP = {
    ".*Hip_Pitch.*": ".*hip_pitch", ".*Knee.*": ".*knee_pitch", ".*Knee_Pitch.*": ".*knee_pitch", ".*Hip_Roll.*": ".*hip_roll",
    ".*Hip_Yaw.*": ".*hip_yaw", ".*Waist_Yaw.*": "waist_yaw", ".*_Shoulder_.*": ".*shoulder_.*", ".*_Elbow_.*": ".*elbow_pitch",
    ".*Ankle.*": ".*ankle_.*", ".*Ankle_Pitch.*": ".*ankle_pitch", ".*Ankle_Roll.*": ".*ankle_roll",
    ".*Waist_Roll.*": "waist_roll", ".*Waist_Pitch.*": "waist_pitch", ".*.*": ".*.*",
}


def _remap_actuator(cfg):
    kw = {}
    for f in dataclasses.fields(cfg):
        v = getattr(cfg, f.name)
        if f.name == "joint_names_expr":
            kw[f.name] = [_EXPR_MAP[e] for e in v]
        elif isinstance(v, dict) and v and all(isinstance(k, str) for k in v):
            kw[f.name] = {_EXPR_MAP[k]: val for k, val in v.items()}
    return cfg.replace(**kw)


IGRIS_C_RCV_DC_ACTUATORS = {name: _remap_actuator(cfg) for name, cfg in IGRIS_C_DC_ACTUATORS.items() if name not in ("wrist", "hands")}
# USD 에 드라이브 저작이 없어 effort limit 도 0 → 명시(옛 USD 저작값 1e3). 안 주면 손목·목이 토크 0 으로 자유 진자가 된다.
IGRIS_C_RCV_DC_ACTUATORS["wrist"] = ImplicitActuatorCfg(joint_names_expr=[".*wrist_.*"], stiffness=100.0, damping=1.0,
                                                        effort_limit_sim=1000.0, velocity_limit_sim=100.0)
IGRIS_C_RCV_DC_ACTUATORS["neck"] = ImplicitActuatorCfg(joint_names_expr=["neck_.*"], stiffness=100.0, damping=1.0,
                                                       effort_limit_sim=1000.0, velocity_limit_sim=100.0)   # 옛 USD 는 고정 → 뻣뻣하게

IGRIS_C_RCV_DC_CFG: ArticulationCfg = IGRIS_C_WBT_CFG.replace(
    spawn=IGRIS_C_WBT_CFG.spawn.replace(usd_path=IGRIS_C_RCV_USD),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.895),   # 루트 = 골반 (옛 base_link 0.961 − 몸통→골반 0.066)
        joint_pos={
            ".*hip_pitch": -0.2, ".*hip_roll": 0.0, ".*hip_yaw": 0.0, ".*knee_pitch": 0.3,
            ".*ankle_pitch": -0.1, ".*ankle_roll": 0.0, "waist_.*": 0.0,
            ".*shoulder_pitch": 0.13, "l_shoulder_roll": 0.13, "r_shoulder_roll": -0.13,
            ".*shoulder_yaw": 0.0, ".*elbow_pitch": -0.3, ".*wrist_yaw": 0.0, ".*wrist_pitch": 0.0,
            "l_wrist_roll": 0.523598776, "r_wrist_roll": -0.523598776, "neck_.*": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    actuators=IGRIS_C_RCV_DC_ACTUATORS,
)
