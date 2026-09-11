from __future__ import annotations

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from igris_c_wbt.assets.igris_c import (EE_BODY_NAMES, IGRIS_C_WBT_CFG, IGRIS_C_WBT_DC_CFG, IGRIS_C_WBT_DELAY_CFG,
                                        IGRIS_C_WBT_DEPLOY_CFG, STUDENT_JOINT_NAMES)
from igris_c_wbt.assets.igris_c_rcv import (BODY_NAME_MAP, CONTACT_ALLOWED_REGEX_RCV, IGRIS_C_RCV_DC_CFG, JOINT_NAME_MAP,
                                            RESET_ROOT_BODY_NAME)
from igris_c_wbt.tasks.tracking.tracking_env_cfg import TrackingEnvCfg


@configclass
class IgrisTrackingFlatEnvCfg(TrackingEnvCfg):
    """교사 PPO: student 그룹은 계산하지 않는다."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = IGRIS_C_WBT_CFG
        self.observations.student = None


@configclass
class IgrisTrackingFlatDistillEnvCfg(TrackingEnvCfg):
    """증류: policy(교사 입력) + student. critic 불필요."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = IGRIS_C_WBT_CFG
        self.observations.critic = None


@configclass
class IgrisTrackingFlatEvalEnvCfg(TrackingEnvCfg):
    """평가: clip 처음부터 결정적으로 재생(끝에서 홀드), 푸시 없음, 세 그룹 유지. episode_length 는 스크립트가 clip 길이로 덮어쓴다."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = IGRIS_C_WBT_CFG
        self.scene.num_envs = 100
        self.commands.motion.eval_mode = True
        self.events.push_robot = None


# ---- 배포 게인(action.yaml kp/kd) 변형
@configclass
class IgrisTrackingFlatDeployEnvCfg(IgrisTrackingFlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = IGRIS_C_WBT_DEPLOY_CFG


@configclass
class IgrisTrackingFlatDistillDeployEnvCfg(IgrisTrackingFlatDistillEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = IGRIS_C_WBT_DEPLOY_CFG


@configclass
class IgrisTrackingFlatEvalDeployEnvCfg(IgrisTrackingFlatEvalEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = IGRIS_C_WBT_DEPLOY_CFG


# ---- 배포 게인 + 지연 무작위화(explicit PD) 변형
@configclass
class IgrisTrackingFlatDelayEnvCfg(IgrisTrackingFlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = IGRIS_C_WBT_DELAY_CFG


@configclass
class IgrisTrackingFlatDistillDelayEnvCfg(IgrisTrackingFlatDistillEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = IGRIS_C_WBT_DELAY_CFG


@configclass
class IgrisTrackingFlatEvalDelayEnvCfg(IgrisTrackingFlatEvalEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = IGRIS_C_WBT_DELAY_CFG


# ---- 로브로스 배포 동역학(DelayedDCMotorWithSlack) 변형 — student_130 이 학습된 액추에이터
@configclass
class IgrisTrackingFlatDCEnvCfg(IgrisTrackingFlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = IGRIS_C_WBT_DC_CFG


@configclass
class IgrisTrackingFlatDistillDCEnvCfg(IgrisTrackingFlatDistillEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = IGRIS_C_WBT_DC_CFG


@configclass
class IgrisTrackingFlatEvalDCEnvCfg(IgrisTrackingFlatEvalEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = IGRIS_C_WBT_DC_CFG


# ---- 새 USD(골반 루트 + RCV 손, igris_c_isaacsim_public/usd) 위에서 기존 교사/학생 평가 — 계약 이름은 그대로, 로봇 이름으로 매핑
@configclass
class IgrisTrackingFlatEvalDCRcvEnvCfg(IgrisTrackingFlatEvalEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = IGRIS_C_RCV_DC_CFG
        joints = [JOINT_NAME_MAP[n] for n in STUDENT_JOINT_NAMES]
        pj = SceneEntityCfg("robot", joint_names=joints, preserve_order=True)
        self.commands.motion.joint_name_map = dict(JOINT_NAME_MAP)
        self.commands.motion.body_name_map = dict(BODY_NAME_MAP)
        self.commands.motion.reset_root_body_name = RESET_ROOT_BODY_NAME
        self.actions.joint_pos.joint_names = joints
        for g in (self.observations.policy, self.observations.critic, self.observations.student):
            if g is not None:
                g.joint_pos.params = {**g.joint_pos.params, "asset_cfg": pj}
                g.joint_vel.params = {**g.joint_vel.params, "asset_cfg": pj}
        self.rewards.joint_limit.params = {**self.rewards.joint_limit.params, "asset_cfg": pj}
        self.rewards.undesired_contacts.params = {**self.rewards.undesired_contacts.params,
                                                  "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[CONTACT_ALLOWED_REGEX_RCV])}
        self.terminations.ee_body_pos.params = {**self.terminations.ee_body_pos.params, "body_names": [BODY_NAME_MAP[n] for n in EE_BODY_NAMES]}
        self.events.base_com.params = {**self.events.base_com.params, "asset_cfg": SceneEntityCfg("robot", body_names=BODY_NAME_MAP["base_link"])}
