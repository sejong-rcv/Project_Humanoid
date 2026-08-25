from __future__ import annotations

from isaaclab.utils import configclass

from igris_c_wbt.assets.igris_c import IGRIS_C_WBT_CFG, IGRIS_C_WBT_DC_CFG, IGRIS_C_WBT_DELAY_CFG, IGRIS_C_WBT_DEPLOY_CFG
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
