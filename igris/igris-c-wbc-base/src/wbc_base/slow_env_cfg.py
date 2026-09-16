"""Versioned forward slow-walking task; original v0 contracts remain untouched."""

from isaaclab.utils import configclass
from isaaclab.managers import RewardTermCfg, SceneEntityCfg

from . import slow_rewards
from .agent_cfg import WBCBasePPORunnerCfg
from .env_cfg import WBCBaseCustomHandFlatEnvCfg, WBCBaseCustomHandFlatEnvCfg_NOMINAL


def configure_slow_walk(cfg):
    cfg.commands.base_velocity.ranges.lin_vel_x = (0.03, 0.10)
    cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
    cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
    cfg.commands.base_velocity.rel_standing_envs = 0.25
    cfg.commands.base_velocity.resampling_time_range = (4.0, 8.0)
    cfg.curriculum.command_levels = None
    cfg.rewards.standstill_l2.func = slow_rewards.stand_still_joint_deviation_l1
    cfg.rewards.standstill_vel_l2.func = slow_rewards.stand_still_joint_vel_l2
    cfg.rewards.standstill_base_vel_l2.func = slow_rewards.stand_still_base_velocity_l2
    cfg.rewards.feet_air_time.func = slow_rewards.feet_air_time_positive_biped
    cfg.rewards.feet_air_time.params["threshold"] = 0.25
    cfg.rewards.penalize_double_stance = None
    cfg.rewards.track_lin_vel_xy_exp.params["std"] = 0.05


@configclass
class WBCSlowFlatEnvCfg(WBCBaseCustomHandFlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_slow_walk(self)


@configclass
class WBCSlowFlatEnvCfg_NOMINAL(WBCBaseCustomHandFlatEnvCfg_NOMINAL):
    def __post_init__(self):
        super().__post_init__()
        configure_slow_walk(self)


@configclass
class WBCSlowPPORunnerCfg(WBCBasePPORunnerCfg):
    experiment_name = "wbc_slowwalk_v1"


def configure_knee_walk(cfg):
    knees = SceneEntityCfg("robot", joint_names=["Joint_Knee_Pitch_Left", "Joint_Knee_Pitch_Right"], preserve_order=True)
    feet = ["Link_Ankle_Roll_Left", "Link_Ankle_Roll_Right"]
    cfg.rewards.knee_support_band = RewardTermCfg(
        func=slow_rewards.knee_support_band, weight=-4.0,
        params={"asset_cfg": knees, "sensor_cfg": SceneEntityCfg("contact_forces", body_names=feet, preserve_order=True),
                "minimum": 0.15, "stance_max": 0.4, "swing_max": 0.7})
    cfg.rewards.knee_stand_symmetry = RewardTermCfg(
        func=slow_rewards.knee_stand_symmetry, weight=-2.0,
        params={"command_name": "base_velocity", "asset_cfg": knees, "tolerance": 0.06})
    cfg.rewards.foot_sagittal_span = RewardTermCfg(
        func=slow_rewards.foot_sagittal_span, weight=-0.5,
        params={"command_name": "base_velocity", "asset_cfg": SceneEntityCfg("robot", body_names=feet, preserve_order=True),
                "anchor_asset_cfg": SceneEntityCfg("robot", body_names=["Link_Waist_Pitch"]),
                "maximum": 0.08, "scale": 0.05})


@configclass
class WBCKneeFlatEnvCfg(WBCSlowFlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_knee_walk(self)


@configclass
class WBCKneeFlatEnvCfg_NOMINAL(WBCSlowFlatEnvCfg_NOMINAL):
    def __post_init__(self):
        super().__post_init__()
        configure_knee_walk(self)


@configclass
class WBCKneePPORunnerCfg(WBCSlowPPORunnerCfg):
    experiment_name = "wbc_kneewalk_v2"
