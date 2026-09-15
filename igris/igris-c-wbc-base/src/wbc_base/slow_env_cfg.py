"""Versioned forward slow-walking task; original v0 contracts remain untouched."""

from isaaclab.utils import configclass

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

