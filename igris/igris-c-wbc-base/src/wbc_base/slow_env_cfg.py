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


def configure_stable_walk(cfg):
    """Four v3 changes: torso, swing timing/clearance, foot width, knee width."""
    from robros_lab_public.tasks.base.mdp.rewards import link_ang_vel_xy_l2
    pelvis = SceneEntityCfg("robot", body_names=["Link_Waist_Pitch"])
    feet = SceneEntityCfg("robot", body_names=["Link_Ankle_Roll_Left", "Link_Ankle_Roll_Right"], preserve_order=True)
    contacts = SceneEntityCfg("contact_forces", body_names=feet.body_names, preserve_order=True)
    cfg.rewards.flat_orientation_exp.weight = 2.0
    cfg.rewards.flat_orientation_exp.params["std"] = 0.12
    cfg.rewards.track_ang_vel_z_exp.params["std"] = 0.10
    cfg.rewards.track_lin_vel_xy_exp.weight = 3.0
    cfg.rewards.torso_ang_vel_xy = RewardTermCfg(
        func=link_ang_vel_xy_l2, weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=["base_link"])})
    cfg.rewards.gait_timing = RewardTermCfg(
        func=slow_rewards.qualified_gait, weight=1.0,
        params={"command_name": "base_velocity", "asset_cfg": feet, "sensor_cfg": contacts})
    cfg.rewards.swing_clearance = RewardTermCfg(
        func=slow_rewards.swing_clearance, weight=2.0,
        params={"command_name": "base_velocity", "asset_cfg": feet, "sensor_cfg": contacts})
    cfg.rewards.feet_distance = None
    cfg.rewards.foot_width_band = RewardTermCfg(
        func=slow_rewards.lateral_separation_band, weight=-1.0,
        params={"asset_cfg": feet, "anchor_asset_cfg": pelvis, "minimum": .20, "maximum": .30, "scale": .05})
    cfg.rewards.knee_width_band = RewardTermCfg(
        func=slow_rewards.lateral_separation_band, weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=["Link_Knee_Pitch_Left", "Link_Knee_Pitch_Right"],
                                          preserve_order=True),
                "anchor_asset_cfg": pelvis, "minimum": .17, "maximum": .26, "scale": .05})


@configclass
class WBCStableFlatEnvCfg(WBCKneeFlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_stable_walk(self)


@configclass
class WBCStableFlatEnvCfg_NOMINAL(WBCKneeFlatEnvCfg_NOMINAL):
    def __post_init__(self):
        super().__post_init__()
        configure_stable_walk(self)


@configclass
class WBCStablePPORunnerCfg(WBCKneePPORunnerCfg):
    experiment_name = "wbc_stablewalk_v3"


from robros_lab_public.tasks.locomotion.velocity.mdp.commands import RobrosVelocityCommand


class OmniVelocityCommand(RobrosVelocityCommand):
    """Equal coverage of pure x, pure y, pure yaw and combined commands."""
    def _resample_command(self, env_ids):
        import torch
        super()._resample_command(env_ids)
        mode = torch.randint(4, (len(env_ids),), device=self.device)
        active = (torch.arange(3, device=self.device)[None] == mode[:, None]) | (mode[:, None] == 3)
        self.vel_command_b[env_ids] *= active


def configure_omni_walk(cfg):
    cfg.commands.base_velocity.class_type = OmniVelocityCommand
    cfg.commands.base_velocity.ranges.lin_vel_x = (-.10, .10)
    cfg.commands.base_velocity.ranges.lin_vel_y = (-.06, .06)
    cfg.commands.base_velocity.ranges.ang_vel_z = (-.25, .25)
    cfg.commands.base_velocity.resampling_time_range = (3.0, 7.0)
    cfg.commands.base_velocity.rel_standing_envs = .20
    cfg.rewards.track_ang_vel_z_exp.params["std"] = .20
    cfg.rewards.track_ang_vel_z_exp.weight = 2.0


@configclass
class WBCOmniFlatEnvCfg(WBCStableFlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_omni_walk(self)


@configclass
class WBCOmniFlatEnvCfg_NOMINAL(WBCStableFlatEnvCfg_NOMINAL):
    def __post_init__(self):
        super().__post_init__()
        configure_omni_walk(self)


@configclass
class WBCOmniPPORunnerCfg(WBCStablePPORunnerCfg):
    experiment_name = "wbc_omniwalk_v4"


@configclass
class WBCOmniSymPPORunnerCfg(WBCOmniPPORunnerCfg):
    experiment_name = "wbc_omniwalk_v4_sym"

    def __post_init__(self):
        from isaaclab_rl.rsl_rl import RslRlSymmetryCfg
        from .omni_symmetry import actor_mirror_loss_samples
        self.algorithm.symmetry_cfg = RslRlSymmetryCfg(
            use_data_augmentation=False, use_mirror_loss=True,
            data_augmentation_func=actor_mirror_loss_samples, mirror_loss_coeff=.5)


@configclass
class WBCOmniTrackFlatEnvCfg(WBCOmniFlatEnvCfg):
    """Tighten yaw tracking after the broad-command gait has been learned."""
    def __post_init__(self):
        super().__post_init__()
        self.rewards.track_ang_vel_z_exp.params["std"] = .10
        self.rewards.track_ang_vel_z_exp.weight = 4.0


@configclass
class WBCOmniTrackPPORunnerCfg(WBCOmniSymPPORunnerCfg):
    experiment_name = "wbc_omniwalk_v4_track"


class DistinctOmniVelocityCommand(OmniVelocityCommand):
    def _resample_command(self, env_ids):
        from .omni import distinct_commands
        super()._resample_command(env_ids)
        self.vel_command_b[env_ids] = distinct_commands(self.vel_command_b[env_ids])


def configure_distinct_omni(cfg):
    from .omni import DISTINCT_SPEED_BANDS
    cfg.commands.base_velocity.class_type = DistinctOmniVelocityCommand
    ranges = cfg.commands.base_velocity.ranges
    ranges.lin_vel_x, ranges.lin_vel_y, ranges.ang_vel_z = [(-high, high) for _, high in DISTINCT_SPEED_BANDS]


@configclass
class WBCOmniDistinctFlatEnvCfg(WBCOmniFlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_distinct_omni(self)


@configclass
class WBCOmniDistinctFlatEnvCfg_NOMINAL(WBCOmniFlatEnvCfg_NOMINAL):
    def __post_init__(self):
        super().__post_init__()
        configure_distinct_omni(self)


@configclass
class WBCOmniDistinctPPORunnerCfg(WBCOmniSymPPORunnerCfg):
    experiment_name = "wbc_omniwalk_v5"
