"""BeyondMimic TrackingEnvCfg 의 IGRIS-C / Isaac Lab 3.0 판. 관측 그룹: policy(교사 130) / critic(256) / student(1601)."""
from __future__ import annotations

from dataclasses import MISSING

from isaaclab_physx.physics import PhysxCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from igris_c_wbt.assets.igris_c import (ANCHOR_BODY_NAME, CONTACT_ALLOWED_REGEX, EE_BODY_NAMES, STUDENT_JOINT_NAMES,
                                        TRACK_BODY_NAMES)
from igris_c_wbt.tasks.tracking import mdp

VELOCITY_RANGE = {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (-0.2, 0.2),
                  "roll": (-0.52, 0.52), "pitch": (-0.52, 0.52), "yaw": (-0.78, 0.78)}
POLICY_JOINTS = SceneEntityCfg("robot", joint_names=list(STUDENT_JOINT_NAMES), preserve_order=True)
HISTORY = 20


@configclass
class TrackingSceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground", terrain_type="plane", collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(friction_combine_mode="multiply", restitution_combine_mode="multiply",
                                                        static_friction=1.0, dynamic_friction=1.0, restitution=0.0),
    )
    robot: ArticulationCfg = MISSING
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DistantLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0))
    sky_light = AssetBaseCfg(prim_path="/World/skyLight", spawn=sim_utils.DomeLightCfg(color=(0.13, 0.13, 0.13), intensity=1000.0))
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/(?!joints).*", history_length=3, track_air_time=True)


@configclass
class CommandsCfg:
    motion = mdp.MotionCommandCfg(
        asset_name="robot", anchor_body_name=ANCHOR_BODY_NAME, body_names=list(TRACK_BODY_NAMES),
        pose_range={"x": (-0.05, 0.05), "y": (-0.05, 0.05), "z": (-0.01, 0.01),
                    "roll": (-0.1, 0.1), "pitch": (-0.1, 0.1), "yaw": (-0.2, 0.2)},
        velocity_range=VELOCITY_RANGE, joint_position_range=(-0.1, 0.1),
    )


@configclass
class ActionsCfg:
    joint_pos = mdp.JointPositionActionCfg(asset_name="robot", joint_names=list(STUDENT_JOINT_NAMES), preserve_order=True,
                                           scale=0.25, use_default_offset=True)


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        command = ObsTerm(func=mdp.generated_commands, params={"command_name": "motion"})
        motion_anchor_pos_b = ObsTerm(func=mdp.motion_anchor_pos_b, params={"command_name": "motion"}, noise=Unoise(n_min=-0.25, n_max=0.25))
        motion_anchor_ori_b = ObsTerm(func=mdp.motion_anchor_ori_b, params={"command_name": "motion"}, noise=Unoise(n_min=-0.05, n_max=0.05))
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.5, n_max=0.5))
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": POLICY_JOINTS}, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, params={"asset_cfg": POLICY_JOINTS}, noise=Unoise(n_min=-0.5, n_max=0.5))
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class PrivilegedCfg(ObsGroup):
        command = ObsTerm(func=mdp.generated_commands, params={"command_name": "motion"})
        motion_anchor_pos_b = ObsTerm(func=mdp.motion_anchor_pos_b, params={"command_name": "motion"})
        motion_anchor_ori_b = ObsTerm(func=mdp.motion_anchor_ori_b, params={"command_name": "motion"})
        body_pos = ObsTerm(func=mdp.robot_body_pos_b, params={"command_name": "motion"})
        body_ori = ObsTerm(func=mdp.robot_body_ori_b, params={"command_name": "motion"})
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": POLICY_JOINTS})
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, params={"asset_cfg": POLICY_JOINTS})
        actions = ObsTerm(func=mdp.last_action)

    @configclass
    class StudentCfg(ObsGroup):
        """로브로스 배포 계약(1601): 히스토리 5항×20 + 모션 7항. 순서 고정."""
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": POLICY_JOINTS}, noise=Unoise(n_min=-0.01, n_max=0.01), history_length=HISTORY)
        joint_vel = ObsTerm(func=mdp.joint_vel_lpf, params={"cutoff_hz": 16.0, "asset_cfg": POLICY_JOINTS}, noise=Unoise(n_min=-0.5, n_max=0.5), history_length=HISTORY)
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05), history_length=HISTORY)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel_lpf, params={"cutoff_hz": 50.0}, noise=Unoise(n_min=-0.2, n_max=0.2), history_length=HISTORY)
        actions = ObsTerm(func=mdp.last_action, history_length=HISTORY)
        motion_joint_pos = ObsTerm(func=mdp.motion_joint_pos, params={"command_name": "motion"})
        motion_joint_vel = ObsTerm(func=mdp.motion_joint_vel_lpf, params={"cutoff_hz": 8.0, "command_name": "motion"})
        motion_anchor_pos_z = ObsTerm(func=mdp.motion_anchor_pos_z, params={"command_name": "motion"})
        motion_anchor_ori_b = ObsTerm(func=mdp.motion_anchor_ori_b_yawfree, params={"command_name": "motion"})
        motion_body_pos_b = ObsTerm(func=mdp.motion_body_pos_b, params={"command_name": "motion"})
        motion_anchor_lin_vel_b = ObsTerm(func=mdp.motion_anchor_lin_vel_b_lpf, params={"cutoff_hz": 8.0, "command_name": "motion"})
        motion_anchor_ang_vel_b = ObsTerm(func=mdp.motion_anchor_ang_vel_b_lpf, params={"cutoff_hz": 8.0, "command_name": "motion"})

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: PrivilegedCfg = PrivilegedCfg()
    student: StudentCfg = StudentCfg()


@configclass
class EventCfg:
    physics_material = EventTerm(func=mdp.randomize_rigid_body_material, mode="startup",
                                 params={"asset_cfg": SceneEntityCfg("robot", body_names=".*"),
                                         "static_friction_range": (0.3, 1.6), "dynamic_friction_range": (0.3, 1.2),
                                         "restitution_range": (0.0, 0.5), "num_buckets": 64})
    add_joint_default_pos = EventTerm(func=mdp.randomize_joint_default_pos, mode="startup",
                                      params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"]),
                                              "pos_distribution_params": (-0.01, 0.01), "operation": "add"})
    base_com = EventTerm(func=mdp.randomize_rigid_body_com, mode="startup",
                         params={"asset_cfg": SceneEntityCfg("robot", body_names=ANCHOR_BODY_NAME),
                                 "com_range": {"x": (-0.025, 0.025), "y": (-0.05, 0.05), "z": (-0.05, 0.05)}})
    push_robot = EventTerm(func=mdp.push_by_setting_velocity, mode="interval", interval_range_s=(1.0, 3.0),
                           params={"velocity_range": VELOCITY_RANGE})


@configclass
class RewardsCfg:
    motion_global_anchor_pos = RewTerm(func=mdp.motion_global_anchor_position_error_exp, weight=0.5, params={"command_name": "motion", "std": 0.3})
    motion_global_anchor_ori = RewTerm(func=mdp.motion_global_anchor_orientation_error_exp, weight=0.5, params={"command_name": "motion", "std": 0.4})
    motion_body_pos = RewTerm(func=mdp.motion_relative_body_position_error_exp, weight=1.0, params={"command_name": "motion", "std": 0.3})
    motion_body_ori = RewTerm(func=mdp.motion_relative_body_orientation_error_exp, weight=1.0, params={"command_name": "motion", "std": 0.4})
    motion_body_lin_vel = RewTerm(func=mdp.motion_global_body_linear_velocity_error_exp, weight=1.0, params={"command_name": "motion", "std": 1.0})
    motion_body_ang_vel = RewTerm(func=mdp.motion_global_body_angular_velocity_error_exp, weight=1.0, params={"command_name": "motion", "std": 3.14})
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.1)
    joint_limit = RewTerm(func=mdp.joint_pos_limits, weight=-10.0, params={"asset_cfg": POLICY_JOINTS})
    undesired_contacts = RewTerm(func=mdp.undesired_contacts, weight=-0.1,
                                 params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=[CONTACT_ALLOWED_REGEX]), "threshold": 1.0})


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    anchor_pos = DoneTerm(func=mdp.bad_anchor_pos_z_only, params={"command_name": "motion", "threshold": 0.25})
    anchor_ori = DoneTerm(func=mdp.bad_anchor_ori, params={"asset_cfg": SceneEntityCfg("robot"), "command_name": "motion", "threshold": 0.8})
    ee_body_pos = DoneTerm(func=mdp.bad_motion_body_pos_z_only, params={"command_name": "motion", "threshold": 0.25, "body_names": list(EE_BODY_NAMES)})


@configclass
class TrackingEnvCfg(ManagerBasedRLEnvCfg):
    scene: TrackingSceneCfg = TrackingSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 10.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physics = PhysxCfg(gpu_max_rigid_patch_count=10 * 2**15)
        self.viewer.eye = (1.5, 1.5, 1.5)
        self.viewer.origin_type = "asset_root"
        self.viewer.asset_name = "robot"
