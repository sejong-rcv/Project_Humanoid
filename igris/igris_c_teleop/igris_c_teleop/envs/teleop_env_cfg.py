"""IGRIS-C 상체 teleop 환경 (자유 조작)."""

import isaaclab.envs.mdp as base_mdp
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import GroundPlaneCfg
from isaaclab.sim.utils.stage import use_stage
from isaaclab.utils.configclass import configclass

from igris_c_teleop.assets.igris_c import (
    IGRIS_C_TELEOP_FULL_CFG,
    TELEOP_FULL_URDF,
    anchor_pelvis,
    filter_wrist_self_collisions,
)
from igris_c_teleop.ik.pink_cfg import IGRIS_UPPER_BODY_IK_ACTION_CFG, WAIST_JOINT_NAMES
from igris_c_teleop.retargeting.pipeline import build_igris_pipeline


def _anchor_pelvis_event(env, env_ids):
    """골반 월드 앵커 + 손목 self-collision 필터를 스테이지에 저작한다.

    ``mode="prestartup"``에서만 호출해야 한다. 두 함수 모두 USD 저작이라 PhysX가 articulation을
    파싱하기 전(= 첫 ``sim.reset()`` 전)에 끝나야 하는데, Isaac Lab 3.0의 ``mode="startup"``은
    ``ManagerBasedEnv.__init__``에서 ``sim.reset()`` **뒤에** 실행된다(manager_based_rl_env.py:143).
    ``prestartup``은 씬 생성 직후·``sim.reset()`` 직전에 실행된다(manager_based_env.py:197-200).
    """
    robot_cfg = env.scene["robot"].cfg
    # InteractiveScene이 이미 {ENV_REGEX_NS}를 치환해 두므로 format은 보통 no-op다.
    prim_path_expr = robot_cfg.prim_path.format(ENV_REGEX_NS=env.scene.env_regex_ns)
    suffix = prim_path_expr.split(env.scene.env_regex_ns, 1)[-1]
    with use_stage(env.sim.stage):
        for env_prim_path in env.scene.env_prim_paths:
            robot_prim = f"{env_prim_path}{suffix}"
            anchor_pelvis(robot_prim)
            # Task 4에서 확인: Link_Wrist_Yaw/Pitch 콜라이더 겹침(~15.6mm)이 Wrist_Roll을 0.39rad 재밍 — 필터 필수
            filter_wrist_self_collisions(robot_prim)


@configclass
class IgrisCTeleopSceneCfg(InteractiveSceneCfg):
    robot: ArticulationCfg = IGRIS_C_TELEOP_FULL_CFG
    ground = AssetBaseCfg(prim_path="/World/GroundPlane", spawn=GroundPlaneCfg())
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0),
    )


@configclass
class ActionsCfg:
    # 필드 순서 = 액션 텐서 순서: [pink 36 | waist 3] = 39D
    upper_body_ik = IGRIS_UPPER_BODY_IK_ACTION_CFG
    waist = JointPositionActionCfg(
        asset_name="robot",
        joint_names=WAIST_JOINT_NAMES,
        preserve_order=True,
        use_default_offset=False,
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        actions = ObsTerm(func=base_mdp.last_action)
        joint_pos = ObsTerm(func=base_mdp.joint_pos, params={"asset_cfg": SceneEntityCfg("robot")})
        joint_vel = ObsTerm(func=base_mdp.joint_vel, params={"asset_cfg": SceneEntityCfg("robot")})
        root_pos = ObsTerm(func=base_mdp.root_pos_w, params={"asset_cfg": SceneEntityCfg("robot")})
        root_rot = ObsTerm(func=base_mdp.root_quat_w, params={"asset_cfg": SceneEntityCfg("robot")})

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False

    policy: PolicyCfg = PolicyCfg()


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=base_mdp.time_out, time_out=True)


@configclass
class EventCfg:
    # prestartup: 씬 prim 생성 후 · 첫 sim.reset() 전 (Task 4의 호출 타이밍 계약)
    anchor_pelvis = EventTerm(func=_anchor_pelvis_event, mode="prestartup")
    # Isaac Lab 3.0의 scene/articulation reset은 기본 관절 상태를 sim에 쓰지 않는다.
    # cfg.init_state.joint_pos(손목 롤 ±0.5236 등)를 실제로 적용하려면 이 항이 필요하다.
    reset_to_default = EventTerm(func=base_mdp.reset_scene_to_default, mode="reset")


@configclass
class IgrisCTeleopEnvCfg(ManagerBasedRLEnvCfg):
    # replicate_physics=False: prestartup 이벤트(USD 레벨 저작)는 씬 복제와 함께 쓸 수 없다
    # (EventManager가 RuntimeError를 던진다). teleop은 num_envs=1이라 비용이 없다.
    scene: IgrisCTeleopSceneCfg = IgrisCTeleopSceneCfg(num_envs=1, env_spacing=2.5, replicate_physics=False)
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    commands = None
    rewards = None
    curriculum = None

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 600.0
        self.sim.dt = 1 / 200
        self.sim.render_interval = 2
        self.actions.upper_body_ik.controller.urdf_path = TELEOP_FULL_URDF

        # isaaclab_teleop은 isaacteleop을 eager import한다 — 모듈 상단에 두면 이 cfg의
        # kit-비의존 import 경로가 isaacteleop에 묶이므로 여기서 지연 import한다.
        from isaaclab_teleop import IsaacTeleopCfg, XrCfg

        # 앵커를 골반 아래 0.30m로 내려 조작자 시선 원점을 로봇 기준에 맞춘다(G1과 동일).
        self.xr = XrCfg(anchor_pos=(0.0, 0.0, -0.30), anchor_rot=(0.0, 0.0, 0.0, 1.0))
        self.isaac_teleop = IsaacTeleopCfg(
            pipeline_builder=build_igris_pipeline,
            sim_device=self.sim.device,
            xr_cfg=self.xr,
        )
