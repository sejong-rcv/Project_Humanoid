"""IGRIS-C teleop 로봇 설정 (Isaac Lab 3.0)."""

from pathlib import Path

from igris_c_teleop import ASSETS_DIR

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

# 기존 검증된 변환본 재사용 (손목·핸드 드라이브 게인이 USD에 저작됨; igris_c_isaacsim_public은 읽기 전용 참조)
# 주의: 이 USD는 configuration/ 형제 디렉터리로 상대 참조가 걸린 컴포지션 래퍼다. 절대 경로로만 참조하고
# 복사·이동하지 말 것.
IGRIS_C_SRC_ASSETS = Path(
    "/home/rcv/workspace/Project_Humanoid/igris/igris_c_isaacsim_public/source/robros_lab"
    "/robros_lab/assets/robots/robros/igris_c/from_urdf"
)
TELEOP_FULL_USD = str(IGRIS_C_SRC_ASSETS / "usd" / "extras" / "wrist_hand_independent" / "igris_c.usd")
TELEOP_FULL_URDF = str(ASSETS_DIR / "urdf" / "igris_c_teleop_full.urdf")

# 골반(=월드 앵커 대상) 링크. base_link는 몸통이며, 허리 체인이 이 링크까지 내려온 뒤 다리가 붙는다.
PELVIS_LINK = "Link_Waist_Pitch"

# 변환 USD의 손목 콜라이더 결함 회피용 self-collision 필터 쌍.
# Link_Wrist_Yaw_*와 Link_Wrist_Pitch_*는 관절 2개 거리(사이에 Joint_Wrist_Roll_*만 있음)라
# self-collision 대상인데, convex hull이 rest pose에서 이미 겹친다(AABB 최소축 약 15.6 mm 관통).
# 그 결과 enabled_self_collisions=True에서 손목 롤이 목표각에 도달하지 못한다(측정 오차 약 0.39 rad).
WRIST_SELF_COLLISION_FILTERS = (
    ("Link_Wrist_Yaw_Left", "Link_Wrist_Pitch_Left"),
    ("Link_Wrist_Yaw_Right", "Link_Wrist_Pitch_Right"),
)

# 게인 출처: igris_c_isaacsim_public robros.py IGRISC_EXPLICIT_ACTUATOR (delay/slack 제외)
IGRIS_C_TELEOP_ACTUATORS = {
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
    # 손목/핸드: USD에 저작된 드라이브 게인(100/1) 사용
    "wrist": ImplicitActuatorCfg(
        joint_names_expr=["Joint_Wrist_.*"], stiffness=None, damping=None,
    ),
    "hands": ImplicitActuatorCfg(
        joint_names_expr=["[lr]_[0-9]+_joint_.*"], stiffness=None, damping=None,
    ),
}

IGRIS_C_TELEOP_FULL_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path=TELEOP_FULL_USD,
        activate_contact_sensors=False,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False, max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=8, solver_velocity_iteration_count=4,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.961),
        joint_pos={
            ".*_Hip_Pitch_.*": -0.2, ".*_Hip_Roll_.*": 0.0, ".*_Hip_Yaw_.*": 0.0,
            ".*_Knee_Pitch_.*": 0.3, ".*_Ankle_Pitch_.*": -0.1, ".*_Ankle_Roll_.*": 0.0,
            ".*_Waist_.*": 0.0,
            ".*_Shoulder_Pitch_Left": 0.13, ".*_Shoulder_Roll_Left": 0.13,
            ".*_Shoulder_Yaw_Left": 0.0, ".*_Elbow_Pitch_Left": -0.3,
            ".*_Shoulder_Pitch_Right": 0.13, ".*_Shoulder_Roll_Right": -0.13,
            ".*_Shoulder_Yaw_Right": -0.0, ".*_Elbow_Pitch_Right": -0.3,
            ".*_Wrist_Yaw_.*": 0.0, ".*_Wrist_Pitch_.*": 0.0,
            "Joint_Wrist_Roll_Left": 0.523598776, "Joint_Wrist_Roll_Right": -0.523598776,
            "[lr]_[0-9]+_joint_.*": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    actuators=IGRIS_C_TELEOP_ACTUATORS,
    soft_joint_pos_limit_factor=0.98,
)


def anchor_pelvis(robot_prim_path: str) -> None:
    """spawn된 로봇의 골반(Link_Waist_Pitch)을 현재 위치에서 월드에 용접한다.

    root(base_link=몸통)는 자유 상태로 두어 허리 관절이 상체를 기울일 수 있게 한다.
    ``Articulation(cfg)`` 생성 직후(= prim이 스테이지에 올라온 뒤), ``sim.reset()`` 이전에 호출해야 한다.
    """
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    stage = sim_utils.get_current_stage()
    pelvis_path = f"{robot_prim_path}/{PELVIS_LINK}"
    pelvis = stage.GetPrimAtPath(pelvis_path)
    assert pelvis.IsValid(), f"pelvis prim not found: {pelvis_path}"
    joint = UsdPhysics.FixedJoint.Define(stage, f"{robot_prim_path}/pelvis_world_anchor")
    joint.CreateBody1Rel().SetTargets([pelvis.GetPath()])
    # body0 미지정 = 월드 고정. localPose0(월드 프레임)를 골반의 현재 월드 포즈로 설정.
    xform = UsdGeom.Xformable(pelvis).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    pos = xform.ExtractTranslation()
    quat = xform.ExtractRotationQuat()
    joint.CreateLocalPos0Attr().Set(Gf.Vec3f(pos[0], pos[1], pos[2]))
    joint.CreateLocalRot0Attr().Set(
        Gf.Quatf(quat.GetReal(), *(float(v) for v in quat.GetImaginary()))
    )


def filter_wrist_self_collisions(robot_prim_path: str) -> None:
    """겹쳐 있는 손목 콜라이더 쌍(:data:`WRIST_SELF_COLLISION_FILTERS`)의 self-collision을 해제한다.

    몸통·팔의 self-collision은 그대로 두고(``enabled_self_collisions=True``) 손목 롤을 잠그는
    쌍만 제외한다. ``anchor_pelvis``와 마찬가지로 spawn 직후·``sim.reset()`` 이전에 호출해야 한다.
    """
    from pxr import UsdPhysics

    stage = sim_utils.get_current_stage()
    for link_a, link_b in WRIST_SELF_COLLISION_FILTERS:
        prim_a = stage.GetPrimAtPath(f"{robot_prim_path}/{link_a}")
        prim_b = stage.GetPrimAtPath(f"{robot_prim_path}/{link_b}")
        assert prim_a.IsValid() and prim_b.IsValid(), f"link prim not found: {link_a} / {link_b}"
        UsdPhysics.FilteredPairsAPI.Apply(prim_a).CreateFilteredPairsRel().AddTarget(prim_b.GetPath())
