"""Isaac Sim 전용 — Isaac python(~/isaacsim/python.sh)에서만 import 가능.

Isaac `World`에 rcv_worker 로봇 USD + 테이블(FixedCuboid) + 박스 2개
(DynamicCuboid) + 물리 material 을 구성하고, arm dof 인덱스 매핑과 lock 관절
(lift/head)을 확정한다. import 경로는 Isaac Sim 6.0(Kit 110)의
`isaacsim.core.api.*`(구 omni.isaac.core) 네임스페이스를 사용한다.
"""
from dataclasses import dataclass
import numpy as np
from umi_verifier.types import JOINT_ORDER

# box_front_contact 필터 그룹은 이 순서로 만든다 → ReplayController가 열 인덱스로 해석
#   0: left pad(l_gripper), 1: right pad(r_gripper), 2: /World/table, 3: /World/box_rear
CONTACT_FILTER_ORDER = ("left", "right", "table", "rear")
CONTACT_MAX_COUNT = 20
# contact view 는 씬 안정화 후 늦게 생성해야 gripper collision 재-콜킹으로 인한 sim view
# 무효화를 피할 수 있다 (task-12 report §contact 참조).
CONTACT_VIEW_SETTLE_STEPS = 20
# 잠금 관절(lift/head)은 토르소 무게를 이기고 목표값을 강체처럼 유지해야 IK(kinematic lock)와
# 정합된다. 균일 kp=600 으론 lift 가 -0.5 → -0.2 로 처짐 → 고강성 드라이브로 고정.
LOCK_DRIVE_STIFFNESS = 5.0e5
LOCK_DRIVE_DAMPING = 5.0e4


def _locked_joints(cfg):
    # lift는 IK 서버의 lock 값과 반드시 일치해야 함 (sim-IK 정합) — config가 단일 출처
    return {"lift_joint": cfg["scene"]["lift_position"],
            "head_joint1": 0.0, "head_joint2": 0.0}


def _initial_arm_q(cfg):
    """JOINT_ORDER(arm_l_joint1..7 + arm_r_joint1..7) 순 초기 팔 자세 14-벡터.

    scene.initial_arm_joints(실기 홈 자세, 2026-07-10 사용자 지정)를 읽고, 없으면 영벡터(구 동작).
    이 값은 IK 서버 첫 solve 시드(rcv_worker.yml cspace.default_joint_position 의 팔 14값)와
    반드시 일치해야 sim 시작 자세와 IK warm-start 가 같은 홈에서 출발한다.
    """
    ia = cfg["scene"].get("initial_arm_joints")
    if not ia:
        return np.zeros(len(JOINT_ORDER))
    q = np.asarray(list(ia["left"]) + list(ia["right"]), dtype=float)
    assert q.shape[0] == len(JOINT_ORDER), \
        f"initial_arm_joints must be 7+7, got {q.shape}"
    return q


@dataclass
class SceneHandles:
    robot: object
    table: object
    box_front: object
    box_rear: object
    box_front_contact: object  # RigidPrim contact view over /World/box_front (4 filters)
    left_tcp_path: str
    right_tcp_path: str
    arm_dof_indices: np.ndarray
    locked_dof: dict          # dof_index -> position
    arm_home: np.ndarray      # 초기 팔 자세(14, JOINT_ORDER 순) — 리셋/hold 시작 자세


def _find_prim_path_by_name(stage, name: str) -> str:
    for prim in stage.Traverse():
        if prim.GetName() == name:
            return str(prim.GetPath())
    raise RuntimeError(f"prim named {name!r} not found in stage")


def _collision_prims(stage, root_path: str) -> list:
    """root_path 서브트리에서 UsdPhysics.CollisionAPI 가 붙은 프림들."""
    from pxr import Usd, UsdPhysics
    root = stage.GetPrimAtPath(root_path)
    if not root or not root.IsValid():
        return []
    return [p for p in Usd.PrimRange(root) if p.HasAPI(UsdPhysics.CollisionAPI)]


def _apply_contact_reporters(stage, paths) -> None:
    """reset(콜킹) 전에 contact report API(threshold 0)를 미리 적용.

    articulation init 시 gripper collision 셰이프가 삭제/재생성되므로, contact tensor
    view 는 reset 이후에 만들어야 한다. 그때 스키마를 또 authoring 하면 재-콜킹으로 다시
    무효화되므로, 리포터는 reset 전에 붙여두고 view 는 prepare_contact_sensors=False 로 만든다.
    """
    from pxr import PhysxSchema
    for p in paths:
        prim = stage.GetPrimAtPath(p)
        if not prim or not prim.IsValid():
            continue
        api = (PhysxSchema.PhysxContactReportAPI(prim)
               if prim.HasAPI(PhysxSchema.PhysxContactReportAPI)
               else PhysxSchema.PhysxContactReportAPI.Apply(prim))
        api.CreateThresholdAttr().Set(0)


def _limit_robot_collision_to_pads(stage, robot_root: str) -> tuple:
    """로봇 콜라이더를 패드(그리퍼/tcp) 서브트리만 남기고 끈다(reset 전 authoring).

    책임 분담(스펙): 팔 링크의 자기/월드 충돌 검증은 Tier1(cuRobo — self-collision 구 모델 +
    world 모델)이 kinematic 하게 수행한다. 물리 Tier2 가 필요로 하는 접촉은 패드↔box_front 와
    box↔table/box_rear 뿐이다. 그런데 자산엔 링크 메시 콜라이더 20개가 인스턴스 프록시 뒤에
    숨어 있고(평면 순회론 그리퍼 구 2개만 보임 — task-12/13 의 잘못된 전제), IK 월드모델은
    의도적으로 table-only 라서(§ik.world_obstacles) 오른팔이 고정 box_rear 부피를 합법적으로
    관통한다 → 무한질량 box_rear 의 접촉 제약이 오른팔을 게인 무관하게 밀어내(정적 ~kN·m 유령
    부하, 우 TCP 8cm 표류) 파지가 성립 불가였다(실측: contact-pair 덤프, 61/61 스텝
    r5..r_gripper↔box_rear, 팔↔table, head↔base 상시 접촉). 링크 콜라이더는 검증에 기여하지
    않고 유령 힘만 주입하므로 패드 외 전부 비활성한다.

    인스턴스 프록시엔 authoring 불가 → 먼저 서브트리 인스턴스화를 해제한다(성능 영향 미미).
    """
    from pxr import Usd, UsdPhysics
    root = stage.GetPrimAtPath(robot_root)
    n_deinst = 0
    for p in Usd.PrimRange(root):
        if p.IsInstanceable():
            p.SetInstanceable(False)
            n_deinst += 1
    keep = ("l_gripper", "r_gripper")   # blade(팜) 메시 콜라이더 유지
    # tcp 구(반경 1cm, USD 가 PhysicsCollisionAPI 를 부여한 마커)는 끈다: 구 중심이 palm 면보다
    # 박스 쪽으로 1.7/2.1mm 나와 있어 구 표면이 palm 면을 ~12mm 앞지른다 → 켜두면 palm 이 닿기
    # 전에 구가 박스를 집는 tip-파지가 은밀히 재현된다(게다가 구 접촉은 left_tcp/right_tcp
    # "바디"에 귀속되어 l_gripper 필터 열에 안 잡혀 파지 감지가 무너짐 — 실측: 좌패드 접촉 1%).
    # palm 파지는 blade 넓은 면(l_gripper 바디 메시)이 유일한 파지 접촉이어야 한다
    # (palm-grasp-redesign-report.md §tcp-sphere).
    drop_tcp = ("left_tcp", "right_tcp")
    n_off, n_keep = 0, 0
    for p in Usd.PrimRange(root):
        if p.HasAPI(UsdPhysics.CollisionAPI):
            parts = str(p.GetPath()).split("/")
            if any(k in parts for k in keep) and not any(k in parts for k in drop_tcp):
                n_keep += 1
                continue
            UsdPhysics.CollisionAPI(p).CreateCollisionEnabledAttr().Set(False)
            n_off += 1
    # 패드(그리퍼) 몸체와 table 의 기생 접촉만 차단한다(FilteredPairsAPI, 몸체 프림에 authoring —
    # 인스턴스 프록시 아님). table 필터 유지 근거: 에피소드 경계(settle/reset 의 arm 초기자세,
    # prime teleport 과도기)는 Tier1 검증 궤적 밖이라 거기서의 우발적 blade↔table 스침이 유령
    # 임펄스를 주입할 수 있다. 검증 궤적 중엔 blade 하단이 table 상판 위 ≥2cm(파지 TCP 0.75 −
    # blade 연장 0.03 = 0.72 > 0.70)라 이 필터는 판정에 영향을 주지 않는다.
    # box_rear 필터는 palm 파지 재설계에서 제거했다: blade-down palm 파지에선 blade 가 box_rear
    # 공간에 들어가지 않고(place 시 blade 하단 = TCP 0.85−0.03 = 0.82 ≥ rear 상판 0.80 + 2cm,
    # 좌우 palm 은 운반 박스 측면 바깥이라 rear xy 풋프린트 밖), 필터를 빼면 sim 이 pad↔rear
    # 접촉을 정직하게 감지한다 — 설계가 틀어져 blade 가 고정 rear 를 치면 그 반력이 추종오차/
    # 안착실패로 드러나 검증이 실패한다(palm-grasp-redesign-report.md §collision).
    from pxr import Sdf
    for p in Usd.PrimRange(root):
        if p.GetName() in ("l_gripper", "r_gripper", "left_tcp", "right_tcp") \
                and p.HasAPI(UsdPhysics.RigidBodyAPI):
            fp = (UsdPhysics.FilteredPairsAPI(p) if p.HasAPI(UsdPhysics.FilteredPairsAPI)
                  else UsdPhysics.FilteredPairsAPI.Apply(p))
            rel = fp.CreateFilteredPairsRel()
            rel.AddTarget(Sdf.Path("/World/table"))
    return n_deinst, n_off, n_keep


def _disable_robot_collision(stage, robot_root: str) -> int:
    """로봇의 모든 콜라이더(rcv_worker 는 그리퍼 구 2개뿐) 충돌을 끈다.

    kinematic 재생에서 팔은 tier1 이 검증한 무-충돌 궤적을 그대로 따르고, 전면 박스는 손 중점에
    얹어 kinematic 으로 운반하므로 로봇의 물리 접촉이 전혀 필요없다. FilteredPairsAPI 는 이 설치의
    그리퍼 구 콜라이더에 대해 실질 효과가 없었다(실측: 박스가 여전히 0.55m 밀림). 따라서 콜라이더를
    직접 비활성(CollisionEnabled=False)한다. box↔table, box_front↔box_rear 충돌은 유지 →
    낙하/안착은 실제 물리로 검증. 위치제어된 팔 구가 박스 면을 관통해 접촉이 폭발(박스 수 m 비산)
    하는 것을 근본 차단한다.
    """
    from pxr import UsdPhysics
    n = 0
    for p in _collision_prims(stage, robot_root):
        UsdPhysics.CollisionAPI(p).CreateCollisionEnabledAttr().Set(False)
        n += 1
    return n


def _make_compliant(material, stiffness: float, damping: float) -> None:
    """physics material 에 PhysX 순응 접촉(compliant contact)을 켠다(reset 전 authoring).

    그리퍼가 반경 1cm 구(중심=tcp)라서 압착 명령(손간거리<박스폭, 유닛테스트 계약)은 구-박스면
    간섭을 최소 10mm 강제한다. 강체 접촉은 이 간섭을 허용하지 않아 구가 면을 타고 밀려나고
    (우 TCP +z 8cm 표류 = GRASP_FAIL/TRACKING_DIVERGE 의 근본 원인 — 접촉 제약이 kp 무관하게
    오른팔 관절/lift 로 오차를 전가), 박스를 비산시킬 수도 있다. 접촉을 스프링-댐퍼로 바꾸면
    간섭 10mm × stiffness(N/m) 의 유한한 압착력이 생겨 구가 명령 자세까지 침투하며 파지력이
    형성된다(예: 3000 N/m × 10mm = 30N/패드; 0.5kg 박스 인양에 필요한 건 μ=1.2 에서 ~2N/패드).
    """
    from pxr import PhysxSchema
    prim = material.material.GetPrim()
    api = (PhysxSchema.PhysxMaterialAPI(prim) if prim.HasAPI(PhysxSchema.PhysxMaterialAPI)
           else PhysxSchema.PhysxMaterialAPI.Apply(prim))
    api.CreateCompliantContactStiffnessAttr().Set(float(stiffness))
    api.CreateCompliantContactDampingAttr().Set(float(damping))


def _author_tcp_mass(stage, root_path: str, mass: float) -> int:
    """tcp 강체(left_tcp/right_tcp)에 질량을 authoring 한다(reset 전).

    자산의 tcp 프림은 PhysicsRigidBodyAPI 만 있고 질량 미지정 → PhysX 가 1cm 구 부피×기본밀도로
    ~4g 을 유도한다. 4g 말단 강체 + 54kg 베이스의 극단 질량비는 반복 솔버에 유령 내력을 만들고
    접촉 응답을 왜곡한다(실측: 50g 부여 시 최초로 양패드 동시 접촉 발생). 물리적으로도 패드
    질량 ~50g 이 타당하다.
    """
    from pxr import Usd, UsdPhysics
    n = 0
    for p in Usd.PrimRange(stage.GetPrimAtPath(root_path)):
        if p.GetName() in ("left_tcp", "right_tcp") and p.HasAPI(UsdPhysics.RigidBodyAPI):
            api = (UsdPhysics.MassAPI(p) if p.HasAPI(UsdPhysics.MassAPI)
                   else UsdPhysics.MassAPI.Apply(p))
            api.CreateMassAttr().Set(float(mass))
            n += 1
    return n


def _clamp_lift_limit(stage, root_path: str, lift_pos: float, margin: float) -> bool:
    """lift_joint 의 joint limit 을 잠금 목표 ±margin 으로 클램프한다(reset 전 authoring).

    lift 를 drive 강성만으로 잠그면 딜레마가 생긴다(실측 스윕): lock 강성 5e5 는 lift 를 강체로
    잡지만 250:1 강성비가 articulation 해를 ill-conditioning 시켜 오른팔 r1 이 타깃에서 0.13rad
    동결(우 TCP 8cm 상방 → 파지 불가); 2e4 로 낮추면 팔은 풀리지만(관절 p95 0.046rad) 팔 drive
    반력이 lift 를 궤적 중 ~4.5cm 밀어올린다. → lift 는 joint LIMIT(±margin, 단측 위치 제약)으로
    기계적으로 핀하고 drive 는 온건한 강성으로 둔다. 셋포인트가 자산 하한(-0.5)과 정확히 일치해
    limit 제약이 상시 활성인 문제도 함께 해소된다(창의 중심으로 이동).
    """
    from pxr import Usd, UsdPhysics
    root = stage.GetPrimAtPath(root_path)
    for p in Usd.PrimRange(root):
        if p.GetName() == "lift_joint" and p.IsA(UsdPhysics.PrismaticJoint):
            j = UsdPhysics.PrismaticJoint(p)
            j.GetLowerLimitAttr().Set(float(lift_pos - margin))
            j.GetUpperLimitAttr().Set(float(lift_pos + margin))
            return True
    return False


def _set_solver_iterations(stage, root_path: str, pos_iters: int, vel_iters: int) -> int:
    """articulation solver 반복수(position/velocity iteration count)를 올린다.

    PhysX 기본(≈4/1)에선 14-dof arm 을 IK 해로 드라이브해도 결합된 다관절 drive 제약이
    스텝당 완전 수렴하지 않아, 무부하(중력 off·무접촉)인데도 관절이 목표에서 0.15rad(평균)
    /0.4rad(최대) 어긋난 정상상태에 고착한다(스텝 100→3000 불변, 실측). 반복수를 올리면
    이 결합 잔차가 준다. reset(콜킹) 전에 authoring — 런타임 Apply 는 전역 물리 resync 로
    tensor view 무효화("Failed to get DOF positions").
    """
    from pxr import Usd, UsdPhysics, PhysxSchema
    root = stage.GetPrimAtPath(root_path)
    n = 0
    for p in Usd.PrimRange(root):
        if p.HasAPI(UsdPhysics.ArticulationRootAPI):
            api = (PhysxSchema.PhysxArticulationAPI(p)
                   if p.HasAPI(PhysxSchema.PhysxArticulationAPI)
                   else PhysxSchema.PhysxArticulationAPI.Apply(p))
            api.CreateSolverPositionIterationCountAttr().Set(int(pos_iters))
            api.CreateSolverVelocityIterationCountAttr().Set(int(vel_iters))
            n += 1
    return n


def _author_drive_gains(stage, root_path: str, cfg) -> int:
    """arm/lift/head 관절 drive 의 stiffness/damping 을 USD 에 직접 authoring 한다(reset 전).

    핵심: articulation controller.set_gains(save_to_usd=False)는 physics view 에만 쓰는데 이
    자산 관절 drive 의 authored stiffness=0(위치 강성 없음, damping-only 속도 드라이브)이라
    set_gains 로는 위치 추종이 안 붙는다(실측: 목표 0.5 로 밀어도 팔이 안 움직임, err 평탄 0.5).
    USD drive:{angular|linear}:physics:stiffness/damping 을 reset 전에 authoring 하면 PhysX 가
    이를 위치 드라이브로 초기화 → 드라이브 타깃 추종이 성립한다. arm=cfg kp/kd, lift/head=LOCK.

    단위 주의(실측 확인): USD angular drive 의 stiffness/damping 은 '도(deg)당 토크' — PhysX
    view 는 이를 ×(180/π)≈57.3 해서 rad당으로 읽는다(authored 5e4 → view 2.86e6). config 값은
    rad당 의미이므로 angular 엔 ÷(180/π) 로 변환해 authoring 한다(linear 는 그대로). 이 변환
    없이는 유효 게인이 의도의 57.3배가 되어 maxForce 에 조기 포화(오차 0.035rad 에 bang-bang).
    """
    import math
    from pxr import Usd, UsdPhysics
    deg = 180.0 / math.pi   # rad당 게인 → 도당 게인 변환 제수
    kp = float(cfg["physics"]["drive_stiffness"])
    kd = float(cfg["physics"]["drive_damping"])
    # 손목(joint5/6/7) 은 근위 관절 운동의 관성 커플링을 받아 tool-roll 이 표류(오른팔 near-singular
    # reach-across 파지에서 r7 이 ~0.5rad 표류→offset TCP 가 ~0.1m 어긋나 파지 접촉 실패). 손목만
    # 별도 고강성으로 pin 하면 표류가 준다. 미설정 시 arm kp/kd 사용.
    wkp = float(cfg["physics"].get("wrist_drive_stiffness", kp))
    wkd = float(cfg["physics"].get("wrist_drive_damping", kd))
    wrist = {j for j in JOINT_ORDER if j[-1] in cfg["physics"].get("wrist_joint_suffixes", ["5", "6", "7"])}
    arm = set(JOINT_ORDER)
    lock = set(_locked_joints(cfg).keys())
    root = stage.GetPrimAtPath(root_path)
    n = 0
    for p in Usd.PrimRange(root):
        name = p.GetName()
        if name in wrist:
            s, d = wkp, wkd
        elif name in arm:
            s, d = kp, kd
        elif name in lock:
            s, d = LOCK_DRIVE_STIFFNESS, LOCK_DRIVE_DAMPING
            # 미러 실행(잠금 관절을 드라이브로 움직임)용 config-gated 오버라이드 —
            # 키 부재 시 기존 LOCK 상수 그대로라 기존 파이프라인 동작 불변.
            if name == "lift_joint":
                s = float(cfg["physics"].get("lift_drive_stiffness", s))
                d = float(cfg["physics"].get("lift_drive_damping", d))
            elif name.startswith("head_joint"):
                s = float(cfg["physics"].get("head_drive_stiffness", s))
                d = float(cfg["physics"].get("head_drive_damping", d))
        else:
            continue
        for inst in ("angular", "linear"):
            if p.HasAPI(UsdPhysics.DriveAPI, inst):
                drv = UsdPhysics.DriveAPI(p, inst)
                scale = deg if inst == "angular" else 1.0   # angular: rad당 → 도당
                drv.CreateStiffnessAttr().Set(s / scale)
                drv.CreateDampingAttr().Set(d / scale)
                n += 1
    return n


def _raise_joint_effort(stage, root_path: str, max_eff: float) -> int:
    """arm/lift/head 관절 drive 의 maxForce(=URDF effort limit 1000)를 올린다.

    URDF 자산은 모든 관절 drive 에 maxForce=1000(N·m)을 authoring 한다. 이 값이 실제 PhysX
    drive 힘 상한이므로(pd-tracking-probe.md 에서 DriveAPI readback 으로 확인), 1000 캡에선
    kp 무관하게 복원토크가 saturation → 관절오차 0.5rad+ → TRACKING_DIVERGE. articulation
    controller.set_max_efforts 는 readback 만 갱신하고 PhysX drive 상한은 안 바꾸므로(실측),
    DriveAPI:angular/linear 의 maxForce 를 직접 올려야 한다. reset(콜킹) 전에 authoring —
    reset 이후면 전역 물리 resync 로 gripper 셰이프 재생성 → tensor view 무효화.
    """
    from pxr import Usd, UsdPhysics
    root = stage.GetPrimAtPath(root_path)
    n = 0
    for p in Usd.PrimRange(root):
        for inst in ("angular", "linear"):
            if p.HasAPI(UsdPhysics.DriveAPI, inst):
                UsdPhysics.DriveAPI(p, inst).CreateMaxForceAttr().Set(float(max_eff))
                n += 1
    return n


def _disable_robot_gravity(stage, root_path: str) -> int:
    """로봇 링크들의 중력만 끈다 (reset/콜킹 전에 authoring — contact view 무효화 회피).

    본 verifier 는 IK 궤적을 kinematic 하게 재생한다: 팔은 명령된 궤적을 정확히 따라야
    하고(그래야 명령 TCP=실제 TCP → 파지가 설계대로 발생), 팔 자체의 중력 동역학은 검증
    대상이 아니다. 무거운 링크(base 54kg 등) + 4스텝/프레임 예산으로는 중력 하 PD 드라이브가
    궤적을 못 따라가(관절오차 0.5rad+) 파지/추종이 전부 붕괴하므로, 로봇 링크 중력만 끄고
    박스 중력/마찰은 그대로 둔다(파지·낙하·안착은 실제 물리로 검증). reset 이후에 이 스키마를
    authoring 하면 전역 물리 resync 로 gripper 셰이프가 재생성돼 tensor view 가 무효화되므로
    반드시 reset 전에 적용한다.
    """
    from pxr import Usd, UsdPhysics, PhysxSchema
    root = stage.GetPrimAtPath(root_path)
    n = 0
    for p in Usd.PrimRange(root):
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            PhysxSchema.PhysxRigidBodyAPI.Apply(p).CreateDisableGravityAttr().Set(True)
            n += 1
    return n


def _bind_physics_material(prims, material) -> list:
    """collision 프림들에 physics material 을 강하게 바인딩 (pad 마찰용)."""
    from pxr import UsdShade
    bound = []
    for p in prims:
        UsdShade.MaterialBindingAPI.Apply(p)
        UsdShade.MaterialBindingAPI(p).Bind(
            material.material,
            bindingStrength=UsdShade.Tokens.strongerThanDescendants,
            materialPurpose="physics")
        bound.append(str(p.GetPath()))
    return bound


def apply_hold_targets(h: "SceneHandles"):
    """arm dof=초기자세(arm_home), lock dof=지정값으로 미는 1회 드라이브 타깃.

    kp>0 이 모든 dof에 걸려 있으므로, step_frame 이 아직 타깃을 안 준 구간
    (예: IK 전부 실패 에피소드, 맨-scene 테스트)에서도 lift/head 가 USD 기본값으로
    끌려가지 않도록 잠금 관절 타깃을 명시적으로 유지한다.
    """
    from isaacsim.core.utils.types import ArticulationAction
    full = np.asarray(h.robot.get_joint_positions(), dtype=float).copy()
    full[h.arm_dof_indices] = h.arm_home
    for i, v in h.locked_dof.items():
        full[i] = v
    h.robot.get_articulation_controller().apply_action(
        ArticulationAction(joint_positions=full))


def snap_and_hold(h: "SceneHandles"):
    """arm=초기자세(arm_home), 잠금 관절=목표값으로 위치를 스냅하고 드라이브 타깃도 동일하게 세팅.

    set_joint_positions(위치 상태) + apply_hold_targets(드라이브 타깃) 을 한 번에.
    """
    q = np.asarray(h.robot.get_joint_positions(), dtype=float).copy()
    q[h.arm_dof_indices] = h.arm_home
    for i, v in h.locked_dof.items():
        q[i] = v
    h.robot.set_joint_positions(q)
    apply_hold_targets(h)


def build_scene(world, cfg) -> SceneHandles:
    from isaacsim.core.api.objects import DynamicCuboid, FixedCuboid
    from isaacsim.core.api.robots import Robot
    from isaacsim.core.utils.stage import add_reference_to_stage
    from isaacsim.core.api.materials import PhysicsMaterial
    from isaacsim.core.prims import RigidPrim

    sc = cfg["scene"]
    add_reference_to_stage(usd_path=sc["robot_usd"], prim_path="/World/rcv_worker")
    robot = world.scene.add(Robot(prim_path="/World/rcv_worker", name="rcv_worker"))

    table_mat = PhysicsMaterial("/World/materials/table_mat",
                                static_friction=sc["friction"]["box_table"],
                                dynamic_friction=sc["friction"]["box_table"])
    table = world.scene.add(FixedCuboid(
        prim_path="/World/table", name="table",
        position=np.array(sc["table"]["center"]),
        scale=np.array(sc["table"]["dims"]),
        physics_material=table_mat))

    box_mat = PhysicsMaterial("/World/materials/box_mat",
                              static_friction=sc["friction"]["pad_box"],
                              dynamic_friction=sc["friction"]["pad_box"])
    boxes = {}
    # box_rear 는 배치 대상(플랫폼/받침): 전면 박스를 그 위에 올린다. IK 는 box_rear 를 장애물로
    # 보지 않으므로(table-only 월드모델, §7/§8) 오른팔 궤적이 box_rear 를 관통한다. box_rear 를
    # 동적으로 두면 관통한 오른팔이 이를 튕겨내(수백 m 비산) 전면 박스 파지까지 교란한다.
    # → box_rear 를 고정(FixedCuboid) 받침으로 두면 관통은 무해하고 안착(front_on_rear)은 그대로 검증.
    rear_fixed = sc.get("box_rear_fixed", False)
    rear_dims = np.array(sc["box"].get("rear_dims", sc["box"]["dims"]))
    boxes["box_front"] = world.scene.add(DynamicCuboid(
        prim_path="/World/box_front", name="box_front",
        position=np.array(sc["box"]["front_center"]), scale=np.array(sc["box"]["dims"]),
        mass=sc["box"]["mass"], physics_material=box_mat))
    if rear_fixed:
        boxes["box_rear"] = world.scene.add(FixedCuboid(
            prim_path="/World/box_rear", name="box_rear",
            position=np.array(sc["box"]["rear_center"]), scale=rear_dims,
            physics_material=box_mat))
    else:
        boxes["box_rear"] = world.scene.add(DynamicCuboid(
            prim_path="/World/box_rear", name="box_rear",
            position=np.array(sc["box"]["rear_center"]), scale=rear_dims,
            mass=sc["box"]["mass"], physics_material=box_mat))

    stage = world.stage
    left_tcp = _find_prim_path_by_name(stage, "left_tcp")
    right_tcp = _find_prim_path_by_name(stage, "right_tcp")
    # gripper pad(link) = tcp 프림의 부모 (Task 11: .../l_gripper/left_tcp)
    l_gripper = left_tcp.rsplit("/", 1)[0]
    r_gripper = right_tcp.rsplit("/", 1)[0]

    # pad-box 마찰(1.2)을 grip 패드 link 프림에 바인딩 (collision 셰이프에 직접 재-author
    # 하면 articulation init 때 셰이프가 삭제/재생성되어 contact tensor view 가 무효화됨 →
    # link 에 바인딩해 상속으로 적용). 자식 collision 이 자체 material 을 안 가지면 유효.
    pad_mat = PhysicsMaterial("/World/materials/pad_mat",
                              static_friction=sc["friction"]["pad_box"],
                              dynamic_friction=sc["friction"]["pad_box"])
    _bind_physics_material([stage.GetPrimAtPath(l_gripper),
                            stage.GetPrimAtPath(r_gripper)], pad_mat)
    # 패드 접촉을 순응(compliant) 접촉으로 — 구 그리퍼 압착의 강체 접촉 반력이 파지를 파괴하는
    # 문제의 근본 해결(_make_compliant 도크스트링). 패드 material 에만 적용 → box-table 은 강체 유지.
    comp_k = cfg["physics"].get("pad_compliant_stiffness")
    if comp_k:
        _make_compliant(pad_mat, comp_k, cfg["physics"].get("pad_compliant_damping", 100.0))

    # box_front 접촉 상대(CONTACT_FILTER_ORDER 순: left, right, table, rear)에 대한 contact
    # 리포터를 reset(콜킹) 전에 부착 → contact view 는 prepare_contact_sensors=False 로 생성.
    contact_filter_paths = [l_gripper, r_gripper, "/World/table", "/World/box_rear"]
    _apply_contact_reporters(stage, ["/World/box_front"] + contact_filter_paths)

    # 로봇 링크 중력 비활성(박스는 유지) — kinematic IK 재생 정합. reset 전에 적용.
    if cfg["physics"].get("disable_robot_gravity", False):
        _disable_robot_gravity(stage, "/World/rcv_worker")

    # PHYSICS 재생: 로봇 콜라이더를 패드로 한정(링크 메시 20개의 유령 접촉 제거 — 도크스트링).
    # kinematic 재생은 자체 경로(_disable_robot_collision, 뷰 생성 후 전체 off)를 유지. reset 전 적용.
    if (not cfg["scene"].get("kinematic_replay", False)
            and cfg["physics"].get("robot_collision_pads_only", False)):
        _limit_robot_collision_to_pads(stage, "/World/rcv_worker")

    # 관절 drive stiffness/damping 을 USD 에 직접 authoring — set_gains 로는 위치 강성이 안 붙음
    # (자산 authored stiffness=0). PHYSICS 재생 추종에 필수. reset 전에 적용.
    _author_drive_gains(stage, "/World/rcv_worker", cfg)

    # tcp 강체 질량 부여(자산 미지정 → ~4g 유도, 극단 질량비 유령내력). reset 전에 적용.
    tcp_mass = cfg["physics"].get("tcp_mass")
    if tcp_mass:
        _author_tcp_mass(stage, "/World/rcv_worker", float(tcp_mass))

    # 관절 drive maxForce(URDF effort 1000) 상향 — PHYSICS 재생 추종에 필수. reset 전에 적용.
    max_eff = cfg["physics"].get("max_joint_effort")
    if max_eff is not None:
        _raise_joint_effort(stage, "/World/rcv_worker", float(max_eff))

    # articulation solver 반복수 상향 — 다관절 drive 정상상태 잔차 제거. reset 전에 적용.
    pos_it = cfg["physics"].get("solver_position_iterations")
    if pos_it is not None:
        _set_solver_iterations(stage, "/World/rcv_worker", pos_it,
                               cfg["physics"].get("solver_velocity_iterations", 16))

    # lift 를 joint limit(±margin)으로 기계적으로 핀 — drive 강성 잠금의 딜레마 해소(도크스트링).
    # reset 전에 적용.
    lim_margin = cfg["physics"].get("lift_limit_margin", 0.001)
    if lim_margin:
        _clamp_lift_limit(stage, "/World/rcv_worker", float(sc["lift_position"]),
                          float(lim_margin))

    world.reset()  # articulation 초기화 후에만 dof 조회 가능

    dof_names = list(robot.dof_names)
    arm_idx = np.array([dof_names.index(j) for j in JOINT_ORDER], dtype=int)
    locked = {dof_names.index(j): v for j, v in _locked_joints(cfg).items() if j in dof_names}
    # drive stiffness/damping/maxForce/solver-iter 는 모두 reset 전 USD authoring 으로 적용했다
    # (articulation controller.set_gains/set_max_efforts 는 physics view 에만 써서 이 자산의
    # authored stiffness=0 을 못 이기고 위치 추종이 안 붙었음 — 실측). 여기선 gains 재설정 없음.

    h = SceneHandles(robot=robot, table=table,
                     box_front=boxes["box_front"], box_rear=boxes["box_rear"],
                     box_front_contact=None,
                     left_tcp_path=left_tcp, right_tcp_path=right_tcp,
                     arm_dof_indices=arm_idx, locked_dof=locked,
                     arm_home=_initial_arm_q(cfg))
    snap_and_hold(h)   # arm=초기자세, 잠금=목표값(위치+드라이브 타깃)에서 시작

    # box_front contact view 는 반드시 씬이 안정된 뒤 늦게 1개만 생성한다. reset 직후 생성하면
    # box_front 재-author(rigid-body API) 가 전역 물리 resync 를 유발해 gripper collision
    # 셰이프가 삭제/재생성되고 공유 sim view 가 무효화됨. reset_xform_properties=False 로
    # box_front xform 재기록도 막는다. flat 필터 리스트 → num_filters=4, 열 순서=위 순서.
    # settle 동안 arm 이 USD 기본값→초기자세로 정착하며 lift 를 ~0.03 흔들므로, settle 후 잠금 관절을
    # 재-스냅해 step_frame 없는 구간에서도 lift 가 lock 값을 유지하게 한다.
    for _ in range(CONTACT_VIEW_SETTLE_STEPS):
        world.step(render=False)
    snap_and_hold(h)
    box_front_contact = RigidPrim(
        prim_paths_expr="/World/box_front", name="box_front_contact",
        contact_filter_prim_paths_expr=contact_filter_paths,
        max_contact_count=CONTACT_MAX_COUNT,
        prepare_contact_sensors=False, reset_xform_properties=False)
    box_front_contact.initialize()
    h.box_front_contact = box_front_contact
    return h


def reset_scene(world, h: SceneHandles, cfg):
    sc = cfg["scene"]
    # PHYSICS 재생: 이전 에피소드에서 박스가 안착/낙하/회전했을 수 있으므로 위치·자세·선/각속도를
    # 모두 초기화해야 에피소드 간 결정성이 유지된다(게이트 2회 반복 판정 동일 요구).
    h.box_front.set_world_pose(position=np.array(sc["box"]["front_center"]),
                               orientation=np.array([1.0, 0, 0, 0]))
    h.box_front.set_linear_velocity(np.zeros(3))
    h.box_front.set_angular_velocity(np.zeros(3))
    if not sc.get("box_rear_fixed", False):   # 고정 받침이면 움직이지 않으므로 리셋 불필요
        h.box_rear.set_world_pose(position=np.array(sc["box"]["rear_center"]),
                                  orientation=np.array([1.0, 0, 0, 0]))
        h.box_rear.set_linear_velocity(np.zeros(3))
        h.box_rear.set_angular_velocity(np.zeros(3))
    snap_and_hold(h)  # arm=초기자세, 잠금=목표값 (위치 teleport + 드라이브 타깃)
