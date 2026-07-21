"""합성 궤적 3종: success / too_wide / drop. 통합 게이트의 정답 입력."""
import numpy as np
from umi_verifier.types import Pose, TrajectoryFrame, EpisodeMeta

# ── 팜(palm) 파지 ────────────────────────────────────────────────────────────
# 사용자 피드백: 그리퍼 '끝(tip)'이 아니라 '넓은 면(palm=blade broad face)'을 박스
# 면에 밀착시켜야 한다. blade 를 아래로 세워(R_y 180°) 넓은 면 법선을 world ±y 로 향하게
# 하면, 좌/우 패드의 넓은 면이 박스의 +y/−y 면을 눌러 팜 파지가 성립한다.
#
# 기하(assets/rcv_worker/meshes/{l,r}_gripper.stl, l_gripper 프레임 실측):
#   blade 몸체 z∈[0,0.20](길이,+z=접근축), y∈±0.021(두께,넓은 면 법선=±y), x∈[-0.079,0.041](높이).
#   실 blade(z≥0.04)의 넓은 면은 gripper y=+0.0098 / −0.0102 두 면. TCP(=EE 링크 기준점,
#   left_tcp = l_gripper+[0.009833,−0.01188,0.17], 회전 없음)는 gripper y=−0.01188 로 −y 면
#   바로 위(1.68mm)에 위치 → 왼팔 palm = −y 면. 오른 TCP는 +0.01188 로 +y 면(2.08mm) 위 →
#   오른팔 palm = +y 면. (l/r 메시는 동일, TCP y부호만 미러라 두 팔 방향쿼터니언이 같다.)
# blade-down(R_y 180°) 에선 gripper +y → world +y 이므로, TCP↔palm-plane world-y 오프셋:
#   왼 palm world_y = P_Ly + 0.00168,  오른 palm world_y = P_Ry − 0.00208.
# → 밀착(flush) TCP 간격 d_flush = box_width − (0.00168 − (−0.00208)) = box_width − 0.00376.
# IK 도달성/연속성은 palm-grasp-redesign-report.md 참조(도달 천정 TCP z≈0.88 → 이송 정점 하향).
# ── 자세(posture) ────────────────────────────────────────────────────────────
# 두 자세 모두 넓은 면(palm) 법선을 world ±y 로 향하게 해 박스 +y/−y 면을 양옆에서 누른다.
#   top   = blade-down R_y(180°): 접근축 gripper+z → world −z (위→아래 강하 파지). 기존 자세.
#   front = R_y(+90°): 접근축 gripper+z → world +x (앞→뒤 수평 전방 진입). gripper+x → world −z.
# 핵심: R_y 회전은 gripper y 를 보존한다(R_y(θ)·[0,1,0]=[0,1,0]). palm 법선(±y)도, TCP↔palm-plane
# 오프셋(PALM_OFF_L/R, gripper y 방향)도 world y 로 그대로 사상되므로 d_flush/squeeze/open_d
# 산식이 두 자세에서 동일하게 유효하다 — front 도 blade-down 과 같은 양옆 palm 파지가 성립한다.
QUAT_TOP = np.array([0.0, 0.0, 1.0, 0.0])            # wxyz: R_y(180°), blade → world −z(아래)
QUAT_FRONT = np.array([0.70710678, 0.0, 0.70710678, 0.0])  # wxyz: R_y(+90°), blade → world +x(전방)
QUAT_L = QUAT_TOP   # 하위호환 별칭(기본 top). posture 선택은 make_episode 가 _posture_quat 로.
QUAT_R = QUAT_TOP
# front 자세 기하(IK 프로브로 확정, front-posture-report.md §probe): FWD 손목이 TCP 뒤(−x 0.17m)라
# 도달 밴드가 −x 로 짧다 — grasp z=0.75, open d=0.18 에서 TCP x≥0.38 만 도달(x=0.36 REACH_FAIL).
#   FRONT_APPROACH_DIST 0.06 → home x=0.39(밴드 하한 0.38 한 스텝 안, perr 0.00). 0.20(x=0.25)은
#     approach 전 구간 REACH_FAIL 이라 하향.
#   FRONT_RETREAT [-0.02,0,+0.02] → (0.43,−0.11,0.87) clean. top 의 [-0.06,0,+0.02](x=0.39,z=0.87)는
#     front 밴드 밖(REACH_FAIL 25mm)이라 −x 후퇴량을 6→2cm 로 축소.
#   FRONT_GRASP_Z_BUMP 0: grasp z=0.75 에서 world_collision 0(테이블 여유 9mm 로 통과) → 보정 불필요.
FRONT_APPROACH_DIST = 0.06  # home 을 grasp 앞쪽(−x) 0.06m 에 두고 +x 로 수평 진입
FRONT_GRASP_Z_BUMP = 0.0    # front grasp TCP z 상향(0=미보정). Tier1 world(테이블) 충돌 시 상향
FRONT_RETREAT = np.array([-0.02, 0.0, 0.02])  # front 후퇴 델타(도달 밴드 내). top 은 [-0.06,0,0.02]
# front 리프트 잠금값(contingency). 기본(top) −0.5 에선 FWD 손목이 이송 정점(z=0.87)에서 도달 천정
# (≈0.88) 근특이라, velocity-clamp 트래커가 drop 개방 프레임에서 스텝 실패→전역 재획득(≈150rad/s
# 분기 홉)을 일으켜 Tier1 max_joint_vel(2.5) 을 위반한다(front-posture-report.md §drop). 리프트를
# −0.41 로 올리면 어깨가 9cm 높아져 이송 정점이 도달창 중앙으로 들어와 근특이가 해소되고, 저고도
# 파지(z=0.75)는 여전히 도달 가능(실측). 이 값은 sim(config/front_posture.yaml scene.lift_position)과
# IK(curobo_cfg/rcv_worker_front.yml lock_joints.lift)에 커플링돼 함께 −0.41 로 설정해야 한다.
# 원본 default.yaml / rcv_worker.yml 은 불변. (synthetic 은 리프트를 직접 쓰지 않으므로 상수만 문서화.)
FRONT_LIFT_POSITION = -0.41
PALM_OFF_L = 0.00168      # 왼 TCP→palm-plane world-y 오프셋 (gripper y 방향, R_y 불변)
PALM_OFF_R = -0.00208     # 오른 TCP→palm-plane world-y 오프셋 (gripper y 방향, R_y 불변)
PALM_PENETRATION = 0.004  # 밀착 대비 팜당 침투 명령(4mm) — 순응 접촉(3000N/m) 파지력 ≈12N/팜.
                          # 2mm 로는 팔 추종 편차(±3mm)가 침투를 상쇄해 파지력이 화면 밖 임계
                          # (필요 ≈2.5N/팜)로 떨어질 수 있어 4mm 로 마진 확보. 시각 침투 ≤4mm
                          # (≈2px, 사실상 비가시) — tip 설계의 구 침투 명령 2cm 와 대비.

def _lerp(a, b, s):
    return a + (b - a) * s

def _posture_quat(posture):
    assert posture in ("top", "front"), f"unknown posture {posture!r}"
    return QUAT_FRONT if posture == "front" else QUAT_TOP

def _segments(cfg, scenario, posture="top"):
    box = cfg["scene"]["box"]
    fx, fy, fz = box["front_center"]
    rx, ry, rz = box["rear_center"]
    bw = box["dims"][1]                 # y 방향 폭 0.15
    box_h = box["dims"][2]
    # 팜 밀착 간격: 넓은 면이 박스 +y/−y 면에 닿는 TCP 간격. squeeze 는 여기서 2mm×2 만 더 좁혀
    # (PALM_PENETRATION) 순응 접촉 파지력을 만든다(시각 침투 ≈0, 사용자 요구). ⇒ ≈0.142 ∈(0.10,0.15).
    d_flush = bw - (PALM_OFF_L - PALM_OFF_R)
    squeeze = d_flush - 2.0 * PALM_PENETRATION
    wide = bw + 0.07 if scenario == "too_wide" else squeeze
    # 이송 정점/안착 높이는 받침(rear) 기하에서 유도한다(config 단일 출처). 기본 rear=front 와
    # 동일(0.10 높이) → rear_top 0.80, place 0.85, 이송 정점 TCP 0.87. blade-down palm 의 도달
    # 천정은 TCP z≈0.88 이라(원 tip 설계의 정점 0.95 는 REACH_FAIL) 정점을 0.87 로 내렸다 —
    # 천정 1cm 아래의 준특이 구간이지만 연속성 트래커의 속도 클램프(curobo_cfg velocity_scale
    # 0.5 = 2.4rad/s < Tier1 2.5)가 분기 홉을 차단해 관절속도가 한계 내로 유지된다(실측 1.2rad/s,
    # palm-grasp-redesign-report.md §jointvel).
    rear_h = box.get("rear_dims", box["dims"])[2]
    rear_top = rz + rear_h / 2.0        # 받침 상판 (0.75+0.05=0.80)
    place_z = rear_top + box_h / 2.0    # 받침 위 박스 중심 (0.80+0.05=0.85)
    transit_z = place_z + 0.02          # 이송 정점 TCP z=0.87: 운반 박스 하단(≈0.82)이 받침 상판(0.80)
                                        # 위로 지나가도록. palm 파지에선 박스 중심≈TCP(파지 시 TCP=박스z).
    open_d = 0.18                       # 벌린 상태 — palm 이 박스 +y/−y 면 바깥 1.7cm 에서 강하해 옆을
                                        # 스침 없이 지나가고(간격>d_flush=0.146), release 시 완전히 놓는다.
                                        # 0.24→0.18: rear 개방 시 오른손이 −y 로 과신전(−0.22)해 IK
                                        # 도달 실패하던 것을 −0.20 로 완화(blade-down palm 자세 특이성).
    # (구간길이 s, 중점 시작->끝, 손간거리 시작->끝)
    # posture 별로 grasp 높이(테이블 여유)와 home 진입만 다르고 나머지 웨이포인트는 동일하다.
    grasp_z = fz + (FRONT_GRASP_Z_BUMP if posture == "front" else 0.0)
    if posture == "front":
        # 전방 진입: grasp 앞쪽(−x) FRONT_APPROACH_DIST 지점, grasp 높이에서 +x 로 수평 진입.
        home_mid = np.array([fx - FRONT_APPROACH_DIST, fy, grasp_z])
    else:
        home_mid = np.array([fx, fy, transit_z])  # 앞박스 위(정점 높이)에서 강하 시작. blade 를 박스 옆으로 내림
    grasp_mid = np.array([fx, fy, grasp_z])   # TCP z=grasp_z: palm 넓은 면이 박스 옆면(z 0.70~0.80) 밀착
    lift_mid = np.array([fx, fy, transit_z])
    over_mid = np.array([rx, ry, transit_z])  # 이송 정점(정속 높이) 유지하며 rear 로 y 스윕
    place_mid = np.array([rx, ry, place_z])
    retreat_delta = FRONT_RETREAT if posture == "front" else np.array([-0.06, 0.0, 0.02])
    segs = [
        (2.0, home_mid, grasp_mid, open_d, open_d),
        (1.0, grasp_mid, grasp_mid, open_d, wide),
        (2.0, grasp_mid, lift_mid, wide, wide),
        (3.0, lift_mid, over_mid, wide, wide),
        (2.0, over_mid, place_mid, wide, wide),
        # release 2단계: 제자리 개방 → 개방 후 후퇴. 이동하며 열면 순응 패드가 계속 물고 있어
        # 상승 후퇴가 박스를 rear 에서 들어 올려 흘린다. 제자리에서 완전히 놓은 뒤 후퇴하면 안착 유지.
        (1.0, place_mid, place_mid, wide, open_d),
        # 후퇴: 개방된 빈 손을 뒤로/살짝 위로. z 는 도달 천정(0.88) 이내로 — blade-down palm 은
        # TCP z≈0.88 이 도달 한계라 원 tip 설계의 +0.1(z=0.95) 후퇴가 REACH_FAIL 을 냈다.
        (1.0, place_mid, place_mid + retreat_delta, open_d, open_d),
    ]
    return segs

def make_episode(scenario: str, cfg: dict, fps: float = 30.0, posture: str = "top") -> list:
    assert scenario in ("success", "too_wide", "drop")
    quat = _posture_quat(posture)
    segs = _segments(cfg, scenario, posture)
    frames, t = [], 0.0
    dt = 1.0 / fps
    for dur, m0, m1, d0, d1 in segs:
        n = int(round(dur * fps))
        for i in range(n):
            s = i / max(n - 1, 1)
            mid = _lerp(np.asarray(m0, float), np.asarray(m1, float), s)
            d = _lerp(d0, d1, s)
            # drop: 리프트 직후(이송 초입, 손 중점 y≈+0.07~0) 벌린다 — 이 지점은 아래가 빈
            # 테이블(낙하 0.87→0.75 = 12cm ≥ tier2 drop_z_margin 5cm)이라 낙하가 명확히 감지된다.
            # 두 자세 동일(front 는 리프트 −0.41 로 이 창에서도 근특이 없이 트래킹된다 — 상단 주석).
            if scenario == "drop" and 5.5 <= t < 6.5:
                d = _lerp(0.14, 0.30, t - 5.5)
            elif scenario == "drop" and t >= 6.5:
                d = 0.30
            half = np.array([0.0, d / 2.0, 0.0])
            frames.append(TrajectoryFrame(
                t=t,
                left_pose=Pose(pos=mid + half, quat=quat.copy()),
                right_pose=Pose(pos=mid - half, quat=quat.copy()),
                left_grip=0.0, right_grip=0.0,
            ))
            t += dt
    return frames

class SyntheticSource:
    def __init__(self, cfg: dict, scenarios: list, posture: str = "top"):
        self._cfg = cfg
        self._posture = posture
        self._eps = {s: make_episode(s, cfg, posture=posture) for s in scenarios}
        self._order = list(scenarios)

    def episodes(self):
        for s in self._order:
            fr = self._eps[s]
            fps = 1.0 / (fr[1].t - fr[0].t)
            yield EpisodeMeta(episode_id=s, num_frames=len(fr), fps=round(fps, 3))

    def frames(self, episode_id: str):
        yield from self._eps[episode_id]
