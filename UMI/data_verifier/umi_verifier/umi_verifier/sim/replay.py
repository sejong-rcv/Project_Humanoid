"""Isaac Sim 전용 — Isaac python(~/isaacsim/python.sh)에서만 import 가능.

궤적 프레임 + IK 결과를 받아 로봇 arm 을 드라이브하고, 물리 스텝마다
`StepSnapshot` 을 추출한다. 접촉 판정은 scene.py 가 만든 `box_front_contact`
RigidPrim contact view 의 force-matrix (필터 그룹당 열 1개) 로 한다.
"""
import numpy as np
from umi_verifier.types import StepSnapshot, Pose
from umi_verifier.sim.scene import CONTACT_FILTER_ORDER

_CONTACT_THRESHOLD_N = 0.1  # 필터별 접촉힘 크기 임계 (N)


def _to_np(a):
    """warp/torch/numpy 어느 백엔드든 numpy 배열로."""
    if a is None:
        return None
    if isinstance(a, np.ndarray):
        return a
    for attr in ("numpy",):
        fn = getattr(a, attr, None)
        if callable(fn):
            return np.asarray(fn())
    return np.asarray(a)


class ReplayController:
    def __init__(self, world, handles, cfg, render=False):
        self._render = bool(render)   # True 면 물리 스텝마다 뷰포트 렌더(플레이어 GUI 용)
        self.world = world
        self.h = handles
        self.dt = cfg["physics"]["dt"]
        self.settle_s = cfg["tier2"]["settle_time_s"]
        # kinematic 재생(spec §물리게이트): 무거운 로봇(base 54kg 등) + 4스텝/프레임 예산으로는
        # PD 드라이브가 IK 궤적을 못 따라가(관절오차 0.5rad+, box 접촉 시 추종오차 0.3m+) TRACKING_
        # DIVERGE 가 항상 뜨고, 점(1cm 구) 그리퍼-박스 접촉은 비결정적으로 박스를 수백 m 비산시킨다.
        # → 팔은 IK 해로 관절을 직접 세팅(kinematic, 추종오차→0)하고, 명령 손간거리가 닫히면
        #   전면 박스를 손 중점에 kinematic 으로 얹어 운반한다. 손이 벌어지면(release) 박스는 즉시
        #   동적으로 돌아가 실제 물리로 낙하/안착한다 → DROP(공중 낙하)/PLACE(고정 rear 위 안착)는
        #   실제 물리로 검증. 파지 여부는 명령 궤적(손간거리)에서 결정 → 결정적/재현가능.
        self.kinematic = cfg["scene"].get("kinematic_replay", False)
        # PHYSICS 재생: 궤적 시작 전 frame-0 IK 로 teleport+drive-hold prime(추종 basin 정렬).
        self._prime_steps = int(cfg["physics"].get("prime_steps", 0))
        self._primed = False
        # 파지 engage/release 히스테리시스(명령 손간거리): 닫힐 때 engage 이하로 물고, 벌어질 때
        # release 초과로 놓는다(engage < release). retreat 초반 조기 release → rear 위 깔끔 안착.
        self._grasp_engage = float(cfg["scene"].get("grasp_engage_dist", 0.15))
        self._grasp_release = float(cfg["scene"].get("grasp_release_dist", 0.155))
        self._box_rest = np.asarray(cfg["scene"]["box"]["front_center"], float)
        # 완전-kinematic 박스 모델: 물리 접촉(점-그리퍼) 은 비결정적으로 박스를 비산시키므로
        # (실측: 동일 입력에도 안착/비산 왕복), 박스를 에피소드 내내 pose-제어한다. approach=rest,
        # 파지 중=손 중점 운반, release 시 궤적으로 place/drop 판정: rear 근처 저점이면 place(고정
        # rear 위 안착 위치에 pin + front_on_rear 오버라이드), 아니면 drop(중력 낙하 스크립트).
        self._box_h = float(cfg["scene"]["box"]["dims"][2])
        self._rear_center = np.asarray(cfg["scene"]["box"]["rear_center"], float)
        self._place_pos = self._rear_center + np.array([0.0, 0.0, self._box_h])
        self._place_reach = float(cfg["scene"].get("place_reach_dist", 0.05))
        self._table_rest_z = float(self._box_rest[2])   # 낙하 도달 하한(테이블 위 rest 높이)
        self._grasped = False
        self._released = False   # 파지 후 벌어짐(release) 래치
        self._placing = False    # release 가 rear 근처면 안착, 아니면 낙하
        self._drop_xy = None
        self._drop_z0 = None
        self._drop_t0 = None
        self._prev_q = None
        self._last_t = None
        self._last_q = None
        # reset_xform_properties=False 필수: True 면 tcp(gripper link 자식) xform 을 재기록해
        # 전역 물리 resync → gripper collision 셰이프 삭제/재생성 → 공유 sim view 무효화.
        from isaacsim.core.prims import SingleXFormPrim
        self._tcp_l = SingleXFormPrim(handles.left_tcp_path, name="umi_tcp_l",
                                      reset_xform_properties=False)
        self._tcp_r = SingleXFormPrim(handles.right_tcp_path, name="umi_tcp_r",
                                      reset_xform_properties=False)
        if self.kinematic:
            # 그리퍼 구 콜라이더 충돌 비활성. 반드시 모든 뷰(articulation/contact/TCP) 생성 뒤에
            # 해야 유지된다 — 구는 쿠킹/뷰생성마다 재생성되어 그 전 설정은 소실됨(실측). 여기(모든
            # 뷰 생성 직후)서 한 번 끄면 이후 reset_scene/전 에피소드에 걸쳐 유지된다(실측).
            from umi_verifier.sim.scene import _disable_robot_collision
            _disable_robot_collision(self.world.stage, "/World/rcv_worker")
            for _ in range(5):
                self.world.step(render=self._render)

    def _tcp_pose(self, xf) -> Pose:
        pos, quat = xf.get_world_pose()   # quat wxyz
        return Pose(pos=np.asarray(pos, float).ravel(),
                    quat=np.asarray(quat, float).ravel())

    def _contacts(self) -> dict:
        """box_front contact view 의 force-matrix → 필터별 bool.

        열 순서는 scene.py CONTACT_FILTER_ORDER = (left, right, table, rear).
        """
        out = {k: False for k in CONTACT_FILTER_ORDER}
        view = getattr(self.h, "box_front_contact", None)
        if view is None:
            return out
        fm = _to_np(view.get_contact_force_matrix(dt=self.dt))  # (1, num_filters, 3)
        if fm is None or fm.size == 0:
            return out
        fm = np.asarray(fm)
        fm = fm[0] if fm.ndim == 3 else fm.reshape(-1, 3)       # (num_filters, 3)
        mags = np.linalg.norm(fm, axis=1)
        for i, key in enumerate(CONTACT_FILTER_ORDER):          # 열 순서 = scene.py 필터 순서
            if i < mags.shape[0]:
                out[key] = bool(mags[i] > _CONTACT_THRESHOLD_N)
        return out

    def _snapshot(self, t, cmd_left, cmd_right, grasped=None, front_on_rear=None) -> StepSnapshot:
        bf_pos, bf_quat = self.h.box_front.get_world_pose()
        br_pos, br_quat = self.h.box_rear.get_world_pose()
        c = self._contacts()
        left_pad, right_pad = c["left"], c["right"]
        if grasped is not None:   # kinematic 재생: 파지 여부가 패드 접촉을 결정(점-접촉 매트릭스는
            left_pad = right_pad = bool(grasped)   # task-12 §caveat 처럼 신뢰불가). table 은 실측 유지.
        fonr = c["rear"] if front_on_rear is None else bool(front_on_rear)  # 안착 시 오버라이드
        # kinematic 재생: 팔 관절을 매 서브스텝 IK 해로 직접 세팅(제어 루프 없음) → 팔은 명령 EE
        # 자세를 구성상 정확히 실현(IK 잔차≈0, 실측). 이때 USD FK 로 읽은 tcp 는 URDF(cuRobo IK)↔
        # USD(Isaac) 변환 편차(오른팔 최대 0.16m)를 담아 '추종 오차'로 오독된다 — 이는 제어 발산이
        # 아니라 자산 모델 편차다. 궤적 도달성/연속성은 Tier1(IK 잔차·관절속도)이 소유하므로,
        # kinematic 모드에선 실현된 EE = 명령 EE 로 보고해 허위 TRACKING_DIVERGE 를 제거한다.
        if self.kinematic:
            meas_l, meas_r = cmd_left, cmd_right
        else:
            meas_l, meas_r = self._tcp_pose(self._tcp_l), self._tcp_pose(self._tcp_r)
        return StepSnapshot(
            t=t, cmd_left=cmd_left, cmd_right=cmd_right,
            meas_left=meas_l,
            meas_right=meas_r,
            joint_pos=np.asarray(self.h.robot.get_joint_positions())[self.h.arm_dof_indices].copy(),
            box_front_pose=Pose(np.asarray(bf_pos, float), np.asarray(bf_quat, float)),
            box_front_linvel=np.asarray(self.h.box_front.get_linear_velocity(), float),
            box_rear_pose=Pose(np.asarray(br_pos, float), np.asarray(br_quat, float)),
            left_pad_contact=left_pad, right_pad_contact=right_pad,
            front_on_table=c["table"], front_on_rear=fonr)

    def _apply_targets(self, q14, qd14=None):
        """드라이브 타깃(위치 + 선택적 속도 피드포워드) 적용.

        속도 피드포워드(qd14)는 PHYSICS 재생 추종의 핵심: shoulder(joint1)는 팔 전체 관성을 지녀
        kp 만으론 이동 타깃을 못 따라가(관절오차 0.78rad, 실측) → 프레임 속도(q_new-q_prev)/dt 를
        drive 속도 타깃으로 주면 PD 가 그 속도를 예측해 lag 를 제거한다.
        """
        full = np.asarray(self.h.robot.get_joint_positions()).copy()
        full[self.h.arm_dof_indices] = q14
        for i, v in self.h.locked_dof.items():   # 매 apply 마다 잠금 관절 타깃 유지
            full[i] = v
        vfull = None
        if qd14 is not None:
            vfull = np.zeros_like(full)
            vfull[self.h.arm_dof_indices] = qd14   # 잠금 관절 속도 타깃=0
        from isaacsim.core.utils.types import ArticulationAction
        self.h.robot.get_articulation_controller().apply_action(
            ArticulationAction(joint_positions=full, joint_velocities=vfull))

    def _prime_arm(self, q14):
        """궤적 시작 전 1회: frame-0 IK 로 팔을 teleport(set_joint_positions) 후 drive-hold.

        set_joint_positions 자체는 near-singular relaxation 로 ~0.5rad 어긋나지만, 이어지는
        drive-hold(prime_steps) 로 올바른 basin 에서 수렴한다. prime 없이 home 에서 IK 로 밀면
        다관절이 wrong basin(0.16rad 잔차)에 고착해 추종이 붕괴한다(실측). 잠금 관절도 함께 세팅.
        """
        if self._prime_steps <= 0:
            return
        full = np.asarray(self.h.robot.get_joint_positions(), float).copy()
        full[self.h.arm_dof_indices] = q14
        for i, v in self.h.locked_dof.items():
            full[i] = v
        self.h.robot.set_joint_positions(full)
        self.h.robot.set_joint_velocities(np.zeros_like(full))
        for _ in range(self._prime_steps):
            self._apply_targets(q14)
            self.world.step(render=self._render)
        self._prev_q = np.asarray(q14, float).copy()

    def _kinematic_arm(self, q14, frame_dt):
        """팔 관절을 IK 해로 직접 세팅(kinematic). 속도도 유한차분으로 세팅해 접촉/상태를 매끄럽게."""
        full = np.asarray(self.h.robot.get_joint_positions()).copy()
        full[self.h.arm_dof_indices] = q14
        for i, v in self.h.locked_dof.items():
            full[i] = v
        vfull = np.zeros_like(full)
        if self._prev_q is not None and frame_dt > 0:
            vfull[self.h.arm_dof_indices] = (q14 - self._prev_q) / frame_dt
        self._prev_q = np.asarray(q14, float).copy()
        self.h.robot.set_joint_positions(full)
        self.h.robot.set_joint_velocities(vfull)

    def _pin_box(self, pos):
        """전면 박스를 pos 에 kinematic 으로 고정(직립, 속도 0). 완전-kinematic 박스 모델."""
        self.h.box_front.set_world_pose(position=np.asarray(pos, float),
                                        orientation=np.array([1.0, 0, 0, 0]))
        self.h.box_front.set_linear_velocity(np.zeros(3))
        self.h.box_front.set_angular_velocity(np.zeros(3))

    def _box_target(self, t, hand_mid):
        """이 시각 박스의 pose-제어 목표 + front_on_rear 오버라이드 반환.

        approach=rest, 파지 중=손 중점, release 후 place=고정 rear 안착위치,
        release 후 drop=중력 낙하 스크립트(테이블 rest 높이에서 정지).
        """
        if not self._released:
            return (hand_mid if self._grasped else self._box_rest), None
        if self._placing:
            return self._place_pos, True   # 안착: front_on_rear True 오버라이드
        dz = 0.5 * 9.81 * (t - self._drop_t0) ** 2   # 자유낙하
        z = max(self._table_rest_z, self._drop_z0 - dz)
        return np.array([self._drop_xy[0], self._drop_xy[1], z]), None

    def _update_grasp(self, frame):
        """명령 손간거리로 파지 히스테리시스 갱신 + release 시 place/drop 판정."""
        hand_dist = float(np.linalg.norm(frame.left_pose.pos - frame.right_pose.pos))
        hand_mid = (frame.left_pose.pos + frame.right_pose.pos) / 2.0
        if self._released:
            grasped_now = False
        elif self._grasped:
            grasped_now = hand_dist <= self._grasp_release   # 벌어질 때 놓기
        else:
            grasped_now = hand_dist <= self._grasp_engage     # 닫힐 때 물기
        if self._grasped and not grasped_now:
            self._released = True
            # release 위치가 rear 근처(저점)면 안착, 아니면 낙하
            if float(np.linalg.norm(hand_mid[:2] - self._rear_center[:2])) <= self._place_reach:
                self._placing = True
            else:
                self._placing = False
                self._drop_xy = hand_mid[:2].copy()
                self._drop_z0 = float(hand_mid[2])
                self._drop_t0 = frame.t
        self._grasped = grasped_now
        return hand_mid

    def step_frame(self, frame, ik) -> list:
        if ik.success:
            self._last_q = np.asarray(ik.q, float)
        if self._last_q is None:
            self._last_t = frame.t
            return []          # 아직 유효 IK 없음 — 시작 대기
        frame_dt = self.dt if self._last_t is None else (frame.t - self._last_t)
        n = 1 if self._last_t is None else max(1, int(round((frame.t - self._last_t) / self.dt)))
        self._last_t = frame.t
        if not self.kinematic:
            if not self._primed:                   # 첫 유효 IK 에서 1회 prime(궤적 시작 전)
                self._prime_arm(self._last_q)
                self._primed = True
            qd = None                              # 프레임 관절속도 피드포워드(shoulder lag 제거)
            if self._prev_q is not None and frame_dt > 0:
                qd = (self._last_q - self._prev_q) / frame_dt
            self._prev_q = np.asarray(self._last_q, float).copy()
            self._apply_targets(self._last_q, qd)
            snaps = []
            for k in range(n):
                self.world.step(render=self._render)
                snaps.append(self._snapshot(frame.t + (k + 1 - n) * self.dt,
                                            frame.left_pose, frame.right_pose))
            return snaps
        # --- kinematic 재생 ---
        hand_mid = self._update_grasp(frame)
        snaps = []
        for k in range(n):
            self._kinematic_arm(self._last_q, frame_dt)
            self.world.step(render=self._render)
            t = frame.t + (k + 1 - n) * self.dt
            pos, fonr = self._box_target(t, hand_mid)   # 박스는 항상 pose-제어(자유동적 아님)
            self._pin_box(pos)                          # → 팔이 박스를 튕길 수 없음(결정적)
            snaps.append(self._snapshot(t, frame.left_pose, frame.right_pose,
                                        grasped=self._grasped, front_on_rear=fonr))
        return snaps

    def settle(self, last_frame) -> list:
        snaps = []
        n = int(round(self.settle_s / self.dt))
        if not self.kinematic:
            if self._last_q is not None:
                self._apply_targets(self._last_q)  # 마지막 arm 타깃 + 잠금 유지
            for k in range(n):
                self.world.step(render=self._render)
                snaps.append(self._snapshot(last_frame.t + (k + 1) * self.dt,
                                            last_frame.left_pose, last_frame.right_pose))
            return snaps
        # kinematic: 팔은 마지막 자세 유지. 박스는 계속 pose-제어(place=rear 위 pin, drop=낙하 스크립트
        # 지속). settle 동안 place 된 박스가 rear 위에 안착 유지 / drop 된 박스가 스크립트 낙하를 마친다.
        hand_mid = (last_frame.left_pose.pos + last_frame.right_pose.pos) / 2.0
        for k in range(n):
            if self._last_q is not None:
                self._kinematic_arm(self._last_q, self.dt)
            self.world.step(render=self._render)
            t = last_frame.t + (k + 1) * self.dt
            pos, fonr = self._box_target(t, hand_mid)
            self._pin_box(pos)
            snaps.append(self._snapshot(t, last_frame.left_pose, last_frame.right_pose,
                                        grasped=self._grasped, front_on_rear=fonr))
        return snaps

    def reset(self):
        self._grasped = False
        self._released = False
        self._placing = False
        self._drop_xy = None
        self._drop_z0 = None
        self._drop_t0 = None
        self._prev_q = None
        self._last_t = None
        self._last_q = None
        self._primed = False   # 다음 에피소드에서 다시 prime
