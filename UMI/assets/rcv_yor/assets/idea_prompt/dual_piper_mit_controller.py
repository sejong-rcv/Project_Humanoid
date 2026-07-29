#!/usr/bin/env python3
"""
Dual Piper MIT Controller with Pinocchio Gravity Compensation & IK

- Pinocchio: URDF 기반 중력보상 + 실시간 IK
- pyAgxArm MIT mode: 조인트 레벨 임피던스 제어
- 45도 틸트 + 반전 설치 자세 자동 반영 (URDF 킨체인으로 처리)
"""

import time
import numpy as np
import pinocchio as pin
from pyAgxArm import create_agx_arm_config, AgxArmFactory, ArmModel, PiperFW


# ──────────────────────────────────────────────────────────────
#  Single Arm Controller
# ──────────────────────────────────────────────────────────────

class PiperArmController:
    """한쪽 Piper 팔의 MIT 제어 + 중력보상 + IK"""

    def __init__(
        self,
        pin_model,
        pin_data,
        side: str,                   # "left" or "right"
        can_interface: str,
        can_channel: str,
        kp: np.ndarray = None,
        kd: np.ndarray = None,
    ):
        self.model = pin_model
        self.data = pin_data
        self.side = side

        # MIT 게인 기본값 (조인트별 튜닝 가능)
        #   j1,j2: 큰 관절 → 높은 kp
        #   j4,j5,j6: 손목 → 낮은 kp
        self.kp = kp if kp is not None else np.array([15.0, 20.0, 20.0, 10.0, 8.0, 5.0])
        self.kd = kd if kd is not None else np.array([1.0, 1.2, 1.2, 0.8, 0.6, 0.5])

        # ── Pinocchio 조인트/프레임 인덱스 매핑 ──
        joint_names = [f"{side}_joint{i}" for i in range(1, 7)]
        self.joint_ids = []
        self.q_indices = []    # q 벡터 내 인덱스
        self.v_indices = []    # v/tau 벡터 내 인덱스

        for name in joint_names:
            jid = pin_model.getJointId(name)
            if jid >= pin_model.njoints:
                raise ValueError(f"Joint '{name}' not found in model")
            self.joint_ids.append(jid)
            self.q_indices.append(pin_model.joints[jid].idx_q)
            self.v_indices.append(pin_model.joints[jid].idx_v)

        self.tcp_frame_id = pin_model.getFrameId(f"{side}_tcp")

        # ── pyAgxArm 로봇 연결 ──
        cfg = create_agx_arm_config(
            robot=ArmModel.PIPER,
            firmeware_version=PiperFW.DEFAULT,
            interface=can_interface,
            channel=can_channel,
        )
        self.robot = AgxArmFactory.create_arm(cfg)
        self.robot.connect()
        self.robot.set_auto_set_motion_mode_enabled(False)

    def enable(self):
        """팔 활성화 → MIT 모드 전환"""
        while not self.robot.enable():
            time.sleep(0.01)
        self.robot.set_motion_mode(self.robot.OPTIONS.MOTION_MODE.MIT)
        time.sleep(0.5)
        print(f"[{self.side}] MIT mode enabled")

    def disable(self):
        while not self.robot.disable():
            time.sleep(0.01)
        print(f"[{self.side}] disabled")

    # ── 센서 읽기 ──

    def read_joint_angles(self) -> np.ndarray:
        """현재 관절 각도 읽기 (rad, shape=(6,))"""
        ja = self.robot.get_joint_angles()
        if ja is None:
            return np.zeros(6)
        msg = ja.msg
        angles_deg = np.array([
            msg.joint_1, msg.joint_2, msg.joint_3,
            msg.joint_4, msg.joint_5, msg.joint_6,
        ])
        return np.deg2rad(angles_deg)

    # ── Pinocchio q 벡터 조작 ──

    def get_q_from_full(self, q_full: np.ndarray) -> np.ndarray:
        """전체 q에서 이 팔의 6개 조인트 추출"""
        return np.array([q_full[i] for i in self.q_indices])

    def set_q_in_full(self, q_full: np.ndarray, q_arm: np.ndarray):
        """이 팔의 6개 조인트를 전체 q에 반영"""
        for i, idx in enumerate(self.q_indices):
            q_full[idx] = q_arm[i]

    # ── 중력보상 ──

    def compute_gravity_torques(self, q_full: np.ndarray) -> np.ndarray:
        """이 팔 조인트의 중력보상 토크 (Nm, shape=(6,))"""
        tau_g = pin.computeGeneralizedGravity(self.model, self.data, q_full)
        return np.array([tau_g[i] for i in self.v_indices])

    # ── IK (Differential IK / CLIK) ──

    def compute_tcp_pose(self, q_full: np.ndarray) -> pin.SE3:
        """현재 TCP 포즈 (SE3)"""
        pin.forwardKinematics(self.model, self.data, q_full)
        pin.updateFramePlacements(self.model, self.data)
        return self.data.oMf[self.tcp_frame_id].copy()

    def solve_ik(
        self,
        q_full: np.ndarray,
        target_se3: pin.SE3,
        dt: float = 0.005,
        damping: float = 1e-4,
        max_pos_error: float = 0.001,   # 1mm
        max_rot_error: float = 0.01,    # ~0.6 deg
    ) -> tuple:
        """
        Differential IK (1스텝).
        Returns: (q_arm_new, pos_error, rot_error)
        """
        pin.forwardKinematics(self.model, self.data, q_full)
        pin.updateFramePlacements(self.model, self.data)

        current_pose = self.data.oMf[self.tcp_frame_id]

        # SE3 error in local-world-aligned frame
        error_se3 = pin.log6(current_pose.actInv(target_se3))
        error = error_se3.vector  # [v_x, v_y, v_z, w_x, w_y, w_z]

        # 전체 모델 자코비안 → 이 팔의 6개 열만 추출
        J_full = pin.computeFrameJacobian(
            self.model, self.data, q_full,
            self.tcp_frame_id, pin.LOCAL_WORLD_ALIGNED,
        )
        J_arm = J_full[:, self.v_indices]  # (6, 6)

        # Damped Least Squares (DLS)
        JJT = J_arm @ J_arm.T + damping * np.eye(6)
        dq = J_arm.T @ np.linalg.solve(JJT, error)

        # 적분
        q_arm = self.get_q_from_full(q_full)
        q_new = q_arm + dq  # dt는 error에 이미 반영됨 (log6 = spatial error)

        # 조인트 리밋 클램핑
        q_new = self._clamp_joints(q_new)

        pos_error = np.linalg.norm(error[:3])
        rot_error = np.linalg.norm(error[3:])

        return q_new, pos_error, rot_error

    def _clamp_joints(self, q_arm: np.ndarray) -> np.ndarray:
        """조인트 리밋 적용"""
        for i, jid in enumerate(self.joint_ids):
            lo = self.model.lowerPositionLimit[self.q_indices[i]]
            hi = self.model.upperPositionLimit[self.q_indices[i]]
            q_arm[i] = np.clip(q_arm[i], lo, hi)
        return q_arm

    # ── MIT 명령 전송 ──

    def send_mit(self, q_target: np.ndarray, tau_ff: np.ndarray):
        """MIT 제어 명령 전송 (6 조인트)"""
        for i in range(6):
            self.robot.move_mit(
                joint_index=i + 1,
                p_des=float(q_target[i]),
                v_des=0.0,
                kp=float(self.kp[i]),
                kd=float(self.kd[i]),
                t_ff=float(tau_ff[i]),
            )

    def hold_current(self, q_full: np.ndarray):
        """현재 자세 유지 (중력보상만 적용)"""
        q_arm = self.read_joint_angles()
        self.set_q_in_full(q_full, q_arm)
        tau_g = self.compute_gravity_torques(q_full)
        self.send_mit(q_arm, tau_g)


# ──────────────────────────────────────────────────────────────
#  Dual Arm Teleop Controller
# ──────────────────────────────────────────────────────────────

class DualPiperTeleop:
    """듀얼 Piper 텔레옵 컨트롤러"""

    def __init__(
        self,
        urdf_path: str,
        left_can_channel: str = "can0",
        right_can_channel: str = "can1",
        can_interface: str = "socketcan",
        control_rate: float = 200.0,
    ):
        self.dt = 1.0 / control_rate

        # ── Pinocchio 모델 로드 ──
        self.model = pin.buildModelFromUrdf(urdf_path)
        self.model.gravity.linear = np.array([0.0, 0.0, -9.81])
        self.data = self.model.createData()

        print(f"Model: {self.model.njoints} joints, {self.model.nq} DOF")
        print(f"Joints: {[self.model.names[i] for i in range(self.model.njoints)]}")

        # ── 양팔 컨트롤러 ──
        self.left = PiperArmController(
            self.model, self.data, "left",
            can_interface, left_can_channel,
        )
        self.right = PiperArmController(
            self.model, self.data, "right",
            can_interface, right_can_channel,
        )

        # ── 전체 q 벡터 (neutral pose) ──
        self.q = pin.neutral(self.model)

        # ── 텔레옵 목표 포즈 ──
        self.target_left = None   # pin.SE3
        self.target_right = None  # pin.SE3

    def enable(self):
        self.left.enable()
        self.right.enable()

    def disable(self):
        self.left.disable()
        self.right.disable()

    def read_all_joints(self):
        """양팔 관절 각도 읽기 → self.q 업데이트"""
        q_left = self.left.read_joint_angles()
        q_right = self.right.read_joint_angles()
        self.left.set_q_in_full(self.q, q_left)
        self.right.set_q_in_full(self.q, q_right)
        return q_left, q_right

    def get_tcp_poses(self):
        """양팔 현재 TCP 포즈"""
        pin.forwardKinematics(self.model, self.data, self.q)
        pin.updateFramePlacements(self.model, self.data)
        left_tcp = self.data.oMf[self.left.tcp_frame_id].copy()
        right_tcp = self.data.oMf[self.right.tcp_frame_id].copy()
        return left_tcp, right_tcp

    # ── 제어 모드 ──

    def hold(self):
        """양팔 현재 자세 유지 (중력보상만)"""
        self.read_all_joints()
        self.left.hold_current(self.q)
        self.right.hold_current(self.q)

    def step_joint_target(self, q_target_left: np.ndarray, q_target_right: np.ndarray):
        """
        관절 공간 목표 추종 (중력보상 포함).
        텔레옵에서 마스터 팔의 관절각을 그대로 슬레이브에 보낼 때 사용.
        """
        self.read_all_joints()

        self.left.set_q_in_full(self.q, q_target_left)
        self.right.set_q_in_full(self.q, q_target_right)

        tau_g_left = self.left.compute_gravity_torques(self.q)
        tau_g_right = self.right.compute_gravity_torques(self.q)

        self.left.send_mit(q_target_left, tau_g_left)
        self.right.send_mit(q_target_right, tau_g_right)

    def step_cartesian_target(self, target_left: pin.SE3, target_right: pin.SE3):
        """
        카르테시안 공간 목표 추종 (IK + 중력보상).
        텔레옵에서 엔드이펙터 포즈를 보낼 때 사용.
        """
        self.read_all_joints()

        # IK
        q_left_new, pos_err_l, _ = self.left.solve_ik(self.q, target_left, self.dt)
        self.left.set_q_in_full(self.q, q_left_new)

        q_right_new, pos_err_r, _ = self.right.solve_ik(self.q, target_right, self.dt)
        self.right.set_q_in_full(self.q, q_right_new)

        # 중력보상
        tau_g_left = self.left.compute_gravity_torques(self.q)
        tau_g_right = self.right.compute_gravity_torques(self.q)

        # MIT 전송
        self.left.send_mit(q_left_new, tau_g_left)
        self.right.send_mit(q_right_new, tau_g_right)

        return pos_err_l, pos_err_r

    # ── 메인 루프 ──

    def run_teleop(self, get_targets_fn):
        """
        메인 텔레옵 루프.

        get_targets_fn: callable that returns (target_left_se3, target_right_se3)
            또는 (None, None) → hold 모드
        """
        print("Enabling arms...")
        self.enable()
        time.sleep(1.0)

        # 초기 자세 읽기 & 초기 목표를 현재 TCP로 설정
        self.read_all_joints()
        left_tcp, right_tcp = self.get_tcp_poses()
        print(f"[left  TCP] {left_tcp.translation}")
        print(f"[right TCP] {right_tcp.translation}")

        print("Starting teleop loop...")
        cycle = 0

        try:
            while True:
                t_start = time.monotonic()

                # 텔레옵 입력 받기
                target_left, target_right = get_targets_fn()

                if target_left is None or target_right is None:
                    self.hold()
                else:
                    pos_err_l, pos_err_r = self.step_cartesian_target(
                        target_left, target_right
                    )
                    if cycle % 100 == 0:
                        print(
                            f"[{cycle:6d}] "
                            f"pos_err L={pos_err_l*1000:.1f}mm "
                            f"R={pos_err_r*1000:.1f}mm"
                        )

                cycle += 1

                # Rate control
                elapsed = time.monotonic() - t_start
                sleep_time = self.dt - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)

        except KeyboardInterrupt:
            print("\nStopping...")
        finally:
            self.disable()


# ──────────────────────────────────────────────────────────────
#  Teleop Input Examples
# ──────────────────────────────────────────────────────────────

class KeyboardTeleopInput:
    """
    키보드 기반 간단한 텔레옵 입력.
    별도 스레드에서 키 입력을 받아 TCP 오프셋을 누적.
    """

    def __init__(self, controller: DualPiperTeleop, step_size: float = 0.002):
        self.controller = controller
        self.step = step_size
        self.offset_left = np.zeros(3)
        self.offset_right = np.zeros(3)
        self.base_left = None
        self.base_right = None

    def init_base_poses(self):
        self.controller.read_all_joints()
        self.base_left, self.base_right = self.controller.get_tcp_poses()

    def get_targets(self):
        """현재 오프셋 적용한 타겟 SE3 반환"""
        if self.base_left is None:
            self.init_base_poses()

        target_left = pin.SE3(
            self.base_left.rotation.copy(),
            self.base_left.translation + self.offset_left,
        )
        target_right = pin.SE3(
            self.base_right.rotation.copy(),
            self.base_right.translation + self.offset_right,
        )
        return target_left, target_right

    def apply_delta(self, arm: str, axis: int, direction: float):
        """
        arm: 'left' or 'right'
        axis: 0=x, 1=y, 2=z
        direction: +1 or -1
        """
        if arm == "left":
            self.offset_left[axis] += self.step * direction
        else:
            self.offset_right[axis] += self.step * direction


class SpaceMouseTeleopInput:
    """
    SpaceMouse 기반 텔레옵.
    pyspacemouse 패키지 필요: pip install pyspacemouse
    """

    def __init__(self, controller: DualPiperTeleop, pos_scale: float = 0.0005, rot_scale: float = 0.002):
        import pyspacemouse
        self.sm = pyspacemouse
        self.sm.open()
        self.controller = controller
        self.pos_scale = pos_scale
        self.rot_scale = rot_scale
        self.target_left = None
        self.target_right = None

    def init_targets(self):
        self.controller.read_all_joints()
        self.target_left, self.target_right = self.controller.get_tcp_poses()

    def get_targets(self):
        if self.target_left is None:
            self.init_targets()

        state = self.sm.read()

        # SpaceMouse → 왼팔 제어 (예시)
        dx = np.array([state.x, state.y, state.z]) * self.pos_scale
        self.target_left.translation += dx

        # 회전 (간단한 오일러 적분)
        drot = np.array([state.roll, state.pitch, state.yaw]) * self.rot_scale
        R_delta = pin.rpy.rpyToMatrix(drot[0], drot[1], drot[2])
        self.target_left.rotation = R_delta @ self.target_left.rotation

        return self.target_left, self.target_right


# ──────────────────────────────────────────────────────────────
#  Entry Point
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Dual Piper MIT Teleop Controller")
    parser.add_argument("--urdf", type=str, required=True, help="URDF file path")
    parser.add_argument("--left-can", type=str, default="can0")
    parser.add_argument("--right-can", type=str, default="can1")
    parser.add_argument("--interface", type=str, default="socketcan")
    parser.add_argument("--rate", type=float, default=200.0, help="Control rate (Hz)")
    parser.add_argument("--mode", type=str, default="hold", choices=["hold", "keyboard", "spacemouse"])
    args = parser.parse_args()

    controller = DualPiperTeleop(
        urdf_path=args.urdf,
        left_can_channel=args.left_can,
        right_can_channel=args.right_can,
        can_interface=args.interface,
        control_rate=args.rate,
    )

    if args.mode == "hold":
        # 중력보상만 적용하여 현재 자세 유지
        print("Hold mode: gravity compensation only")
        controller.enable()
        try:
            while True:
                t = time.monotonic()
                controller.hold()
                elapsed = time.monotonic() - t
                if elapsed < controller.dt:
                    time.sleep(controller.dt - elapsed)
        except KeyboardInterrupt:
            pass
        finally:
            controller.disable()

    elif args.mode == "keyboard":
        teleop_input = KeyboardTeleopInput(controller)
        controller.run_teleop(teleop_input.get_targets)

    elif args.mode == "spacemouse":
        teleop_input = SpaceMouseTeleopInput(controller)
        controller.run_teleop(teleop_input.get_targets)
