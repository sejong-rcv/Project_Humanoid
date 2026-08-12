"""HMD/트리거 → 관절 타겟 매퍼 (sim 비의존, numpy 전용)."""

import numpy as np


def _quat_to_euler_zyx(q_xyzw: np.ndarray) -> tuple[float, float, float]:
    """xyzw 쿼터니언 -> (yaw, pitch, roll), ZYX intrinsic."""
    x, y, z, w = q_xyzw
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    sp = np.clip(2 * (w * y - z * x), -1.0, 1.0)
    pitch = np.arcsin(sp)
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    return yaw, pitch, roll


def _quat_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ])


def _quat_conj(q):
    return np.array([-q[0], -q[1], -q[2], q[3]])


class HeadWaistMapper:
    """HMD 상대 회전 -> [waist_yaw, waist_roll, waist_pitch]. (목은 fixed — 제어 제외)

    waist = gain * deadband(상대회전). 전 채널 EMA + rate limit + 클램프.

    **레거시** (2026-08-12): teleop 경로는 위치 기반 :class:`TorsoWaistMapper`로 대체됨 —
    이 클래스는 orientation-only 방식이라 고개만 끄덕여도 허리가 굽는다. 헤드셋 A/B 비교용으로
    보존하며, 새 매퍼가 실기 검증되면 삭제 가능.
    """

    def __init__(self, waist_limits, waist_gains=(1.0, 0.4, 0.6),
                 deadband_rad=0.035, rate_limit_rad_s=2.0, ema_alpha=0.3):
        self.waist_limits = np.asarray(waist_limits, dtype=np.float64)  # (3,2) yaw/roll/pitch
        self.waist_gains = np.asarray(waist_gains, dtype=np.float64)
        self.deadband = deadband_rad
        self.rate_limit = rate_limit_rad_s
        self.alpha = ema_alpha
        self._q0_inv = None
        self._filt = np.zeros(3)   # EMA 상태 (yaw, pitch, roll)
        self._out = np.zeros(3)    # rate-limit 상태

    def calibrate(self, head_quat_xyzw) -> None:
        self._q0_inv = _quat_conj(np.asarray(head_quat_xyzw, dtype=np.float64))
        self._filt = np.zeros(3)
        self._out = np.zeros(3)

    def _deadband(self, v):
        return 0.0 if abs(v) < self.deadband else v - np.sign(v) * self.deadband

    def update(self, head_quat_xyzw, dt: float) -> np.ndarray:
        assert self._q0_inv is not None, "calibrate() first"
        q_rel = _quat_mul(self._q0_inv, np.asarray(head_quat_xyzw, dtype=np.float64))
        yaw, pitch, roll = _quat_to_euler_zyx(q_rel)
        raw = np.array([self._deadband(yaw), self._deadband(pitch), self._deadband(roll)])
        self._filt = self.alpha * raw + (1 - self.alpha) * self._filt
        f_yaw, f_pitch, f_roll = self._filt

        target = np.array([f_yaw, f_roll, f_pitch]) * self.waist_gains   # (yaw, roll, pitch) 순
        target = np.clip(target, self.waist_limits[:, 0], self.waist_limits[:, 1])

        max_step = self.rate_limit * dt
        self._out = self._out + np.clip(target - self._out, -max_step, max_step)
        return self._out.copy()


def _wrap_pi(a: float) -> float:
    return (a + np.pi) % (2 * np.pi) - np.pi


def _rot_z(vx: float, vy: float, angle: float) -> tuple[float, float]:
    c, s = np.cos(angle), np.sin(angle)
    return c * vx - s * vy, s * vx + c * vy


class TorsoWaistMapper:
    """강체 상체 모델: HMD 포즈(pos+quat) -> [waist_yaw, waist_roll, waist_pitch] 1:1.

    가정: 조작자가 등을 굽히지 않고 목도 고정한 채(허리 피벗~HMD가 한 강체) 움직인다.
    그러면 HMD는 피벗 중심 반경 ``lever_arm_m`` 구면 위를 돌므로,

    - **pitch/roll ← HMD 위치**: 피벗 기준 방향벡터의 구면 기하로 역산. 가정을 어기고
      고개만 끄덕여도 위치가 거의 안 변해(목 레버 ≪ 허리 레버) 허리가 오작동하지 않는다.
    - **yaw ← HMD 회전**: 허리 yaw는 HMD가 yaw 축 위에 있어 위치를 안 바꾸므로 회전에서만
      관측 가능. ZYX yaw의 캘리브레이션 대비 차를 쓴다 (목 pitch/roll에는 정확히 0).

    캘리브레이션 가정: 몸통 직립(피벗 = HMD 수직 아래 lever_arm_m). 시선이 살짝 기울어도
    yaw만 프레임 정렬에 쓰므로 pitch/roll이 오염되지 않는다. HeadWaistMapper와 달리 게인이
    없고(같은 각도 = 같은 굽힘), deadband/EMA/리밋 클램프/rate limit 체인은 동일하다.

    알려진 한계: 조작자가 제자리를 벗어나면(발 이동·전신 스웨이) 위치 변위가 허리 굽힘으로
    해석된다 — 조작 중 제자리 유지가 전제다.
    """

    def __init__(self, waist_limits, lever_arm_m=0.60,
                 deadband_rad=0.035, rate_limit_rad_s=2.0, ema_alpha=0.3):
        self.waist_limits = np.asarray(waist_limits, dtype=np.float64)  # (3,2) yaw/roll/pitch
        self.lever = float(lever_arm_m)
        self.deadband = deadband_rad
        self.rate_limit = rate_limit_rad_s
        self.alpha = ema_alpha
        self._pivot = None
        self._yaw0 = 0.0
        self._filt = np.zeros(3)   # EMA 상태 (yaw, pitch, roll)
        self._out = np.zeros(3)    # rate-limit 상태

    def calibrate(self, head_pose_xyzquat) -> None:
        pose = np.asarray(head_pose_xyzquat, dtype=np.float64)
        self._yaw0 = _quat_to_euler_zyx(pose[3:7])[0]
        self._pivot = pose[0:3] - np.array([0.0, 0.0, self.lever])
        self._filt = np.zeros(3)
        self._out = np.zeros(3)

    def _deadband(self, v):
        return 0.0 if abs(v) < self.deadband else v - np.sign(v) * self.deadband

    def update(self, head_pose_xyzquat, dt: float) -> np.ndarray:
        assert self._pivot is not None, "calibrate() first"
        pose = np.asarray(head_pose_xyzquat, dtype=np.float64)

        yaw = _wrap_pi(_quat_to_euler_zyx(pose[3:7])[0] - self._yaw0)

        # 피벗 기준 방향벡터를 캘리브레이션 정면 프레임으로 돌리고 yaw까지 벗겨내면
        # 남는 것은 Ry(pitch)·Rx(roll)·ẑ = (sin p·cos r, -sin r, cos p·cos r).
        v = pose[0:3] - self._pivot
        vx, vy = _rot_z(v[0], v[1], -(self._yaw0 + yaw))
        n = np.sqrt(vx * vx + vy * vy + v[2] * v[2])
        if n < 1e-6:  # 유효 포즈에서는 불가능(레버 ≈ lever_arm) — 데이터 이상 시 중립 처리
            pitch, roll = 0.0, 0.0
        else:
            pitch = np.arctan2(vx / n, v[2] / n)
            roll = -np.arcsin(np.clip(vy / n, -1.0, 1.0))

        raw = np.array([self._deadband(yaw), self._deadband(pitch), self._deadband(roll)])
        self._filt = self.alpha * raw + (1 - self.alpha) * self._filt
        f_yaw, f_pitch, f_roll = self._filt

        target = np.array([f_yaw, f_roll, f_pitch])   # (yaw, roll, pitch) 순
        target = np.clip(target, self.waist_limits[:, 0], self.waist_limits[:, 1])

        max_step = self.rate_limit * dt
        self._out = self._out + np.clip(target - self._out, -max_step, max_step)
        return self._out.copy()


class TriggerHandMapper:
    """그리퍼 커맨드(±1; -1=close) -> 핸드 22관절 타겟 (HAND_JOINT_NAMES 순서).

    타겟 = close_fraction * 닫히는 방향 리밋 (close 시), 0 (open 시). rate limit 적용.
    리밋은 부호를 그대로 받는다 — 축이 미러링된 관절(예: 오른손 엄지 (-1.73, 0))은 닫힘
    방향이 음수라, 상한을 넘기면 타겟이 0이 되어 영영 닫히지 않는다.
    레이아웃: [왼손 active 6, 오른손 active 6, 왼손 distal 5, 오른손 distal 5].
    """

    LEFT_SLICES = (slice(0, 6), slice(12, 17))
    RIGHT_SLICES = (slice(6, 12), slice(17, 22))

    def __init__(self, close_fractions, rate_limit=3.0):
        self.close_fractions = np.asarray(close_fractions, dtype=np.float64)
        self.rate_limit = rate_limit
        self._out = np.zeros(22)

    def update(self, grip_left: float, grip_right: float, closing_limits_22, dt: float) -> np.ndarray:
        closing = np.asarray(closing_limits_22, dtype=np.float64)
        target = np.zeros(22)
        for grip, slices in ((grip_left, self.LEFT_SLICES), (grip_right, self.RIGHT_SLICES)):
            if grip < 0.0:  # close
                for s in slices:
                    target[s] = self.close_fractions[s] * closing[s]
        max_step = self.rate_limit * dt
        self._out = self._out + np.clip(target - self._out, -max_step, max_step)
        return self._out.copy()
