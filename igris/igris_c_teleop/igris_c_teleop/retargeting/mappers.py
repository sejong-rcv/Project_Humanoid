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
