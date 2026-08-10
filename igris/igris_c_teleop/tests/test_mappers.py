import numpy as np
import pytest

from igris_c_teleop.retargeting.mappers import HeadWaistMapper, TriggerHandMapper

WAIST_LIMITS = np.array([[-1.0, 1.0], [-0.3, 0.3], [-0.3, 0.6]])
IDENTITY = np.array([0.0, 0.0, 0.0, 1.0])


def quat_yaw(angle):
    return np.array([0.0, 0.0, np.sin(angle / 2), np.cos(angle / 2)])


def make_mapper(**kw):
    m = HeadWaistMapper(waist_limits=WAIST_LIMITS, **kw)
    m.calibrate(IDENTITY)
    return m


def test_identity_gives_zeros():
    m = make_mapper()
    out = m.update(IDENTITY, dt=0.02)
    assert out.shape == (3,)
    np.testing.assert_allclose(out, np.zeros(3), atol=1e-9)


def test_deadband_suppresses_small_motion():
    m = make_mapper(deadband_rad=0.05)
    out = m.update(quat_yaw(0.03), dt=0.02)
    np.testing.assert_allclose(out, np.zeros(3), atol=1e-9)


def test_yaw_gain_applied():
    m = make_mapper(deadband_rad=0.0, ema_alpha=1.0, rate_limit_rad_s=100.0)
    out = m.update(quat_yaw(0.5), dt=0.02)
    assert out[0] == pytest.approx(0.5 * 1.0, abs=1e-6)  # waist_yaw = gain*rel_yaw
    assert abs(out[1]) < 1e-9 and abs(out[2]) < 1e-9


def test_rate_limit_bounds_step():
    m = make_mapper(deadband_rad=0.0, ema_alpha=1.0, rate_limit_rad_s=1.0)
    out = m.update(quat_yaw(1.0), dt=0.02)
    assert abs(out[0]) <= 1.0 * 0.02 + 1e-9


def test_waist_clamped_to_limits():
    m = make_mapper(deadband_rad=0.0, ema_alpha=1.0, rate_limit_rad_s=1000.0)
    for _ in range(200):
        out = m.update(quat_yaw(3.0), dt=0.05)
    assert out[0] <= WAIST_LIMITS[0, 1] + 1e-9


def test_hand_mapper_open_close():
    hm = TriggerHandMapper(close_fractions=np.full(22, 0.8), rate_limit=1000.0)
    upper = np.full(22, 1.5)
    closed = hm.update(-1.0, -1.0, upper, dt=1.0)   # -1 = close
    np.testing.assert_allclose(closed, 0.8 * 1.5, atol=1e-6)
    opened = hm.update(1.0, 1.0, upper, dt=1.0)     # +1 = open
    np.testing.assert_allclose(opened, 0.0, atol=1e-6)


def test_hand_mapper_rate_limited():
    hm = TriggerHandMapper(close_fractions=np.full(22, 0.8), rate_limit=1.0)
    upper = np.full(22, 1.5)
    step = hm.update(-1.0, -1.0, upper, dt=0.02)
    assert np.all(step <= 1.0 * 0.02 + 1e-9)


def test_hand_mapper_sides_independent():
    hm = TriggerHandMapper(close_fractions=np.full(22, 0.8), rate_limit=1000.0)
    upper = np.full(22, 1.0)
    out = hm.update(-1.0, 1.0, upper, dt=1.0)   # 왼손만 close
    assert np.all(out[:6] > 0.7) and np.all(out[12:17] > 0.7)   # 왼손 active+distal
    assert np.all(out[6:12] < 1e-6) and np.all(out[17:22] < 1e-6)  # 오른손


def test_hand_mapper_negative_closing_limit():
    """축이 미러링된 관절(닫힘 방향이 음수)도 제대로 닫힌다.

    회귀: 오른손 엄지 ``r_0_joint_thumb_proximal``의 범위는 (-1.7279, 0)이라 상한을 먹이면
    close 타겟이 0.8*0 = 0(= 열린 자세)이 되어 영영 닫히지 않았다. 닫히는 방향 리밋을
    부호 그대로 넘기면 음수 타겟이 rate limiter를 통과해 그대로 나와야 한다.
    """
    hm = TriggerHandMapper(close_fractions=np.full(22, 0.8), rate_limit=1000.0)
    closing = np.full(22, 1.5)
    closing[6] = -1.7279   # 오른손 엄지(active 슬라이스 6:12의 첫 칸)만 닫힘 방향이 음수

    closed = hm.update(-1.0, -1.0, closing, dt=1.0)
    assert closed[6] == pytest.approx(0.8 * -1.7279, abs=1e-6)
    np.testing.assert_allclose(np.delete(closed, 6), 0.8 * 1.5, atol=1e-6)

    opened = hm.update(1.0, 1.0, closing, dt=1.0)
    np.testing.assert_allclose(opened, 0.0, atol=1e-6)   # 음수 타겟도 0으로 되돌아온다

    # 좌우 독립성은 부호가 섞여도 유지된다 (오른손만 close)
    hm2 = TriggerHandMapper(close_fractions=np.full(22, 0.8), rate_limit=1000.0)
    out = hm2.update(1.0, -1.0, closing, dt=1.0)
    assert out[6] == pytest.approx(0.8 * -1.7279, abs=1e-6)
    assert np.all(out[7:12] > 0.7) and np.all(out[17:22] > 0.7)   # 오른손 나머지
    assert np.all(np.abs(out[:6]) < 1e-6) and np.all(np.abs(out[12:17]) < 1e-6)  # 왼손
