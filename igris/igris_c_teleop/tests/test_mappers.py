import numpy as np
import pytest

from igris_c_teleop.retargeting.mappers import HeadWaistMapper, TorsoWaistMapper, TriggerHandMapper, _quat_mul

WAIST_LIMITS = np.array([[-1.0, 1.0], [-0.3, 0.3], [-0.3, 0.6]])
IDENTITY = np.array([0.0, 0.0, 0.0, 1.0])


def quat_yaw(angle):
    return np.array([0.0, 0.0, np.sin(angle / 2), np.cos(angle / 2)])


def quat_pitch(angle):
    return np.array([0.0, np.sin(angle / 2), 0.0, np.cos(angle / 2)])


def quat_roll(angle):
    return np.array([np.sin(angle / 2), 0.0, 0.0, np.cos(angle / 2)])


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


# ---------------------------------------------------------------------------
# TorsoWaistMapper — 강체 상체 모델 (pitch/roll ← HMD 위치, yaw ← z-twist)
# ---------------------------------------------------------------------------

LEVER = 0.6
P0 = np.array([0.1, -0.2, 1.6])  # 캘리브레이션 HMD 위치 (임의 오프셋)
PIVOT = P0 - np.array([0.0, 0.0, LEVER])
TORSO_LIMITS = np.array([[-1.0, 1.0], [-0.5, 0.5], [-0.8, 0.8]])


def rigid_pose(yaw=0.0, pitch=0.0, roll=0.0, q0=IDENTITY):
    """허리 (yaw, pitch, roll) 회전 시 강체 상체 모델의 HMD 포즈 7D.

    토르소 회전 R = Rz(yaw)·Ry(pitch)·Rx(roll)이 피벗 중심으로 레버(수직 L)를 돌리고,
    HMD 방향도 같이 돈다 (목 고정): q = q_torso ⊗ q0.
    """
    q_torso = _quat_mul(quat_yaw(yaw), _quat_mul(quat_pitch(pitch), quat_roll(roll)))
    sy, cy = np.sin(yaw), np.cos(yaw)
    sp, cp = np.sin(pitch), np.cos(pitch)
    sr, cr = np.sin(roll), np.cos(roll)
    # R·ẑ 를 손계산: Ry(p)Rx(r)ẑ = (sp·cr, -sr, cp·cr), 그 뒤 Rz(y)
    v = np.array([sp * cr, -sr, cp * cr])
    v = np.array([cy * v[0] - sy * v[1], sy * v[0] + cy * v[1], v[2]])
    pos = PIVOT + LEVER * v
    return np.concatenate([pos, _quat_mul(q_torso, q0)])


def make_torso_mapper(q0=IDENTITY, **kw):
    kw.setdefault("deadband_rad", 0.0)
    kw.setdefault("ema_alpha", 1.0)
    kw.setdefault("rate_limit_rad_s", 1000.0)
    m = TorsoWaistMapper(waist_limits=TORSO_LIMITS, lever_arm_m=LEVER, **kw)
    m.calibrate(np.concatenate([P0, q0]))
    return m


def test_torso_identity_gives_zeros():
    m = make_torso_mapper()
    np.testing.assert_allclose(m.update(rigid_pose(), dt=0.02), np.zeros(3), atol=1e-9)


def test_torso_rigid_bend_recovers_angles():
    """강체 가정 하의 (yaw, pitch, roll) 복합 굽힘을 그대로 복원한다 (1:1, 게인 없음)."""
    m = make_torso_mapper()
    out = m.update(rigid_pose(yaw=0.3, pitch=0.2, roll=0.1), dt=0.02)
    np.testing.assert_allclose(out, [0.3, 0.1, 0.2], atol=1e-6)  # (yaw, roll, pitch) 순


def test_torso_pure_forward_bend():
    m = make_torso_mapper()
    out = m.update(rigid_pose(pitch=0.4), dt=0.02)
    np.testing.assert_allclose(out, [0.0, 0.0, 0.4], atol=1e-6)


def test_torso_neck_nod_rejected():
    """목만 끄덕이면(HMD 회전만, 위치 불변) 허리 pitch가 나가지 않는다 — 위치 기반의 핵심."""
    m = make_torso_mapper()
    nod = np.concatenate([P0, quat_pitch(0.4)])  # 위치는 캘리브레이션 그대로
    out = m.update(nod, dt=0.02)
    np.testing.assert_allclose(out, np.zeros(3), atol=1e-6)


def test_torso_yaw_from_orientation():
    """허리 yaw는 HMD 위치를 안 바꾸므로 회전(z-twist)에서 온다."""
    m = make_torso_mapper()
    out = m.update(rigid_pose(yaw=0.5), dt=0.02)
    np.testing.assert_allclose(out, [0.5, 0.0, 0.0], atol=1e-6)


def test_torso_calibration_heading_invariance():
    """앵커 기준 90°를 보고 캘리브레이션해도 '내 정면으로 숙임'이 pitch로 잡힌다."""
    psi = np.pi / 2
    q0 = quat_yaw(psi)
    m = TorsoWaistMapper(waist_limits=TORSO_LIMITS, lever_arm_m=LEVER,
                         deadband_rad=0.0, ema_alpha=1.0, rate_limit_rad_s=1000.0)
    m.calibrate(np.concatenate([P0, q0]))
    # 사람 정면(월드 +y 쪽)으로 숙임: 토르소 회전 = Rz(psi)·Ry(th)·Rz(psi)⁻¹ 를 레버에 적용
    th = 0.3
    v = np.array([np.sin(th), 0.0, np.cos(th)])                       # 자기 프레임에서 숙임
    v = np.array([np.cos(psi) * v[0] - np.sin(psi) * v[1],            # 월드로 회전
                  np.sin(psi) * v[0] + np.cos(psi) * v[1], v[2]])
    pos = PIVOT + LEVER * v
    q = _quat_mul(_quat_mul(quat_yaw(psi), quat_pitch(th)), _quat_mul(quat_yaw(-psi), q0))
    out = m.update(np.concatenate([pos, q]), dt=0.02)
    np.testing.assert_allclose(out, [0.0, 0.0, th], atol=1e-6)


def test_torso_gaze_down_calibration_robust():
    """고개를 살짝 숙인 채 캘리브레이션해도(HMD pitch ≠ 토르소 pitch) 이후 강체 숙임을 복원한다."""
    q0 = quat_pitch(-0.3)  # 캘리브레이션 때 시선이 아래로
    m = make_torso_mapper(q0=q0)
    out = m.update(rigid_pose(pitch=0.4, q0=q0), dt=0.02)
    np.testing.assert_allclose(out, [0.0, 0.0, 0.4], atol=1e-6)


def test_torso_deadband_and_rate_limit():
    m = TorsoWaistMapper(waist_limits=TORSO_LIMITS, lever_arm_m=LEVER,
                         deadband_rad=0.05, ema_alpha=1.0, rate_limit_rad_s=1.0)
    m.calibrate(np.concatenate([P0, IDENTITY]))
    np.testing.assert_allclose(m.update(rigid_pose(pitch=0.03), dt=0.02), np.zeros(3), atol=1e-9)
    out = m.update(rigid_pose(pitch=0.5), dt=0.02)
    assert abs(out[2]) <= 1.0 * 0.02 + 1e-9  # slew 제한


def test_torso_clamped_to_limits():
    m = make_torso_mapper()
    out = None
    for _ in range(50):
        out = m.update(rigid_pose(roll=0.9), dt=0.05)
    assert out[1] <= TORSO_LIMITS[1, 1] + 1e-9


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
