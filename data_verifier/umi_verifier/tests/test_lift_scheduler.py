import numpy as np
import pytest

from umi_verifier.lift.scheduler import LIFT_LOWER, build_lift_schedule

CFG = {"lift": {"lift_ref": -0.15, "z_head_base": 1.5901, "filter_window_s": 1.0,
                "v_on": 0.05, "v_off": 0.02, "hold_s": 0.4, "min_travel": 0.02,
                "rate_max": 0.5}}
FPS = 15.0
ZHB = CFG["lift"]["z_head_base"]


def _profile(z_lo=1.39, z_hi=1.50, t_up0=12.0, t_up1=13.5, dur=30.0, noise=0.003):
    """스쿼트→기립 스텝 프로파일 + 결정적 노이즈(vr_with_head_v5 실측 지터 std 1.8~9.3mm 모사)."""
    t = np.arange(0.0, dur, 1.0 / FPS)
    h = np.where(t < t_up0, z_lo,
                 np.where(t >= t_up1, z_hi,
                          z_lo + (z_hi - z_lo) * (t - t_up0) / (t_up1 - t_up0)))
    rng = np.random.default_rng(0)
    return t, h + rng.normal(0.0, noise, t.shape)


def test_two_plateaus_and_freeze():
    t, h = _profile()
    s = build_lift_schedule(t, h, CFG)
    assert [g.kind for g in s.segments] == ["plateau", "transition", "plateau"]
    p0, p1 = s.segments[0], s.segments[2]
    # 절대 매핑: 플래토 lift = head median − z_head_base (로봇 head 높이 == 사람 head 높이)
    assert p1.lift == pytest.approx(1.50 - ZHB, abs=0.005)   # 기립 1.50 → −0.0901
    assert p0.lift == pytest.approx(1.39 - ZHB, abs=0.01)    # 스쿼트 1.39 → −0.2001
    # 플래토 구간에서 lift 완전 정지(지터 구조적 차단)
    assert np.ptp(s.lift[p0.i0:p0.i1]) == 0.0
    assert np.ptp(s.lift[p1.i0 + 1:p1.i1]) == 0.0   # 램프 연장 여지로 첫 프레임 제외
    # 램프 rate 준수
    assert (np.abs(np.diff(s.lift)) * FPS).max() <= CFG["lift"]["rate_max"] + 1e-9


def test_min_travel_merge():
    t, h = _profile(z_lo=1.50, z_hi=1.51)   # Δ1cm < min_travel 2cm → 병합
    s = build_lift_schedule(t, h, CFG)
    assert [g.kind for g in s.segments] == ["plateau"]
    assert np.ptp(s.lift) == 0.0


def test_clamp_deep_squat():
    t, h = _profile(z_lo=0.90, z_hi=1.50)   # 0.90 − 1.5901 = −0.69 < 하한 −0.5 → 클램프
    s = build_lift_schedule(t, h, CFG)
    assert s.lift.min() == pytest.approx(LIFT_LOWER)
    assert any("도달범위" in w for w in s.warnings)   # 클램프 시 잔여 불일치 경고


def test_clamp_above_head_range():
    """사람 head 가 로봇 head 상한(z_head_base)보다 높으면 상한 0 에서 클램프 + 경고."""
    t, h = _profile(z_lo=1.62, z_hi=1.72)   # 둘 다 z_head_base(1.5901) 초과
    s = build_lift_schedule(t, h, CFG)
    assert s.lift.max() == pytest.approx(0.0) and np.ptp(s.lift) == 0.0
    assert any("도달범위" in w for w in s.warnings)


def test_no_plateau_warns():
    t = np.arange(0.0, 4.0, 1.0 / FPS)
    h = 1.2 + 0.1 * t                        # 전 구간 상승 — 플래토 없음
    s = build_lift_schedule(t, h, CFG)
    assert s.warnings and np.ptp(s.lift) == 0.0


def test_rate_limit_binds_and_bounded_erosion():
    """§5.5: rate 상한이 실제로 걸리는 영역 — 램프가 플래토를 침식하되 유한하고, 도달 후 완전 정지."""
    t, h = _profile()                                  # 원 램프 ≈0.07 m/s
    cfg = {"lift": dict(CFG["lift"], rate_max=0.05)}   # 0.05 < 0.07 → 클램프 발동
    s = build_lift_schedule(t, h, cfg)
    rate = np.abs(np.diff(s.lift)) * FPS
    assert rate.max() <= 0.05 + 1e-9                   # 상한 준수
    assert rate.max() > 0.049                          # 실제로 상한에서 걸림(사문화 방지)
    p_stand = s.segments[-1]
    assert p_stand.kind == "plateau"
    reach = int(np.argmax(s.lift == p_stand.lift))     # 램프가 플래토 값에 도달하는 첫 프레임
    assert p_stand.i0 <= reach < p_stand.i1            # 침식이 플래토 안에서 끝남
    assert np.ptp(s.lift[reach:]) == 0.0               # 도달 후 완전 정지
    assert (np.diff(s.lift) >= -1e-12).all()           # 상승 에피소드 — 단조
