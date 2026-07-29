import numpy as np
import pytest

from umi_verifier.lift.jtc import CubicTrack, ToleranceChecker, quintic_profile


def test_cubic_passes_waypoints():
    tr = CubicTrack([0.0, 0.5, 1.0], [[0.0], [0.2], [1.0]], [[0.0], [0.5], [0.0]])
    pos, vel = tr.sample(0.5)          # 내부 웨이포인트: 위치·속도 정확 통과
    assert pos[0] == pytest.approx(0.2) and vel[0] == pytest.approx(0.5)
    pos, _ = tr.sample(0.0)
    assert pos[0] == pytest.approx(0.0)


def test_cubic_linear_degenerate():
    """양끝 속도가 구간 기울기와 같으면 cubic 은 직선으로 퇴화 — 보간 정합 검증."""
    tr = CubicTrack([0.0, 1.0], [[0.0], [1.0]], [[1.0], [1.0]])
    pos, vel = tr.sample(0.25)
    assert pos[0] == pytest.approx(0.25) and vel[0] == pytest.approx(1.0)


def test_cubic_clamps_outside():
    tr = CubicTrack([0.0, 1.0], [[0.0], [1.0]], [[0.0], [0.0]])
    for tq, expect in [(-1.0, 0.0), (2.0, 1.0)]:
        pos, vel = tr.sample(tq)
        assert pos[0] == expect and vel[0] == 0.0


def test_cubic_c1_continuity():
    tr = CubicTrack([0.0, 0.5, 1.0], [[0.0], [0.3], [0.1]], [[0.0], [-0.2], [0.0]])
    eps = 1e-6
    p_l, v_l = tr.sample(0.5 - eps)
    p_r, v_r = tr.sample(0.5 + eps)
    assert p_l[0] == pytest.approx(p_r[0], abs=1e-4)
    assert v_l[0] == pytest.approx(v_r[0], abs=1e-3)


def test_quintic_profile_endpoints():
    t, q, qd = quintic_profile([0.0, 1.0], [1.0, -1.0], 5.0, 100.0)
    assert t[0] == 0.0 and t[-1] == pytest.approx(5.0) and len(t) == 501
    assert np.allclose(q[0], [0.0, 1.0]) and np.allclose(q[-1], [1.0, -1.0])
    assert np.allclose(qd[0], 0.0) and np.allclose(qd[-1], 0.0, atol=1e-12)
    assert np.abs(qd).max() > 0.1      # 중간엔 실제로 움직임


def test_tolerance_checker():
    c = ToleranceChecker(names=["a", "b"], path_tol=np.array([0.35, 0.05]),
                         goal_tol=np.array([0.05, 0.01]), goal_time_s=1.0)
    assert c.check_path([0.0, 0.0], [0.3, 0.0]) == []
    assert c.check_path([0.0, 0.0], [0.4, 0.0]) == ["a"]
    assert c.check_path([0.0, 0.0], [0.4, 0.06]) == ["a", "b"]
    assert c.check_goal([0.0, 0.0], [0.04, 0.0]) == []
    assert c.check_goal([0.0, 0.0], [0.06, 0.005]) == ["a"]
