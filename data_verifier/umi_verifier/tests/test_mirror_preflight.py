from umi_verifier.cli.replay_player_mirror import _preflight


def _pts(n=3, head=False):
    dt = 1 / 15
    pts = []
    for i in range(n):
        p = {"t": i * dt, "q": [0.0] * 14, "qd": [0.0] * 14,
             "lift": -0.15, "lift_qd": 0.0}
        if head:
            p["head"] = [0.3, 0.0]
            p["head_qd"] = [0.0, 0.0]
        pts.append(p)
    return pts


def test_pass_both_modes():
    assert _preflight(_pts(), False, 1.0) == []
    assert _preflight(_pts(head=True), True, 1.0) == []


def test_head_field_inconsistency():
    pts = _pts(head=True)
    del pts[1]["head"]
    assert any("불일치" in e for e in _preflight(pts, True, 1.0))


def test_head_qd_violation():
    pts = _pts(head=True)
    pts[1]["head_qd"] = [3.0, 0.0]
    assert any("head_qd" in e for e in _preflight(pts, True, 1.0))


def test_lift_range_violation():
    pts = _pts()
    pts[1]["lift"] = -0.7
    assert any("lift 위치" in e for e in _preflight(pts, False, 1.0))
