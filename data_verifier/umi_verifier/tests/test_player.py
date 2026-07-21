import numpy as np

from umi_verifier.player import parse_keys, quintic_q


def test_arrow_keys():
    assert parse_keys(b"\x1b[C") == ["next"]
    assert parse_keys(b"\x1b[D") == ["prev"]
    assert parse_keys(b"\x1b[C\x1b[C\x1b[D") == ["next", "next", "prev"]


def test_replay_and_quit_keys():
    assert parse_keys(b"\r") == ["replay"]
    assert parse_keys(b"\n") == ["replay"]
    assert parse_keys(b" ") == ["replay"]
    assert parse_keys(b"q") == ["quit"]
    assert parse_keys(b"Q") == ["quit"]


def test_unknown_and_truncated_escape_ignored():
    assert parse_keys(b"x7\x1b[A") == []          # 위/아래 화살표·잡키 무시
    assert parse_keys(b"\x1b[C\x1b[") == ["next"]  # 잘린 escape 꼬리 무시
    assert parse_keys(b"") == []


def test_quintic_endpoints_and_shape():
    q0, q1 = np.zeros(14), np.arange(14, dtype=float)
    tr = quintic_q(q0, q1, 100)
    assert tr.shape == (100, 14)
    assert np.allclose(tr[0], q0) and np.allclose(tr[-1], q1)
    mid = tr[49]                                   # s(~0.5) ≈ 0.5
    assert np.all(np.abs(mid - q1 * 0.5) < q1 * 0.02 + 1e-9)


def test_quintic_min_two_points():
    tr = quintic_q(np.zeros(3), np.ones(3), 1)
    assert tr.shape == (2, 3)
