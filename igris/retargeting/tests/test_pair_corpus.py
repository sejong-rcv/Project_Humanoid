"""verify() 의 배제 사유 분기 — 가짜 pkl 로만 확인한다 (리타게팅 없음)."""
import pickle

import numpy as np
import pytest

import pair_corpus as pc


def write(path, n=120, fps=30.0, ndof=29, jump=0.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    rp = np.zeros((n, 3)); rp[n // 2:, 0] = jump
    with open(path, "wb") as f:
        pickle.dump({"fps": fps, "root_pos": rp, "dof_pos": np.zeros((n, ndof))}, f)


@pytest.mark.parametrize("kw, why", [
    ({}, None),
    ({"n": 119}, "frames"),
    ({"fps": 29.0}, "fps"),
    ({"ndof": 28}, "dof"),
    ({"jump": 0.5}, "root jump"),
])
def test_verify(tmp_path, monkeypatch, kw, why):
    monkeypatch.setattr(pc, "PHI", tmp_path)
    write(tmp_path / "igris" / "a.pkl", **kw)
    write(tmp_path / "g1" / "a.pkl", ndof=43)
    pairs, excluded = pc.verify(["a.pkl"])
    assert (len(pairs), len(excluded)) == ((1, 0) if why is None else (0, 1))
    if why:
        assert excluded[0]["why"].startswith(why)


def test_verify_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(pc, "PHI", tmp_path)
    write(tmp_path / "igris" / "a.pkl")
    assert pc.verify(["a.pkl"])[1][0]["why"] == "missing"
