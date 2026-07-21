import json

from rcv_worker_replay.limits import ARM_L_JOINTS, ARM_R_JOINTS
from rcv_worker_replay.report import tracking_errors, write_report
from rcv_worker_replay.traj_file import TrajFile


def _traj():
    # 1초 동안 0 → 0.3 선형 램프 (모든 조인트 동일)
    n = 31
    return TrajFile(
        episode="ep", verdict="PASS",
        joint_names=ARM_L_JOINTS + ARM_R_JOINTS,
        locked_joints={}, rate_hz=30.0,
        t=[i / 30 for i in range(n)],
        q=[[0.01 * i] * 14 for i in range(n)],
        qd=[[0.3] * 14 for _ in range(n)])


def test_perfect_tracking_near_zero():
    traj = _traj()
    names = traj.joint_names
    samples = [(t, {nm: 0.3 * t for nm in names}) for t in
               [0.05, 0.33, 0.5, 0.77, 0.99]]
    errs = tracking_errors(traj, samples)
    assert all(v["max"] < 1e-6 and v["rms"] < 1e-6 for v in errs.values())


def test_constant_offset_detected():
    traj = _traj()
    names = traj.joint_names
    samples = [(t, {nm: 0.3 * t + 0.02 for nm in names}) for t in [0.2, 0.5, 0.8]]
    errs = tracking_errors(traj, samples)
    assert all(abs(v["max"] - 0.02) < 1e-9 for v in errs.values())


def test_time_scale_interp():
    traj = _traj()
    names = traj.joint_names
    # time_scale 2 → 실행 t=1.0 은 원본 t=0.5 지점 = 0.15
    samples = [(1.0, {nm: 0.15 for nm in names})]
    errs = tracking_errors(traj, samples, time_scale=2.0)
    assert all(v["max"] < 1e-9 for v in errs.values())


def test_empty_samples_returns_empty_dict():
    # Consumer contract: an empty tracking dict must be treated as failure by
    # report consumers (the mock integration checker does exactly that). This
    # test pins the current "silent empty" behavior so it can't change unnoticed.
    assert tracking_errors(_traj(), []) == {}


def test_write_report(tmp_path):
    p = write_report(tmp_path / "r.json", {"result": "success", "exit_code": 0})
    assert json.loads(p.read_text())["result"] == "success"
