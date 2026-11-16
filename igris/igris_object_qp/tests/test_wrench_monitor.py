import time
import numpy as np
import pytest
from igris_object_qp.wrench_monitor import ReplaySource, is_fresh, WrenchMonitor


def test_paired_replay_latest_and_eof(tmp_path,monkeypatch):
    data=tmp_path/'input.npz'
    np.savez(data,time=[10.,10.05,10.1],q_sdk_rad=np.arange(93).reshape(3,31),tau_joint_Nm=np.arange(93).reshape(3,31)*2)
    clock=[100.]
    monkeypatch.setattr(time,'monotonic',lambda:clock[0])
    source=ReplaySource(data);clock[0]=100.06
    item=source.snapshot()
    assert item['sample_id']==2 and item['q'][0]==31 and item['tau'][0]==62
    assert item['sample_at']==pytest.approx(100.05)
    clock[0]=100.11
    assert source.snapshot() is None and source.finished


def test_stale_future_and_errors_hide_arrows():
    p=dict(status='LIVE',sample_at=10.,published_at=10.01)
    assert is_fresh(p,10.1,.25)
    assert not is_fresh(p,10.3,.25)
    assert not is_fresh(p,9.,.25)
    assert not is_fresh(dict(p,status='ERROR'),10.1,.25)
    assert not is_fresh({},10.1,.25)


def test_bad_replay_contract(tmp_path):
    path=tmp_path/'bad.npz'
    np.savez(path,time=[0.,0.],q_sdk_rad=np.zeros((2,31)),tau_joint_Nm=np.zeros((2,31)))
    with pytest.raises(ValueError):ReplaySource(path)


def test_no_implicit_live_source():
    with pytest.raises(ValueError):WrenchMonitor()
    with pytest.raises(ValueError):WrenchMonitor(dds_xml='x',replay_npz='y')
    with pytest.raises(ValueError):WrenchMonitor(replay_npz='x',rate_hz=1000)
