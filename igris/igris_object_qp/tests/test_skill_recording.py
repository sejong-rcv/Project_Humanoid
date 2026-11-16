import time
from types import SimpleNamespace
import numpy as np
import pytest
from igris_object_qp.skill_recording import Capture, save_recording, load_recording, validate, prepend_home


def sample(t, seq=1):
    return SimpleNamespace(received_ns=t,sequence=seq,q31=np.zeros(31),axes=np.zeros(6),buttons=(0,)*8)


def recording():
    c=Capture()
    t=time.monotonic_ns()
    c.put(sample(t)); c.start()
    c.put(sample(t+10_000_000)); c.put(sample(t+20_000_000,2)); c.stop()
    return c


def test_roundtrip(tmp_path):
    c=recording()
    path=save_recording(tmp_path,'ready',c.export())
    d=load_recording(path)
    assert [s['t_s'] for s in d['samples']]==[0,.01]
    assert not d['collision_validated']
    with pytest.raises(FileExistsError): save_recording(tmp_path,'ready',d)
    with pytest.raises(ValueError): save_recording(tmp_path,'../escape',d)


def test_stale_and_loss():
    c=Capture()
    with pytest.raises(ValueError): c.start()
    c.put(sample(time.monotonic_ns()-1_000_000_000))
    with pytest.raises(ValueError): c.start()
    c=recording(); c.discard(); c.start()
    c.latest=sample(time.monotonic_ns()-1_000_000_000)
    c.check_stale()
    assert not c.active


def test_gap_stops_without_bridging():
    c=recording(); c.discard(); c.start()
    t=time.monotonic_ns()
    c.put(sample(t)); c.put(sample(t+600_000_000))
    assert not c.active and len(c.rows)==1


def test_no_accidental_discard():
    c=recording()
    with pytest.raises(ValueError): c.start()
    c.discard(); c.start()
    with pytest.raises(ValueError): c.discard()
    with pytest.raises(ValueError): c.export()


def test_invalid_data():
    data=recording().export()
    data['samples'][1]['t_s']=0
    with pytest.raises(ValueError): validate(data)
    data=recording().export(); data['samples'][0]['q31'][0]=float('nan')
    with pytest.raises(ValueError): validate(data)


def test_home_prefix_preserves_all_raw_samples(tmp_path):
    raw=recording().export()
    for row in raw['samples']: row['q31']=[.5]*31
    merged=prepend_home(raw,np.zeros(31),3.)
    assert len(merged['samples'])==302
    assert merged['samples'][0]['q31']==[0.]*31
    assert merged['samples'][300]['q31']==[.5]*31
    assert merged['samples'][300]['t_s']==3.
    assert merged['samples'][-1]['t_s']==3.01
    assert merged['raw_samples']==raw['samples']
    assert merged['samples'][0]['received_ns'] is None
    assert not merged['home_transition']['home_verified']
    assert load_recording(save_recording(tmp_path,'ready_home',merged))==merged


def test_capture_freezes_home_options():
    c=Capture(); t=time.monotonic_ns(); c.put(sample(t))
    home=np.zeros(31)
    c.start(home_q=home,transition_s=2.)
    home[:]=9
    c.put(sample(t+10_000_000)); c.stop()
    d=c.export()
    assert d['samples'][0]['q31']==[0.]*31
    assert d['samples'][-1]['t_s']==2.


def test_waist_locked_raw_preserved():
    c=Capture(); t=time.monotonic_ns(); c.put(sample(t))
    home=np.zeros(31)
    c.start(home_q=home,waist_home=home,transition_s=1.)
    s=sample(t+10_000_000); s.q31[:]=.4
    c.put(s); c.stop()
    data=c.export()
    assert all(row['q31'][:3]==[0.,0.,0.] for row in data['samples'])
    assert data['samples'][-1]['q31'][15]==.4
    assert data['raw_samples'][0]['q31'][:3]==[.4,.4,.4]
