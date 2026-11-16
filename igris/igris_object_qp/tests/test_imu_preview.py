from types import SimpleNamespace
from igris_object_qp.imu_preview import LowStatePreview


def test_read_only_snapshot_age_and_joint_not_motor(monkeypatch):
    monkeypatch.setattr('igris_object_qp.imu_preview.time.monotonic',lambda:10.)
    reader=LowStatePreview()
    assert reader.snapshot() is None
    reader.put(SimpleNamespace(imu_state=SimpleNamespace(quaternion=[1,0,0,0]),
        joint_state=[SimpleNamespace(q=.1)]*31,
        motor_state=[SimpleNamespace(q=9.)]*31))
    monkeypatch.setattr('igris_object_qp.imu_preview.time.monotonic',lambda:11.)
    assert reader.snapshot()['ages_s']['lowstate']==1.
    assert reader.snapshot()['joint_q']==[.1]*31
    assert reader.received==1
    assert reader.snapshot()['joint_tau_est']==[None]*31


def test_joint_motor_torque_preserved_separately():
    reader=LowStatePreview()
    reader.put(SimpleNamespace(imu_state=SimpleNamespace(quaternion=[1,0,0,0]),
        joint_state=[SimpleNamespace(q=0.,tau_est=-2.5)]*31,
        motor_state=[SimpleNamespace(tau_est=1.25)]*31))
    snapshot=reader.snapshot()
    assert snapshot['joint_tau_est']==[-2.5]*31
    assert snapshot['motor_tau_est']==[1.25]*31


def test_motor_temperature_missing_and_alias():
    reader=LowStatePreview()
    reader.put(SimpleNamespace(imu_state=SimpleNamespace(quaternion=[1,0,0,0]),
        joint_state=[SimpleNamespace(q=0.,temperature=99.)]*31,
        motor_state=[SimpleNamespace(temperature=40.),SimpleNamespace(temp=42.5),SimpleNamespace()]))
    assert reader.snapshot()['motor_temperature_c']==[40.,42.5,None]


def test_tow3_idle_timeout_keeps_waiting(monkeypatch,tmp_path):
    from igris_object_qp.live_preview import PersistentMasterArmSubscriber, MasterArmSubscriber
    calls=[]
    def idle(self):
        calls.append(1)
        if len(calls)==3:
            self._stop.set()
    monkeypatch.setattr(MasterArmSubscriber,'_run',idle)
    subscriber=PersistentMasterArmSubscriber(lambda s:None,dds_xml=tmp_path/'dds.xml')
    subscriber._run()
    assert len(calls)==3


def test_receive_hz_counts_callbacks_not_snapshot_calls(monkeypatch):
    now=[10.]
    monkeypatch.setattr('igris_object_qp.imu_preview.time.monotonic',lambda:now[0])
    reader=LowStatePreview()
    msg=SimpleNamespace(imu_state=SimpleNamespace(quaternion=[1,0,0,0]),
        joint_state=[SimpleNamespace(q=.1)]*31)
    reader.put(msg)
    assert reader.snapshot()['receive_stats']['hz'] is None  # First window incomplete.
    for i in range(1,501):
        now[0]=10.+i/500
        reader.put(msg)
    snapshot=reader.snapshot()
    assert snapshot['receive_stats']==dict(received_count=501,window_s=1.,window_count=500,hz=500.)
    for _ in range(20):
        assert reader.snapshot()['receive_stats']==snapshot['receive_stats']
    assert reader.received==501


def test_receive_window_expires_during_silence_and_recovers(monkeypatch):
    now=[10.]
    monkeypatch.setattr('igris_object_qp.imu_preview.time.monotonic',lambda:now[0])
    reader=LowStatePreview()
    msg=SimpleNamespace(imu_state=SimpleNamespace(quaternion=[1,0,0,0]),
        joint_state=[SimpleNamespace(q=.1)]*31)
    reader.put(msg)
    now[0]=12.
    snapshot=reader.snapshot()
    assert snapshot['receive_stats']['hz']==0.
    assert snapshot['ages_s']['lowstate']==2.
    assert snapshot['joint_q']==[.1]*31  # Same retention policy, no fake new receive.
    assert not reader._receive_times
    reader.put(msg)
    assert reader.snapshot()['receive_stats']['hz']==1.
    assert reader.snapshot()['ages_s']['lowstate']==0.


def test_receive_history_is_trimmed_without_gui_polling(monkeypatch):
    now=[10.]
    monkeypatch.setattr('igris_object_qp.imu_preview.time.monotonic',lambda:now[0])
    reader=LowStatePreview()
    msg=SimpleNamespace(imu_state=SimpleNamespace(quaternion=[1,0,0,0]),joint_state=[])
    for i in range(1001):
        now[0]=10.+i/100
        reader.put(msg)
    assert len(reader._receive_times)==100
    assert reader.received==1001
