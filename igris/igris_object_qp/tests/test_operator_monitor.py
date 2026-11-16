import time
from igris_object_qp.operator_monitor import OperatorMonitor,age_snapshot,_monitor_worker
from igris_object_qp.operator_panel import readiness_reasons,telemetry_values


def packet():
    return dict(at=10.,kind='READ_ONLY',robot=dict(fresh=True,real=True,estop=False,ages_s={'lowstate':.1}),
        lowstate=dict(joint_q=[0.]*31,joint_tau_est=[None]*31,ages_s={'lowstate':.1}))


def test_ipc_delay_is_added_to_sensor_age_and_stale_values_hidden():
    p=packet();fresh=age_snapshot(p,10.1)
    assert abs(fresh['lowstate']['ages_s']['lowstate']-.2)<1e-8
    assert telemetry_values(fresh) is not None
    stale=age_snapshot(p,11.)
    assert telemetry_values(stale) is None
    assert p['lowstate']['ages_s']['lowstate']==.1


def test_snapshot_receive_age_and_rate_are_not_aged_by_gui_polling():
    p=packet()
    p['lowstate']['receive_stats']=dict(hz=500.,window_s=1.,window_count=500,received_count=2000)
    first=age_snapshot(p,10.05)
    second=age_snapshot(p,10.09)
    assert first['lowstate']['snapshot_ages_s']==second['lowstate']['snapshot_ages_s']=={'lowstate':.1}
    assert abs(second['lowstate']['ages_s']['lowstate']-.19)<1e-8
    assert first['lowstate']['receive_stats']==second['lowstate']['receive_stats']==p['lowstate']['receive_stats']
    assert 'snapshot_ages_s' not in p['lowstate']


def test_real_transmission_blockers_cannot_be_removed_by_fresh_feedback():
    config=dict(motion=dict(kinematic_modes=[0,0,0,1,0]))
    reasons=readiness_reasons(config,dict(collision_validated=False),age_snapshot(packet(),10.))
    assert any('coordinate modes differ' in r for r in reasons)
    assert any('sender not enabled' in r for r in reasons)
    assert any('HOME' in r for r in reasons)
    assert any('return path' in r for r in reasons)


def test_hoist_waist_mode_is_not_mistaken_for_an_arm_qp_mismatch():
    config=dict(motion=dict(kinematic_modes=[1,0,0,1,1]))
    reasons=readiness_reasons(config,dict(collision_validated=True),age_snapshot(packet(),10.))
    assert not any('coordinate modes differ' in r for r in reasons)


def test_missing_and_nonfinite_joint_values_are_not_rendered():
    assert telemetry_values(None) is None
    p=age_snapshot(packet(),10.);p['lowstate']['joint_q'][0]=float('nan')
    assert telemetry_values(p) is None


def test_mock_runs_in_separate_process_and_exit_is_observable(tmp_path):
    monitor=OperatorMonitor(tmp_path/'unused.toml',tmp_path/'unused.xml',mock=True)
    assert monitor.process is None
    try:
        monitor.connect();pid=monitor.process.pid
        deadline=time.monotonic()+8
        p=None
        while time.monotonic()<deadline:
            p=monitor.snapshot()
            if p is not None:break
            time.sleep(.02)
        assert p is not None and p['kind']=='MOCK'
        assert not p['robot']['real'] and p['lowstate']['joint_tau_est']==[None]*31
        monitor.process.terminate();monitor.process.join(timeout=1)
        monitor.snapshot()
        assert 'exited' in monitor.error
        assert pid is not None
    finally:monitor.close()
    assert monitor.snapshot() is None


def test_real_monitor_calls_only_read_only_lifecycle(monkeypatch,tmp_path):
    import json
    import igris_core
    import igris_object_qp.imu_preview as imu
    calls=[];stop=tmp_path/'stop';mail=tmp_path/'mail.json';xml=tmp_path/'dds.xml'
    xml.write_text('<CycloneDDS/>')
    class Robot:
        domain_id=0;namespace='igris_c_IG17';_connected=False
        def __init__(self,**kwargs):calls.append('construct')
        def __enter__(self):self._connected=True;calls.append('connect');return self
        def status(self):calls.append('status');return dict(mode='STOP')
        def __exit__(self,*args):calls.append('close')
    class Reader:
        error=''
        def start(self,*args):calls.append('subscribe')
        def snapshot(self):return None
        def close(self):calls.append('reader_close')
    ticks=[]
    def sleep(_):
        ticks.append(1)
        if len(ticks)==2:stop.touch()
    monkeypatch.setattr(igris_core,'Robot',Robot)
    monkeypatch.setattr(imu,'LowStatePreview',Reader)
    monkeypatch.setattr('igris_object_qp.operator_monitor.time.sleep',sleep)
    _monitor_worker(str(mail),str(stop),'profile.toml',str(xml),False)
    assert calls==['construct','connect','subscribe','status','reader_close','close']
    assert json.loads(mail.read_text())['kind']=='READ_ONLY'
