import csv
import json
from types import SimpleNamespace
import pytest
from igris_core.transport.base import _lowstate_data, _lowcmd_data
from igris_core.io.recording import JsonlRecorder
from igris_object_qp.upper_body_recording import arm_rows, main, recording_options, recording_health


def sample():
    return dict(stream='lowstate',host_receive_monotonic_ns=100,
                source_header=dict(sequence=3,timestamp=dict(sec=2,nanosec=7)),
                data=_lowstate_data(SimpleNamespace(
                    joint_state=[SimpleNamespace(q=i,dq=.2,tau_est=5.,status_bits=8) for i in range(31)],
                    motor_state=[SimpleNamespace(q=i+.5,dq=.3,tau_est=6.,temperature=42,status_bits=16) for i in range(31)])))


def test_measured_fields_no_motor_joint_mix():
    rows=list(arm_rows(sample()))
    assert len(rows)==14 and [r['axis_index'] for r in rows]==list(range(15,29))
    r=rows[5]  # Wrist PJS coordinates must stay distinct.
    assert (r['pos'],r['motor_pos'])==(20,20.5)
    assert (r['tau_est'],r['motor_tau_est'],r['temperature_C'],r['err'],r['motor_err'])==(5.,6.,42,8,16)
    assert r['host_monotonic_ns']==100 and r['source_sec']==2
    assert 'pos_star' not in r


def test_commands_are_separate_and_failed_publish_is_not_success():
    data=_lowcmd_data(SimpleNamespace(
        motors=[SimpleNamespace(q=i,dq=.1,tau=.2,kp=200,kd=3) for i in range(31)],
        kinematic_modes=[1,0,0,1,1]))
    r=list(arm_rows(dict(stream='lowcmd_out',data=data,
                        host_publish_attempt_monotonic_ns=110,outcome={'success':False})))[0]
    assert [r[k] for k in ('pos_star','vel_star','tau_star','kp','kd')]==[15,.1,.2,200,3]
    assert not r['publish_success'] and r['host_monotonic_ns']==110
    assert json.loads(r['kinematic_modes'])==[1,0,0,1,1]
    assert 'pos' not in r
    incoming=list(arm_rows(dict(stream='lowcmd_in',data=data,is_local_frame=False,
                               host_receive_monotonic_ns=120)))[0]
    assert incoming['is_local_frame'] is False and incoming['publish_success'] is None


def test_missing_values_are_not_zero():
    r=list(arm_rows(dict(stream='lowstate',data={})))[0]
    assert all(r[k] is None for k in ('pos','vel','tau_est','temperature_C','err'))


def test_session_options_async_roundtrip_and_exclusive_csv(tmp_path):
    opts=recording_options(tmp_path)
    assert opts['record_metadata']['arm_indices']==list(range(15,29))
    with JsonlRecorder(opts['record_path'],metadata=opts['record_metadata']) as recorder:
        assert recorder.record(sample())
    assert recorder.health()['written']>=2
    assert recorder.health()['dropped_queue_full']==0
    target=tmp_path/'arms.csv'
    main([opts['record_path'],'--csv',str(target)])
    with target.open() as f:rows=list(csv.DictReader(f))
    assert len(rows)==14 and rows[0]['pos_star']==''
    with pytest.raises(FileExistsError):main([opts['record_path'],'--csv',str(target)])


def test_health_failure_is_reported_not_raised():
    class Broken:
        def recording_health(self):raise RuntimeError('unavailable')
    assert recording_health(None) is None
    assert 'unavailable' in recording_health(Broken())['health_error']
