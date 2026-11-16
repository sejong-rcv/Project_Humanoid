from igris_object_qp.walk_low_session import (
    policy_frame_ready,
    walk_low_prepare_ready,
    walk_low_ready,
)


def policy_state(**changes):
    state=dict(fresh=True,real=True,mode='WALK_LOW',initialized=True,torque_on=True,
        estop=False,other_writer=True,external_lowcmd=dict(q=[0.]*31),external_lowcmd_age_s=.01)
    state.update(changes)
    return state


def packet(**changes):
    state=policy_state(**changes)
    return dict(kind='READ_ONLY',ipc_age_s=.1,robot=state)


def test_walk_low_overlay_requires_external_policy_frame():
    assert policy_frame_ready(policy_state())
    assert walk_low_ready(packet())
    assert walk_low_ready(packet(other_writer=False,external_lowcmd=None,external_lowcmd_age_s=None))
    for key,value in [('mode','LOW'),('fresh',False),('real',False),('torque_on',False)]:
        assert not walk_low_ready(packet(**{key:value}))


def test_explicit_transition_requires_quiet_pre_walk_state():
    start=dict(kind='READ_ONLY',ipc_age_s=.1,robot=dict(
        fresh=True,real=True,estop=False,other_writer=False,mode='STOP',
        initialized=True,torque_on=True))
    assert walk_low_prepare_ready(start)
    assert not walk_low_prepare_ready({**start,'robot':{**start['robot'],'other_writer':True}})
    assert not walk_low_prepare_ready(packet())
    for field in ('initialized','torque_on'):
        assert not walk_low_prepare_ready({**start,'robot':{**start['robot'],field:False}})


def test_walk_ready_action_is_forwarded(tmp_path):
    from igris_object_qp.walk_low_session import WalkLowSession
    from types import SimpleNamespace
    session=SimpleNamespace(directory=tmp_path,events=[])
    WalkLowSession.action(session,'ready',1)
    assert session.events[0]['action']=='ready'
    assert (tmp_path/'actions.json').exists()
    WalkLowSession.action(session,'tow3',2)
    assert session.events[1]['action']=='tow3'


def test_walk_attachment_only_plans_ready_when_explicit():
    import ast
    import inspect
    from igris_object_qp.walk_low_session import _worker
    tree=ast.parse(inspect.getsource(_worker))
    calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)]
    assert inspect.signature(_worker).parameters['run_ready'].default is False
    guarded=next(n for n in ast.walk(tree) if isinstance(n,ast.If) and isinstance(n.test,ast.Name) and n.test.id=='run_ready')
    assert any(isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='plan_ready' for n in ast.walk(guarded))
    trial=next(n for n in calls if n.func.id=='ready_tow3_trial')
    assert any(k.arg=='skip_ready' and isinstance(k.value,ast.UnaryOp) and isinstance(k.value.op,ast.Not) and k.value.operand.id=='run_ready'
               for k in trial.keywords)


def test_fault_diagnostics_survive_context_cleanup(tmp_path, monkeypatch):
    from igris_core.core.robot import _require_safe
    from igris_object_qp import walk_low_authority, walk_low_session
    from igris_object_qp.simulator_ipc import read_packet
    import pytest
    state = dict(fresh=False, mode='WALK_LOW', ages_s={'lowstate': 2.008},
                 status_error='lowstate: synthetic reader failure',
                 lowstate_diagnostics=dict(callback_count=5, accepted_count=5,
                     reader=dict(thread_alive=False, phase='failed', error_type='OSError')))
    with pytest.raises(RuntimeError) as caught:
        _require_safe(state)
    error = caught.value
    class FailedContext:
        def __enter__(self):
            return self
        def status(self):
            raise error
        def __exit__(self, *args):
            state['lowstate_diagnostics']['reader']['phase'] = 'closed'
    monkeypatch.setattr(walk_low_authority, 'PolicyOwnedWalkRobot', lambda **kwargs: FailedContext())
    walk_low_session._worker(tmp_path, 'unused', 'unused', {}, False)
    packet = read_packet(tmp_path/'telemetry_fault.json')
    assert packet['diagnostics']['lowstate']['reader']['phase'] == 'failed'
    assert packet['diagnostics']['status_error'] == 'lowstate: synthetic reader failure'
    assert read_packet(tmp_path/'status.json')['status'] == 'FAULT'
    assert 'fresh telemetry required' in packet['error']


def test_unrelated_error_does_not_create_telemetry_diagnostics(tmp_path):
    from igris_object_qp.walk_low_session import record_telemetry_fault
    record_telemetry_fault(tmp_path, RuntimeError('unrelated'))
    assert not (tmp_path/'telemetry_fault.json').exists()


def test_diagnostic_write_failure_does_not_replace_fault(tmp_path, monkeypatch, caplog):
    from igris_object_qp import walk_low_session
    error = RuntimeError('original fault')
    error.telemetry_diagnostics = {'ages_s': {'lowstate': 2.008}}
    def unavailable(*args):
        raise OSError('synthetic disk error')
    monkeypatch.setattr(walk_low_session, 'write_packet', unavailable)
    walk_low_session.record_telemetry_fault(tmp_path, error)
    assert 'Could not save telemetry fault diagnostics' in caplog.text
