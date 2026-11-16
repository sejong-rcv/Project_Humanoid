import json
from types import SimpleNamespace

import pytest

from igris_object_qp.simulator_ipc import SimulatorMailbox, command_target, OWNED, write_packet
from igris_object_qp.simulator_ipc import SessionClock, can_enable


def test_runtime_starts_only_at_enable():
    clock = SessionClock(600)
    assert not clock.expired(10000)
    clock.enable(10000)
    assert not clock.expired(10599)
    clock.enable(10599)
    assert clock.expired(10600)


def test_enable_requires_fresh_waiting_session():
    assert can_enable(dict(status='WAIT_ENABLE', ipc_age_s=.1))
    for state in ('ENDED', 'FAULT', 'INITIALIZING', 'TRACKING'):
        assert not can_enable(dict(status=state, ipc_age_s=.1))
    assert not can_enable(dict(status='WAIT_ENABLE', ipc_age_s=.6))
    assert not can_enable(None)


def packet(**extra):
    return dict(session='test',monotonic_ns=100,enabled=True,accepted=True,mode='TOW3',q=[1.]*31,**extra)


def test_stale_wrong_session_and_disable_hold():
    prior=[.2]*31
    for value in (None,{},packet()):
        q,reason=command_target(value,'wrong',100,prior)
        assert q==prior and reason=='STALE_HOLD'
    q,reason=command_target(packet(),'test',600_000_101,prior)
    assert q==prior and reason=='STALE_HOLD'
    value=packet();value['enabled']=False
    assert command_target(value,'test',100,prior)==(prior,'DISABLED')


def test_step_bound_non_owned_preserved_and_fault_rejected():
    prior=[.1]*31
    q,status=command_target(packet(),'test',100,prior)
    assert status=='CATCHING_UP'
    for i in range(31):
        assert q[i]==pytest.approx(.1+.5*.02/1.875 if i in OWNED else .1)
    value=packet();value['mode']='FAULT'
    with pytest.raises(ValueError):command_target(value,'test',100,prior)
    value=packet();value['q'][15]=float('nan')
    with pytest.raises(ValueError):command_target(value,'test',100,prior)


def test_mailbox_requires_isolated_manifest_and_defaults_disabled(tmp_path):
    with pytest.raises(ValueError):SimulatorMailbox(tmp_path)
    write_packet(tmp_path/'session.json',dict(kind='vendor-sim-network-none',session='test'))
    box=SimulatorMailbox(tmp_path)
    box.publish(SimpleNamespace(state='PAUSED',q=[0.]*31))
    value=json.loads((tmp_path/'command.json').read_text())
    assert not value['enabled'] and value['mode']=='PAUSED'
    assert box.snapshot() is None


def test_pause_freezes_sender_not_lagging_planned_goal_and_arm_hold_keeps_waist():
    prior=[.1]*31
    for state in ('PAUSED','INPUT_HOLD'):
        value=packet();value['mode']=state
        assert command_target(value,'test',100,prior)==(prior,state)
    value=packet();value['mode']='ARM_HOLD'
    q,_=command_target(value,'test',100,prior)
    assert q[0] > prior[0] and q[1:]==prior[1:]
