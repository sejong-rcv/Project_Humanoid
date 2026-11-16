"""Green model combines raw TOW3 arms / DDS LowCmd waist, never control state."""
import copy
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from igris_object_qp.workflow_preview import observed_lowcmd_waist, update_robot_display


@pytest.mark.parametrize('state', ['HOME', 'READY', 'TOW3', 'QP', 'ARM_HOLD', 'PAUSED', 'FAULT'])
def test_operator_green_tracks_raw_sample_independent_of_workflow(state):
    raw = np.linspace(-.6, .8, 31)
    held = np.full(31, .12)
    flow = SimpleNamespace(state=state, q=held.copy())
    # An old receive timestamp must not hide or reset the last observed pose.
    sample = SimpleNamespace(q31=raw.copy(), received_ns=1)
    adapter = SimpleNamespace(to_pyroki=Mock(side_effect=lambda q: np.asarray(q).copy()))
    robot = SimpleNamespace(update_cfg=Mock())
    root = SimpleNamespace(visible=False)

    update_robot_display(robot, root, adapter, flow, sample, operator_panel=True)

    assert root.visible
    expected=raw.copy();expected[:3]=0.
    np.testing.assert_array_equal(adapter.to_pyroki.call_args.args[0], expected)
    np.testing.assert_array_equal(robot.update_cfg.call_args.args[0], expected)
    np.testing.assert_array_equal(flow.q, held)
    np.testing.assert_array_equal(sample.q31, raw)
    assert flow.state == state

    sample.q31 = -raw
    update_robot_display(robot, root, adapter, flow, sample, operator_panel=True)
    np.testing.assert_array_equal(robot.update_cfg.call_args.args[0], -expected)
    np.testing.assert_array_equal(flow.q, held)


def test_operator_hides_green_until_first_tow3_sample():
    robot = SimpleNamespace(update_cfg=Mock())
    adapter = SimpleNamespace(to_pyroki=Mock())
    root = SimpleNamespace(visible=True)
    flow = SimpleNamespace(q=np.zeros(31))
    update_robot_display(robot, root, adapter, flow, None, operator_panel=True)
    assert not root.visible
    adapter.to_pyroki.assert_not_called()
    robot.update_cfg.assert_not_called()


@pytest.mark.parametrize('sample', [None, SimpleNamespace(q31=np.ones(31))])
def test_standalone_qp_preview_still_displays_workflow_output(sample):
    flow = SimpleNamespace(q=np.full(31, .25))
    robot = SimpleNamespace(update_cfg=Mock())
    adapter = SimpleNamespace(to_pyroki=lambda q: np.asarray(q).copy())
    root = SimpleNamespace(visible=False)
    update_robot_display(robot, root, adapter, flow, sample, operator_panel=False)
    assert root.visible
    np.testing.assert_array_equal(robot.update_cfg.call_args.args[0], flow.q)


def lowcmd_packet():
    return dict(at=100., robot=dict(external_lowcmd_age_s=.02,
        command_q=[8.]*31, joint_q=[9.]*31,
        external_lowcmd=dict(q=[.3,-.1,.2]+[0.]*28,
            motor_ids=list(range(31)), kinematic_modes=[1,0,0,1,1])))


def test_waist_uses_received_dds_lowcmd_by_motor_id_not_feedback_or_web_target():
    packet=lowcmd_packet();command=packet['robot']['external_lowcmd']
    command['motor_ids'].reverse();command['q'].reverse()
    original=copy.deepcopy(packet)
    waist,received_at=observed_lowcmd_waist(packet)
    np.testing.assert_array_equal(waist,[.3,-.1,.2])
    assert received_at==pytest.approx(99.98)
    assert packet==original


@pytest.mark.parametrize('packet', [None, {}, {'robot':{}},
    {'robot':{'command_q':[1.]*31, 'joint_q':[2.]*31}}])
def test_missing_lowcmd_does_not_fall_back_to_other_targets(packet):
    assert observed_lowcmd_waist(packet) is None


@pytest.mark.parametrize(('field','value'), [
    ('kinematic_modes',[0,0,0,1,1]), ('kinematic_modes',None),
    ('motor_ids',[0]*31), ('motor_ids',None),
    ('q',[float('nan')]+[0.]*30), ('q',[True]+[0.]*30), ('q',[0.]*3),
])
def test_invalid_or_motor_space_waist_is_not_misrepresented(field,value):
    packet=lowcmd_packet();packet['robot']['external_lowcmd'][field]=value
    assert observed_lowcmd_waist(packet) is None


def test_stale_lowcmd_keeps_original_receipt_time_for_stale_display():
    packet=lowcmd_packet();packet['robot']['external_lowcmd_age_s']=4.
    waist,received_at=observed_lowcmd_waist(packet)
    np.testing.assert_array_equal(waist,[.3,-.1,.2])
    assert received_at==96.


def test_operator_replaces_only_tow3_waist_without_mutating_input_or_command():
    raw=np.linspace(-.6,.8,31);waist=np.array([.3,-.1,.2]);held=np.ones(31)
    sample=SimpleNamespace(q31=raw.copy())
    flow=SimpleNamespace(q=held.copy())
    robot=SimpleNamespace(update_cfg=Mock())
    adapter=SimpleNamespace(to_pyroki=lambda q:q.copy())
    update_robot_display(robot,SimpleNamespace(visible=True),adapter,flow,sample,
                         operator_panel=True,waist_q=waist)
    displayed=robot.update_cfg.call_args.args[0]
    np.testing.assert_array_equal(displayed[:3],waist)
    np.testing.assert_array_equal(displayed[3:],raw[3:])
    np.testing.assert_array_equal(sample.q31,raw)
    np.testing.assert_array_equal(flow.q,held)
    np.testing.assert_array_equal(waist,[.3,-.1,.2])
