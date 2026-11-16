import pytest
from igris_object_qp.hoist_hold import HoistLegHold, MODES, LEG_KP, LEG_KD


def test_leg_latch_preserves_waist_and_upper_body():
    state = dict(fresh=True, motor_q=[i*.01 for i in range(31)])
    hold = HoistLegHold.capture(state)
    frame = {k:[.7]*31 for k in ('q','dq','tau','kp','kd')}
    frame['kinematic_modes'] = list(MODES)
    state['motor_q'] = [9.]*31
    out = hold.compose(frame)
    assert out['q'][3:15] == [i*.01 for i in range(3,15)]
    assert out['kp'][3:15] == list(LEG_KP)
    assert out['kd'][3:15] == list(LEG_KD)
    assert out['dq'][3:15] == out['tau'][3:15] == [0.]*12
    for k in ('q','dq','tau','kp','kd'):
        assert out[k][:3] == frame[k][:3]
        assert out[k][15:] == frame[k][15:]
    assert frame['q'] == [.7]*31
    assert hold.compose(frame) == out


def test_capture_requires_fresh_finite_motor_feedback():
    for state in ({}, dict(fresh=False,motor_q=[0.]*31),
                  dict(fresh=True,motor_q=[float('nan')]*31)):
        with pytest.raises(ValueError): HoistLegHold.capture(state)
