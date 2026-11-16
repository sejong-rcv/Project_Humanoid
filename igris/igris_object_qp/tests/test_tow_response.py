"""Response-time and command-bound checks without DDS or physical motion."""
import json
from pathlib import Path

import numpy as np
import pytest

from igris_object_qp.continuous_tracking import ContinuousArmTracker
from igris_object_qp.tow3_continuous import Tow3ContinuousHandover, send_handover_target


def post_grasp():
    q = np.zeros(31)
    q[0] = -1.266
    q[15:29] = json.loads((Path(__file__).parents[1]/'config/post_grasp_pose.json').read_text())['positions']
    return q


@pytest.mark.parametrize('shoulder_interpolation', [True, False])
def test_small_lowering_handover_finishes_without_two_second_wait(shoulder_interpolation):
    held = post_grasp()
    target = held.copy(); target[[15,22]] += .2
    bridge = Tow3ContinuousHandover(held, None, held)
    bridge.enable(target)
    for tick in range(60):
        q, status = bridge.step(target, fresh=True,
            shoulder_interpolation_enabled=shoulder_interpolation)
        if status == 'TRACKING':
            np.testing.assert_allclose(q, target, atol=1e-8)
            return
    pytest.fail('Small lowering handover still blocks live TOW for more than 1.2 seconds')


def test_small_hand_release_tracks_ramp_with_less_than_140_ms_lag():
    held = post_grasp()
    tracker = ContinuousArmTracker(held)
    for tick in range(200):
        target = held.copy(); target[[15,22]] += .1*(tick+1)*.01
        q = tracker.step(target)
    assert np.max((target[[15,22]]-q[[15,22]])/.1) < .14


@pytest.mark.parametrize('mode', ['LOW','WALK_LOW'])
@pytest.mark.parametrize('allow_waist', [False, True])
def test_large_entry_uses_existing_core_and_keeps_sample_velocity_and_acceleration(mode, allow_waist):
    from test_record_motion import context, motion_context
    from test_walk_low_authority import backend
    from test_hoist_session import fixture_backend
    b = backend() if mode == 'WALK_LOW' else fixture_backend()
    b.stop_publishing = lambda: None
    held = post_grasp()
    b.current['other_writer'] = False
    b.current['joint_q'] = held.tolist(); b.current['motor_q'] = held.tolist()
    with context(b, mode) as robot:
        with motion_context(robot, mode) as motion:
            held = np.array(motion._current_q)
            target = held.copy(); target[[18,25]] += 1.4; target[[15,22]] += .2
            bridge = Tow3ContinuousHandover(held, None, held, allow_waist=allow_waist)
            bridge.enable(target)
            before = len(b.published); events = b.events.copy()
            # The held contact command, not deflected feedback, is the origin.
            b.current['joint_q'][17] += .08; b.current['motor_q'][17] += .08
            for tick in range(200):
                q, status = bridge.step(target, fresh=True)
                assert send_handover_target(motion, bridge, q, allow_waist=allow_waist,
                    stopped=lambda:False, observation_context=dict(status=status,input_fresh=True))
                if status == 'TRACKING': break
            else:
                pytest.fail('Large elbow difference still blocks live TOW for more than 4 seconds')
            sent = np.array([p['q'] for p in b.published[before:]])
            np.testing.assert_allclose(sent[0], held, atol=1e-12)
            np.testing.assert_allclose(sent[-1], target, atol=1e-8)
            v = np.diff(np.vstack([held, sent])[:,15:29], axis=0)/.01
            a = np.diff(np.vstack([np.zeros(14),v,np.zeros(14)]), axis=0)/.01
            assert np.all(abs(v) <= bridge.tracker.limits.velocity.ravel()+1e-8)
            assert np.all(abs(a) <= bridge.tracker.limits.velocity.ravel()/bridge.tracker.limits.ramp_seconds+1e-8)
            assert b.events == events
