"""Relative TOW calibration with injected LOW/WALK_LOW transport only."""
import json
import time
from pathlib import Path

import numpy as np
import pytest
from igris_core import JOINT_POSITION_MIN, JOINT_POSITION_MAX

from igris_object_qp.tow3_offset import Tow3OffsetHandover


@pytest.fixture
def held():
    q = np.zeros(31)
    q[0] = -1.266
    q[1:3] = [.03,-.04]
    q[15:29] = json.loads((Path(__file__).resolve().parents[1]/'config/post_grasp_pose.json').read_text())['positions']
    return q


def make(held, allow_waist=True):
    bridge = Tow3OffsetHandover(held, None, held, allow_waist=allow_waist)
    source = np.zeros(31); source[1:3] = [-.1,.1]
    bridge.enable(source)
    return bridge, source


@pytest.mark.parametrize('allow_waist', [True, False])
def test_enable_keeps_post_grasp_with_arbitrary_stationary_tow(held, allow_waist):
    bridge, source = make(held, allow_waist)
    np.testing.assert_array_equal(bridge.offset[bridge.offset_axes], (held-source)[bridge.offset_axes])
    assert bridge.entry_target is None
    snapshot = source.copy()
    for _ in range(120):
        q, status = bridge.step(source, fresh=True)
        assert status == 'TRACKING' and bridge.stream_samples.shape == (2,31)
        np.testing.assert_allclose(q, held, atol=1e-7)
    np.testing.assert_array_equal(source, snapshot)
    assert bridge.calibration_count == 1


@pytest.mark.parametrize('allow_waist', [True, False])
def test_follows_delta_with_fixed_offset_and_existing_limits(held, allow_waist):
    bridge, source = make(held, allow_waist)
    original_offset = bridge.offset.copy()
    changed = source.copy(); changed[[15,22]] -= .12; changed[20] -= .06
    changed[1:3] += [.03,-.02]; changed[0] = 1.2; changed[3:15] = .4; changed[29:] = .4
    trace = [held.copy()]
    for _ in range(250):
        q, status = bridge.step(changed, fresh=True)
        trace.extend(bridge.stream_samples)
        bridge.limits.validate(q)
    target = held.copy()
    target[bridge.offset_axes] += (changed-source)[bridge.offset_axes]
    np.testing.assert_allclose(q, target, atol=1e-7)
    np.testing.assert_array_equal(bridge.offset, original_offset)
    velocity = np.diff(np.array(trace)[:,15:29], axis=0)/.01
    assert np.all(abs(velocity) <= bridge.tracker.limits.velocity.ravel()+1e-8)
    acceleration = np.diff(np.vstack((np.zeros(14),velocity)), axis=0)/.01
    assert np.all(abs(acceleration) <= bridge.tracker.limits.velocity.ravel()/.25+1e-6)
    assert bridge.calibration_count == 1


@pytest.mark.parametrize('kind', ['stale','nan','short','none','pause','arm_hold','projection'])
def test_recovery_recalibrates_once_without_replaying_operator_motion(held, kind):
    bridge, source = make(held)
    changed = source.copy(); changed[15] -= .1
    for _ in range(30): bridge.step(changed, fresh=True)
    held_now = bridge.q.copy()
    incoming = changed.copy(); fresh = True
    if kind == 'stale': fresh = False
    elif kind == 'nan': incoming[17] = np.nan
    elif kind == 'short': incoming = incoming[:14]
    elif kind == 'none': incoming = None
    elif kind == 'pause': bridge.pause()
    elif kind == 'arm_hold': bridge.action('arm_hold_on')
    else: bridge.acknowledge(held_now)
    q, _ = bridge.step(incoming, fresh=fresh)
    np.testing.assert_allclose(q, held_now, atol=1e-7)
    latest = source.copy(); latest[15:29] = .1; latest[1:3] = [.06,-.07]
    if kind == 'pause': bridge.enable(latest)
    if kind == 'arm_hold': bridge.action('tow3_reconnect')
    # A projection normally stops the sender. Re-enable models a new attachment operation.
    if kind == 'projection': bridge.enable(latest)
    q, status = bridge.step(latest, fresh=True)
    assert status == 'TRACKING'
    np.testing.assert_allclose(q, held_now, atol=1e-7)
    count = bridge.calibration_count
    for _ in range(10): bridge.step(latest, fresh=True)
    assert bridge.calibration_count == count


@pytest.mark.parametrize('source', [None, [0.]*14, [float('nan')]*31, ['bad']*31])
def test_missing_enable_input_waits_for_fresh_valid_sample(held, source):
    bridge = Tow3OffsetHandover(held, None, held)
    bridge.enable(source)
    assert bridge.offset is None and bridge.calibration_count == 0
    q, status = bridge.step(source, fresh=source is not None)
    assert status in ('INPUT_HOLD','INPUT_REJECTED')
    np.testing.assert_array_equal(q, held)
    q, status = bridge.step(np.zeros(31), fresh=True)
    assert status == 'TRACKING' and bridge.calibration_count == 1
    np.testing.assert_allclose(q, held, atol=1e-7)


def test_calibration_precedes_limit_conditioning_and_preserves_yaw_control(held):
    bridge = Tow3OffsetHandover(held, None, held)
    source = np.full(31, 3.)
    bridge.enable(source)
    q, status = bridge.step(source, fresh=True)
    np.testing.assert_allclose(q, held, atol=1e-7)
    next_input = source.copy(); next_input[15] -= .05; next_input[1:3] += .05
    for _ in range(150):
        q, _ = bridge.step(next_input, fresh=True, waist_axis=.5)
        bridge.limits.validate(q)
        assert np.all(q[1:3] >= np.asarray(JOINT_POSITION_MIN)[1:3])
        assert np.all(q[1:3] <= np.asarray(JOINT_POSITION_MAX)[1:3])
    assert q[0] > held[0]
    assert q[15] == pytest.approx(held[15]-.05, abs=1e-7)


def test_limits_still_project_offset_targets_and_do_not_adapt_offset(held):
    bridge, source = make(held)
    offset = bridge.offset.copy()
    source[20:22] = .2
    for _ in range(150):
        q, _ = bridge.step(source, fresh=True)
        bridge.limits.validate(q)
    assert bridge.input_event['kind'] == 'projected'
    np.testing.assert_array_equal(bridge.offset, offset)


def test_invalid_offset_sample_keeps_strict_rejection_and_discards_batch(held, monkeypatch):
    bridge, source = make(held)
    source[19] = .1
    original = bridge.tracker.step
    calls = []
    def invalid_second_sample(*args, **kwargs):
        q = original(*args, **kwargs)
        calls.append(q.copy())
        if len(calls) == 2:
            q[19] = JOINT_POSITION_MAX[19]+.1
        return q
    monkeypatch.setattr(bridge.tracker, 'step', invalid_second_sample)
    before = bridge.q.copy()
    with pytest.raises(ValueError, match='scalar position limit'):
        bridge.step(source, fresh=True)
    assert len(calls) == 2
    np.testing.assert_array_equal(bridge.q, before)
    assert bridge.stream_samples is None


@pytest.mark.parametrize('mode', ['LOW','WALK_LOW'])
def test_record_post_grasp_auto_enable_uses_action_offset_through_core(tmp_path, monkeypatch, mode):
    from igris_object_qp.hoist_session import ready_tow3_trial
    from igris_object_qp.simulator_ipc import write_packet
    from test_record_motion import context, motion_context, command, POSES
    from test_walk_low_authority import backend
    from test_hoist_session import fixture_backend
    monkeypatch.setenv('IGRIS_TEST_TOW_OFFSET', '1')
    monkeypatch.setenv('IGRIS_TEST_PARALLEL_HANDOVER', '1')  # Legacy flag must not realign the original pose.
    b = backend() if mode == 'WALK_LOW' else fixture_backend()
    b.current['other_writer'] = False
    q = [0.]*31; q[15:29] = POSES['home_positions']; q[0] = .844
    b.current['joint_q'] = q.copy(); b.current['motor_q'] = q.copy()
    request, heartbeat = command(tmp_path, b)
    completed = [None]; enabled = [None]; first = [None]
    source = np.zeros(31); times = []
    original_publish = b.publish
    def publish(frame):
        original_publish(frame); times.append(b.clock())
        b.current['joint_q'] = list(frame['q']); b.current['motor_q'] = list(frame['q'])
        b.current['joint_q'][17] = b.current['motor_q'][17] = -.4  # Box prevents measured arrival.
        if enabled[0] is not None and b.clock()-enabled[0] >= .8:
            source[[15,22]] = -.1
        heartbeat()
        write_packet(tmp_path/'tow3_input.json', dict(q=source.tolist(), received_ns=time.monotonic_ns()))
    b.publish = publish
    with context(b, mode) as robot:
        with motion_context(robot, mode) as motion:
            request['at'] = b.clock(); heartbeat(); events = b.events.copy()
            def report(status, *args):
                if status == 'WAIT_TOW3_ENABLE':
                    if not (tmp_path/'record_motion_request.json').exists():
                        write_packet(tmp_path/'record_motion_request.json', request)
                    elif completed[0] is None:
                        completed[0] = b.clock()
            def stopped():
                if completed[0] is not None and enabled[0] is None and b.clock()-completed[0] >= .2:
                    enabled[0] = b.clock(); first[0] = len(b.published)
                    write_packet(tmp_path/'tow3_control.json',dict(enabled=True))
                    write_packet(tmp_path/'actions.json',dict(events=[dict(id=1,
                        action='tow3_reconnect',stamp=time.monotonic_ns())]))
                return enabled[0] is not None and b.clock()-enabled[0] >= 3.
            result = ready_tow3_trial(motion, [(q[15:29],0.)], tmp_path, stopped, report,
                clock=b.clock, skip_ready=True, continuous_tow3=True)
            assert result == 'CANCELLED' and b.events == events
    sent = np.array([p['q'] for p in b.published[first[0]:]])
    elapsed = np.array(times[first[0]:])-enabled[0]
    post = np.array(POSES['post_grasp_positions'])
    np.testing.assert_allclose(sent[elapsed < .8,15:29], np.tile(post, ((elapsed < .8).sum(),1)), atol=1e-7)
    expected = post.copy(); expected[[0,7]] -= .1
    np.testing.assert_allclose(sent[-1,15:29], expected, atol=2e-6)
    assert np.all(sent[:,0] == pytest.approx(-1.266))
    origin = json.loads((tmp_path/'tow3_enable_origin.jsonl').read_text().splitlines()[0])
    assert origin['entry_target_q'] is None
    assert origin['offset_calibration']['reference'] == 'last_applied_command'
    assert origin['measured_joint_q'][17] == -.4
    np.testing.assert_allclose(origin['offset_calibration']['offset_q'][15:29], post)
    rows = (tmp_path/'tow3_offset_calibration.jsonl').read_text().splitlines()
    assert len(rows) == 1
    assert not (tmp_path/'parallel_handover.jsonl').exists()
    assert .2 <= enabled[0]-completed[0] < .23
