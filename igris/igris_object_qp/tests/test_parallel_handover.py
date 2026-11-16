"""Experimental palm constraint with real FK/Core and injected transport only."""
import numpy as np
import pytest

from igris_object_qp.parallel_handover import (
    ParallelPalmHandover, kinematics, parallel_error, project_parallel_pose,
)
from igris_object_qp.tow3_continuous import send_handover_target
from igris_pyroki._rigid import rotate_vector

BASELINE = [-.7700176239013672, .32559508085250854, -.6383102536201477, -1.9286167621612549,
            .5709036588668823, .06442718952894211, .43633198738098145,
            -.6852719783782959, -.36983323097229004, .5553010702133179, -2.,
            -.5148668885231018, -.02147573046386242, .43104860186576843]


@pytest.fixture(scope='module')
def kin():
    return kinematics()


@pytest.fixture(scope='module')
def aligned(kin):
    q = np.zeros(31)
    q[15:29] = BASELINE
    q[0] = -1.266
    return project_parallel_pose(q, kin)


def test_saved_pose_and_web_keep_original_post_grasp():
    from igris_object_qp.post_grasp_pose import load_post_grasp_pose
    from test_record_motion import POSES as web
    saved = load_post_grasp_pose()
    np.testing.assert_array_equal(saved['positions'], BASELINE)
    np.testing.assert_array_equal(web['post_grasp_positions'], BASELINE)
    assert 'adjustment' not in saved
    assert web['pre_pick_yaw'] == .844 and web['place_yaw'] == -1.266


def test_offline_projection_keeps_height_and_elbows(kin, aligned):
    old = aligned.copy(); old[15:29] = BASELINE
    projected = project_parallel_pose(old, kin)
    np.testing.assert_allclose(projected, aligned, atol=1e-7)
    np.testing.assert_array_equal(projected[[18,25]], old[[18,25]])
    assert np.max(abs(projected[[15,16,17,22,23,24]]-old[[15,16,17,22,23,24]])) <= np.radians(5.)
    def heights(q):
        return np.array([h[6]+rotate_vector(h[:4], [0,0,.125])[2] for h in kin.hand_poses(q)])
    assert np.max(abs(heights(projected)-heights(old))) <= .001+1e-8
    assert parallel_error(kin.hand_poses(projected)) < 1e-6


def test_small_adjustment_cannot_claim_parallel(kin, aligned):
    old = aligned.copy(); old[15:29] = BASELINE
    with pytest.raises(ValueError, match='no feasible'):
        project_parallel_pose(old, kin, maximum_change_rad=np.radians(5.))


@pytest.mark.parametrize('failure', ['nan', 'length', 'bound', 'unaligned'])
def test_bad_transition_rejected_before_command(kin, aligned, failure):
    q = aligned.copy()
    if failure == 'nan': q[20] = np.nan
    elif failure == 'length': q = q[:-1]
    elif failure == 'bound': q[20] = 100.
    else: q[15:29] = BASELINE
    with pytest.raises(ValueError):
        bridge = ParallelPalmHandover(q, None, aligned, kin=kin)
        bridge.enable(aligned)


@pytest.mark.parametrize('delta', [-.25, -.08, .20])
def test_every_issued_sample_parallel_bounded_and_frozen_target(kin, aligned, delta):
    target = aligned.copy(); target[[15,22]] += delta; target[20] -= .04
    bridge = ParallelPalmHandover(aligned, None, aligned, kin=kin)
    bridge.enable(target)
    captured = bridge.entry_target.copy()
    live = target.copy(); live[15] += .05
    trace = [aligned.copy()]
    for _ in range(400):
        q, status = bridge.step(live, fresh=True)
        if status != 'PARALLEL_BLEND':
            assert status == 'TRACKING'
            break
        np.testing.assert_array_equal(bridge.entry_target, captured)
        assert bridge.stream_samples.shape == (2,31)
        for sample in bridge.stream_samples:
            assert parallel_error(kin.hand_poses(sample)) < np.radians(.25)
            bridge.limits.validate(sample)
            np.testing.assert_array_equal(sample[:15], aligned[:15])
            trace.append(sample.copy())
    else:
        pytest.fail('parallel entry did not finish')
    samples = np.array(trace)
    np.testing.assert_allclose(samples[1], aligned, atol=1e-7)
    np.testing.assert_allclose(samples[-1,15:29], captured[15:29], atol=1e-5)
    velocity = np.diff(samples[:,15:29], axis=0)/.01
    assert np.all(abs(velocity) <= bridge.parallel.vmax+1e-8)
    acceleration = np.diff(np.vstack((np.zeros(14), velocity)), axis=0)/.01
    assert np.all(abs(acceleration) <= bridge.parallel.amax+1e-6)
    assert not bridge.parallel_pending
    bridge.pause(); bridge.enable(live)
    assert not bridge.parallel_active  # Ordinary subsequent teleoperation is unchanged.


@pytest.mark.parametrize('interruption', ['missing_at_enable', 'stale', 'invalid', 'pause', 'arm_hold'])
def test_input_hold_and_resume_keep_constraint(kin, aligned, interruption):
    target = aligned.copy(); target[[15,22]] -= .08
    bridge = ParallelPalmHandover(aligned, None, aligned, kin=kin)
    bridge.enable(None if interruption == 'missing_at_enable' else target)
    if interruption != 'missing_at_enable':
        for _ in range(20): bridge.step(target, fresh=True)
    before = bridge.q.copy()
    if interruption == 'pause': bridge.pause()
    if interruption == 'arm_hold': bridge.action('arm_hold_on')
    incoming = target.copy()
    if interruption == 'invalid': incoming[17] = np.nan
    q, status = bridge.step(incoming, fresh=interruption not in ('stale','missing_at_enable'))
    np.testing.assert_array_equal(q, before)
    if interruption == 'pause': bridge.enable(target)
    if interruption == 'arm_hold': bridge.action('arm_hold')
    q, status = bridge.step(target, fresh=True)
    assert status == 'PARALLEL_BLEND'
    assert bridge.parallel_active
    assert parallel_error(kin.hand_poses(q)) < np.radians(.25)


def test_failed_second_sample_discards_entire_batch(kin, aligned, monkeypatch):
    bridge = ParallelPalmHandover(aligned, None, aligned, kin=kin)
    target = aligned.copy(); target[15] -= .05
    bridge.enable(target)
    original = bridge.parallel.step
    calls = []
    def fail(current, goal):
        calls.append(1)
        if len(calls) == 2: raise ValueError('injected QP failure')
        return original(current, goal)
    monkeypatch.setattr(bridge.parallel, 'step', fail)
    with pytest.raises(ValueError, match='injected QP'):
        bridge.step(target, fresh=True)
    np.testing.assert_array_equal(bridge.q, aligned)
    np.testing.assert_array_equal(bridge.parallel.velocity, 0.)
    assert bridge.stream_samples is None


@pytest.mark.parametrize('mode', ['LOW','WALK_LOW'])
def test_existing_core_owner_sends_parallel_samples_from_action(kin, aligned, mode):
    from test_record_motion import context, motion_context
    from test_walk_low_authority import backend
    from test_hoist_session import fixture_backend
    b = backend() if mode == 'WALK_LOW' else fixture_backend()
    b.current['other_writer'] = False
    b.current['joint_q'] = aligned.tolist(); b.current['motor_q'] = aligned.tolist()
    with context(b, mode) as robot:
        with motion_context(robot, mode) as motion:
            start = np.array(motion._current_q)
            bridge = ParallelPalmHandover(start, None, aligned, kin=kin)
            target = start.copy(); target[[15,22]] -= .08
            bridge.enable(target)
            # Loaded feedback differs from the held action; do not rebase to it.
            b.current['joint_q'][17] += .08; b.current['motor_q'][17] += .08
            first = len(b.published); events = b.events.copy()
            for _ in range(30):
                q, status = bridge.step(target, fresh=True)
                assert send_handover_target(motion, bridge, q, allow_waist=True, stopped=lambda:False)
            sent = np.array([row['q'] for row in b.published[first:]])
            np.testing.assert_allclose(sent[0], start, atol=1e-7)
            assert len(sent) >= 60 and b.events == events
            assert max(parallel_error(kin.hand_poses(q)) for q in sent) < np.radians(.25)


@pytest.mark.parametrize('flag,action', [('1','post_grasp_place'),
                                       ('1','pre_pick'),
                                       ('0','post_grasp_place')])
def test_record_button_never_selects_parallel_transition(tmp_path, monkeypatch, flag, action):
    from types import SimpleNamespace
    from igris_object_qp import hoist_session, record_motion, parallel_handover
    from igris_object_qp.simulator_ipc import write_packet
    monkeypatch.setenv('IGRIS_TEST_PARALLEL_HANDOVER', flag)
    monkeypatch.delenv('IGRIS_TEST_TOW_OFFSET', raising=False)
    def make(*args, **kwargs):
        pytest.fail('Original Post Grasp must not enter the parallel transition')
    monkeypatch.setattr(parallel_handover, 'ParallelPalmHandover', make)
    held = np.zeros(31); held[15:29] = BASELINE
    motion = SimpleNamespace(_current_q=held.tolist())
    monkeypatch.setattr(record_motion, 'execute_record_motion', lambda *a, **k: {})
    reports = []
    def report(status, *args):
        reports.append(status)
        if len(reports) == 1:
            write_packet(tmp_path/'record_motion_request.json', dict(id='one', motion=dict(action=action)))
    hoist_session._ready_tow3_trial(motion, [(held[15:29],0.)], tmp_path,
        lambda:reports.count('WAIT_TOW3_ENABLE') == 2, report, clock=lambda:0.,
        skip_ready=True, continuous_tow3=True)
    assert reports.count('WAIT_TOW3_ENABLE') == 2
