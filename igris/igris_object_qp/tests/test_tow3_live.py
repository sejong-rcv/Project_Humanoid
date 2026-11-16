"""Latest-input entry from the held command, without DDS or physical motion."""
import numpy as np
import pytest

from igris_object_qp.tow3_live import Tow3LiveHandover, RECORD_ENTRY_PEAK_VELOCITY
from igris_object_qp.tow3_continuous import send_handover_target
from test_tow_response import post_grasp


def test_record_handover_reacts_to_reversal_before_initial_pose_is_reached():
    held = post_grasp()
    source = held.copy(); source[17] += np.deg2rad(30); source[1] += .1
    bridge = Tow3LiveHandover(held, None, held, record_handover=True)
    bridge.enable(source)
    samples = [held.copy()]
    for tick in range(25):
        if tick == 10:
            source[17] = held[17]-.2; source[1] = held[1]-.08
        bridge.step(source, fresh=True)
        samples.extend(bridge.stream_samples)
    assert bridge.record_handover_pending
    assert samples[-1][17] < samples[-2][17], 'Arm is still following the old entry pose'
    assert samples[-1][1] < samples[-2][1], 'Waist is still following the old entry pose'
    velocity = np.diff(np.asarray(samples), axis=0)/.01
    assert np.max(np.abs(velocity[:,17])) <= RECORD_ENTRY_PEAK_VELOCITY+1e-9
    for _ in range(35):
        bridge.step(source, fresh=True)
        samples.extend(bridge.stream_samples)
    assert np.min(np.asarray(samples)[:,17]) >= source[17]-1e-3
    assert np.min(np.asarray(samples)[:,1]) >= source[1]-1e-3


@pytest.mark.parametrize('allow_waist', [False, True])
@pytest.mark.parametrize('mode', ['LOW', 'WALK_LOW'])
@pytest.mark.parametrize('entry_seconds', [1.2, 1.8])
def test_record_handover_keeps_moving_through_live_tracking_boundary(allow_waist, mode, entry_seconds):
    from test_record_motion import context, motion_context
    from test_walk_low_authority import backend
    from test_hoist_session import fixture_backend
    b = backend() if mode == 'WALK_LOW' else fixture_backend()
    b.stop_publishing = lambda: None
    b.current['other_writer'] = False
    with context(b, mode) as robot:
        with motion_context(robot, mode) as motion:
            held = np.asarray(motion._current_q)
            initial = held.copy(); initial[17] += np.deg2rad(30); initial[1] += .08
            bridge = Tow3LiveHandover(held, None, held, record_handover=True, allow_waist=allow_waist,
                                     record_entry_seconds=entry_seconds)
            bridge.enable(initial)
            samples = [held.copy()]
            entry_ticks = round(entry_seconds/.02)
            for tick in range(entry_ticks+20):
                source = initial.copy(); source[17] += .002*tick; source[1] += .0005*tick
                q, status = bridge.step(source, fresh=True)
                assert send_handover_target(motion, bridge, q, allow_waist=allow_waist, stopped=lambda:False)
                np.testing.assert_allclose(motion._current_q, q)
                samples.extend(bridge.stream_samples)
                if tick == entry_ticks-1: assert not bridge.record_handover_pending
                if tick >= entry_ticks:
                    assert status == 'TRACKING' and bridge.handover_velocity_limit is None
    velocity = np.diff(np.asarray(samples), axis=0)/.01
    # The last 100 ms of entry and first 100 ms of tracking must not stop.
    boundary = velocity[2*entry_ticks-10:2*entry_ticks+10]
    assert np.min(boundary[:,17]) > .05
    assert np.max(np.abs(np.diff(boundary[:,17])/.01)) <= .6/.25+1e-9
    if allow_waist:
        assert np.min(boundary[:,1].reshape(-1,2).mean(axis=1)) > .01
    else:
        np.testing.assert_array_equal(np.asarray(samples)[:,1], held[1])


@pytest.mark.parametrize('mode', ['LOW', 'WALK_LOW'])
@pytest.mark.parametrize('entry_seconds, degrees, duration', [
    (1.2, 15, .86), (1.2, 30, 1.2), (1.2, 60, 2.4),
    (1.8, 15, 1.28), (1.8, 30, 1.8), (1.8, 60, 3.6)])
def test_record_handover_blends_on_time_and_converges_through_core(mode, entry_seconds, degrees, duration):
    from test_record_motion import context, motion_context
    from test_walk_low_authority import backend
    from test_hoist_session import fixture_backend
    b = backend() if mode == 'WALK_LOW' else fixture_backend()
    b.stop_publishing = lambda: None
    b.current['other_writer'] = False
    with context(b, mode) as robot:
        with motion_context(robot, mode) as motion:
            held = np.asarray(motion._current_q)
            source = held.copy(); source[[15,19,22,26]] += np.deg2rad(degrees)
            source[[18,25]] -= .2; source[1:3] = [.15, -.1]
            bridge = Tow3LiveHandover(held, None, held, record_handover=True,
                                     record_entry_seconds=entry_seconds)
            _, expected = bridge._condition_target(source)
            expected[1:3] = source[1:3]
            bridge.enable(source)
            samples = [held.copy()]
            started = b.clock()
            ticks = round(duration/.02)
            for tick in range(ticks):
                q, status = bridge.step(source, fresh=True)
                assert status == 'BLENDING'
                assert send_handover_target(motion, bridge, q, allow_waist=True, stopped=lambda:False)
                samples.extend(bridge.stream_samples)
                if tick < ticks-1:
                    assert bridge.record_handover_pending
            assert bridge.waist_alignment_pending['commanded_waist_roll_pitch_rad'] == held[1:3].tolist()
            assert b.clock()-started == pytest.approx(duration)
            assert not bridge.record_handover_pending
            axes = [1,2,*range(15,29)]
            assert bridge.record_entry_origin is None
            velocity = np.diff(np.asarray(samples)[:,axes], axis=0)/.01
            acceleration = np.diff(np.vstack([np.zeros(len(axes)), velocity]), axis=0)/.01
            peak_velocity = 1.875*np.deg2rad(30)/entry_seconds
            limits = np.r_[np.full(2, peak_velocity),
                           np.minimum(bridge.tracker.limits.velocity.ravel(), peak_velocity)]
            assert np.all(np.abs(velocity) <= limits+1e-9)
            assert np.all(np.abs(acceleration) <= limits/.25+1e-9)
            # Filtering continues toward the live goal without snapping or resetting at the timer.
            for _ in range(50):
                q, status = bridge.step(source, fresh=True)
                assert status == 'TRACKING'
                assert send_handover_target(motion, bridge, q, allow_waist=True, stopped=lambda:False)
            np.testing.assert_allclose(motion._current_q, expected, atol=1e-4)
            source[15] -= .2
            q, status = bridge.step(source, fresh=True)
            assert status == 'TRACKING' and bridge.handover_velocity_limit is None
            assert send_handover_target(motion, bridge, q, allow_waist=True, stopped=lambda:False)


@pytest.mark.parametrize('interruption', [None, 'stale', 'pause', 'projection'])
def test_record_handover_caps_each_sample_until_aligned_then_restores_tracking(interruption):
    held = post_grasp()
    source = held.copy(); source[[15,22]] += .8; source[1:3] = [.1, -.1]
    bridge = Tow3LiveHandover(held, None, held, record_handover=True)
    bridge.enable(source)
    previous = held.copy()
    axes = [0,1,2,*range(15,29)]
    arm_velocities = [np.zeros(14)]
    for tick in range(500):
        if tick == 50 and interruption:
            if interruption == 'stale':
                q, status = bridge.step(source, fresh=False)
                assert status == 'INPUT_HOLD'
            elif interruption == 'pause':
                bridge.pause()
                q, status = bridge.step(source, fresh=True)
                assert status == 'PAUSED'
                bridge.enable(source)
            else:
                bridge.acknowledge(previous)
                q = bridge.q
            np.testing.assert_array_equal(q, previous)
            assert bridge.record_handover_pending
        q, status = bridge.step(source, fresh=True, shoulder_interpolation_enabled=False)
        assert status == 'BLENDING'
        for sample in bridge.stream_samples:
            velocity = (sample-previous)/.01
            assert np.max(np.abs(velocity[axes])) <= RECORD_ENTRY_PEAK_VELOCITY+1e-9
            arm_velocities.append(velocity[15:29])
            previous = sample.copy()
        if tick == 40:
            assert bridge.record_handover_pending, 'Distant goal released after old 0.8s timer'
        if not bridge.record_handover_pending:
            break
    else:
        pytest.fail('Stationary goal never completed handover')
    if interruption is None:
        limits = np.minimum(bridge.tracker.limits.velocity.ravel(), RECORD_ENTRY_PEAK_VELOCITY)
        assert np.all(np.abs(np.diff(arm_velocities, axis=0)/.01) <= limits/.25+1e-8)
    np.testing.assert_allclose(q[axes[1:]], source[axes[1:]], atol=.02)
    source[[15,22]] += .4
    velocities = []
    for _ in range(50):
        bridge.step(source, fresh=True)
        for sample in bridge.stream_samples:
            velocities.append((sample[15]-previous[15])/.01)
            previous = sample.copy()
    assert max(velocities) > .2
    assert bridge.handover_velocity_limit is None


def test_record_handover_sends_scoped_core_limits():
    held = post_grasp()
    source = held.copy(); source[15] += .5
    bridge = Tow3LiveHandover(held, None, held, record_handover=True)
    bridge.enable(source)
    q, _ = bridge.step(source, fresh=True)
    class Motion:
        def servo(self, targets, **kwargs):
            assert len(kwargs['velocity_limits']) == 17
            assert set(kwargs['velocity_limits'].values()) == {.6, .8, RECORD_ENTRY_PEAK_VELOCITY}
    assert send_handover_target(Motion(), bridge, q, allow_waist=True, stopped=lambda:False)


def test_record_handover_projection_of_final_batch_requires_realignment():
    held = post_grasp()
    source = held.copy(); source[17] += np.deg2rad(30)
    bridge = Tow3LiveHandover(held, None, held, record_handover=True)
    bridge.enable(source)
    for _ in range(59): bridge.step(source, fresh=True)
    applied = bridge.q.copy(); applied[17] -= .03
    q, _ = bridge.step(source, fresh=True)
    assert not bridge.record_handover_pending
    class Motion:
        def servo(self, *args, **kwargs):
            return dict(boundary_projected=True, applied_target_q=applied)
    assert send_handover_target(Motion(), bridge, q, allow_waist=True, stopped=lambda:False)
    assert bridge.record_handover_pending and bridge.entry_target is None
    np.testing.assert_array_equal(bridge.q, applied)
    q, status = bridge.step(source, fresh=True)
    assert status == 'BLENDING' and bridge.record_handover_pending
    assert applied[17] < q[17] < source[17]


@pytest.mark.parametrize('record_handover', [False, True])
@pytest.mark.parametrize('shoulder_interpolation', [False, True])
def test_changed_goal_is_used_on_first_entry_tick(shoulder_interpolation, record_handover):
    held = post_grasp()
    captured = held.copy(); captured[17] += .3
    live = held.copy(); live[17] -= .2; live[1] = .05
    bridge = Tow3LiveHandover(held, None, held, record_handover=record_handover)
    bridge.enable(captured)
    q, _ = bridge.step(live, fresh=True,
        shoulder_interpolation_enabled=shoulder_interpolation)
    assert q[17] < held[17], 'Entry is still moving toward the old enable-time goal'
    assert q[1] > held[1], 'Waist is still using the old enable-time goal'


@pytest.mark.parametrize('shoulder_interpolation', [False, True])
def test_changed_goal_during_entry_is_braked_and_reversed_without_reset(shoulder_interpolation):
    held = post_grasp()
    source = held.copy(); source[[15,22]] += .3
    bridge = Tow3LiveHandover(held, None, held)
    bridge.enable(source)
    sent = [held]
    for tick in range(40):
        if tick == 10:
            source[[15,22]] = held[[15,22]]-.2
        bridge.step(source, fresh=True,
            shoulder_interpolation_enabled=shoulder_interpolation)
        sent.extend(bridge.stream_samples)
    sent = np.asarray(sent)
    velocity = np.diff(sent[:,15:29], axis=0)/.01
    acceleration = np.diff(np.vstack([np.zeros(14),velocity]), axis=0)/.01
    assert velocity[40,0] < 0., 'Still following the old target 0.2s after reversal'
    assert sent[-1,15] < held[15]
    assert np.all(abs(velocity) <= bridge.tracker.limits.velocity.ravel()+1e-9)
    assert np.all(abs(acceleration) <= bridge.tracker.limits.velocity.ravel()/.25+1e-9)


@pytest.mark.parametrize('mode', ['LOW', 'WALK_LOW'])
@pytest.mark.parametrize('allow_waist', [False, True])
def test_live_entry_core_starts_from_command_and_discards_interrupted_batch(mode, allow_waist):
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
            held = np.asarray(motion._current_q)
            captured = held.copy(); captured[17] += .3
            live = held.copy(); live[17] -= .2
            bridge = Tow3LiveHandover(held, None, held, allow_waist=allow_waist)
            bridge.enable(captured)
            b.current['joint_q'][17] += .08; b.current['motor_q'][17] += .08
            before = len(b.published); events = b.events.copy()
            q, status = bridge.step(live, fresh=True, shoulder_interpolation_enabled=False)
            assert send_handover_target(motion, bridge, q, allow_waist=allow_waist,
                stopped=lambda:False, observation_context=dict(status=status,input_fresh=True))
            sent = np.array([p['q'] for p in b.published[before:]])
            assert len(sent) == 2 and sent[0,17] < held[17]
            assert abs(sent[0,17]-held[17]) <= bridge.tracker.limits.shoulder/.25*.01**2+1e-12
            np.testing.assert_array_equal(sent[:,:15], np.tile(held[:15],(2,1)))
            assert b.events == events
            count = len(b.published)
            assert not send_handover_target(motion, bridge, q, allow_waist=allow_waist,
                stopped=lambda:True)
            assert len(b.published) == count


@pytest.mark.parametrize('interruption', ['gap', 'missing', 'invalid', 'pause', 'hold', 'ready', 'qp', 'projection'])
def test_live_entry_preserves_interruption_and_restarts_from_held_command(interruption):
    from test_phased_tracking import QP
    held = post_grasp()
    source = held.copy(); source[17] += .3
    bridge = Tow3LiveHandover(held, QP(), held)
    bridge.enable(source)
    for _ in range(5): bridge.step(source, fresh=True)
    held = bridge.q.copy()
    fresh = interruption != 'gap'
    if interruption == 'missing': source = None
    elif interruption == 'invalid': source[17] = np.nan
    elif interruption == 'projection': bridge.acknowledge(held)
    elif interruption in ('pause', 'hold', 'ready', 'qp'):
        bridge.action({'pause':'pause', 'hold':'arm_hold', 'ready':'ready', 'qp':'qp'}[interruption])
    q, status = bridge.step(source, fresh=fresh)
    assert bridge.live_entry_elapsed is None and bridge.entry_target is None
    if interruption in ('gap', 'missing', 'invalid', 'pause', 'hold'):
        np.testing.assert_array_equal(q, held)
        assert bridge.stream_samples is None
    source = bridge.q.copy(); source[17] -= .2
    bridge.action('tow3_reconnect'); bridge.enable(source)
    before = bridge.q.copy()
    q, _ = bridge.step(source, fresh=True)
    assert q[17] < before[17]
    assert abs(q[17]-before[17]) <= 3*bridge.tracker.limits.shoulder/.25*.01**2+1e-12


def test_core_projection_discards_live_entry_tail_and_reanchors_to_applied_command():
    held = post_grasp()
    source = held.copy(); source[17] += .3
    bridge = Tow3LiveHandover(held, None, held)
    bridge.enable(source)
    q, _ = bridge.step(source, fresh=True)
    applied = held.copy(); applied[17] += .0001
    class Motion:
        calls = 0
        def servo(self, *args, **kwargs):
            self.calls += 1
            return dict(boundary_projected=True, applied_target_q=applied)
    motion = Motion()
    assert send_handover_target(motion, bridge, q, allow_waist=True, stopped=lambda:False)
    assert motion.calls == 2 and bridge.reanchor
    assert bridge.live_entry_elapsed is None and bridge.stream_samples is None
    np.testing.assert_array_equal(bridge.q, applied)
    np.testing.assert_array_equal(bridge.tracker.q, applied)


def test_shoulder_option_is_restored_after_live_entry_without_restarting_tracker():
    held = post_grasp()
    source = held.copy(); source[[15,22]] += 1.
    on = Tow3LiveHandover(held, None, held)
    off = Tow3LiveHandover(held, None, held)
    on.enable(source); off.enable(source)
    for _ in range(40):
        on.step(source, fresh=True)
        off.step(source, fresh=True, shoulder_interpolation_enabled=False)
        np.testing.assert_array_equal(off.stream_samples, on.stream_samples)
    assert off.live_entry_elapsed is None
    before = off.q.copy()
    source[[15,22]] = before[[15,22]]-.1
    on.step(source, fresh=True)
    off.step(source, fresh=True, shoulder_interpolation_enabled=False)
    assert off.q[15] < before[15] < on.q[15]


@pytest.mark.parametrize('action', ['qp', 'ready', 'arm_hold'])
def test_enable_during_other_modes_retains_legacy_path(action):
    from igris_object_qp.tow3_continuous import Tow3ContinuousHandover
    from test_phased_tracking import QP
    held = post_grasp()
    ready = held.copy(); ready[15] += .2
    source = held.copy(); source[17] += .3
    old = Tow3ContinuousHandover(held, QP(), ready)
    new = Tow3LiveHandover(held, QP(), ready)
    for bridge in (old, new):
        bridge.enable(source)
        bridge.action(action)
        bridge.pause(); bridge.enable(source)
    for _ in range(10):
        expected, expected_status = old.step(source, fresh=True)
        actual, status = new.step(source, fresh=True)
        assert status == expected_status
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('allow_waist', [False, True])
def test_record_handover_finishes_blending_despite_moving_live_target(allow_waist):
    held = post_grasp()
    initial = held.copy(); initial[[15,22]] += .4; initial[1:3] = [.1, -.1]
    bridge = Tow3LiveHandover(held, None, held, record_handover=True, allow_waist=allow_waist)
    bridge.enable(initial)
    previous = held.copy()
    axes = [*range(15,29), *([1,2] if allow_waist else [])]
    for tick in range(150):
        source = initial.copy()
        source[[15,22]] += .005*tick
        source[1:3] += [.0005*tick, -.0005*tick]
        bridge.step(source, fresh=True)
        for sample in bridge.stream_samples:
            assert np.max(np.abs(sample[axes]-previous[axes])) <= RECORD_ENTRY_PEAK_VELOCITY*.01+1e-9
            previous = sample.copy()
        if not bridge.record_handover_pending:
            break
    else:
        pytest.fail('Moving live target prevented handover blending from completing')
    assert bridge.q[15] > initial[15]+.05
    assert np.max(np.abs(source[axes]-bridge.q[axes])) > .1
    if allow_waist:
        np.testing.assert_allclose(bridge.waist_diagnostics['input_delta_rate_rad_s'][1:], [.025, -.025])
    _, status = bridge.step(source, fresh=True)
    assert status == 'TRACKING'
    assert bridge.handover_velocity_limit is None
    assert bridge.tracker.handover_velocity_limit is None
    for _ in range(20):
        source[[15,22]] += .005
        bridge.step(source, fresh=True)
    assert np.max(np.abs(bridge.tracker.velocity)) > .2


def test_record_handover_restores_shoulder_option_on_tick_after_short_alignment():
    held = post_grasp()
    bridge = Tow3LiveHandover(held, None, held, record_handover=True)
    bridge.enable(held)
    bridge.step(held, fresh=True, shoulder_interpolation_enabled=False)
    assert not bridge.record_handover_pending
    source = held.copy(); source[15] += .4
    _, status = bridge.step(source, fresh=True, shoulder_interpolation_enabled=False)
    assert status == 'TRACKING'
    assert bridge.live_entry_elapsed is None
    assert bridge.tracker.velocity[0] > .2


@pytest.mark.parametrize('interruption', ['stale', 'missing', 'invalid', 'pause', 'projection',
                                        'arm_hold', 'ready', 'qp'])
def test_record_handover_validates_live_input_and_recaptures_after_interruption(interruption):
    from test_phased_tracking import QP
    held = post_grasp()
    source = held.copy(); source[17] += .4
    bridge = Tow3LiveHandover(held, QP(), held, record_handover=True)
    bridge.enable(source)
    for _ in range(5):
        bridge.step(source, fresh=True)
    held = bridge.q.copy()
    if interruption == 'projection':
        bridge.acknowledge(held)
    elif interruption in ('arm_hold', 'ready', 'qp'):
        bridge.action(interruption)
        bridge.step(source, fresh=True)
        assert bridge.entry_target is None and bridge.record_entry_origin is None
        bridge.action('tow3_reconnect')
        held = bridge.q.copy()
    else:
        if interruption == 'pause': bridge.pause()
        elif interruption == 'missing': source = None
        elif interruption == 'invalid': source[17] = np.nan
        q, status = bridge.step(source, fresh=interruption != 'stale')
        assert status == ('INPUT_REJECTED' if interruption == 'invalid' else
                          'PAUSED' if interruption == 'pause' else 'INPUT_HOLD')
        np.testing.assert_array_equal(q, held)
        assert bridge.stream_samples is None
    assert bridge.record_handover_pending
    source = held.copy(); source[17] -= .2
    if interruption == 'pause': bridge.enable(source)
    q, _ = bridge.step(source, fresh=True)
    assert q[17] < held[17], 'Resumed handover still follows the old captured goal'
    assert abs(q[17]-held[17]) <= 3*2.1*.01**2+1e-12
