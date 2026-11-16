import pytest

from igris_core import Robot
from test_robot import FakeBackend, state


@pytest.mark.parametrize('gap', [.068625, .099, .101])
def test_sender_gap_100ms(gap):
    backend = FakeBackend(state(mode='STOP'))
    with Robot(backend=backend, minimum_motion_duration_s=.1) as robot:
        robot.prepare(mode='low')
        with robot.motion(owned_joints=['arms']) as motion:
            motion.move_by({'left_shoulder_pitch': 0.0}, duration=.2)
            backend.now += gap
            if gap > .1:
                with pytest.raises(RuntimeError, match='sender gap exceeded 100 ms'):
                    motion.move_by({'left_shoulder_pitch': 0.0}, duration=.2)
            else:
                motion.move_by({'left_shoulder_pitch': 0.0}, duration=.2)


def test_gap_inside_segment_reports_wait_delay():
    class DelayedBackend(FakeBackend):
        def sleep_until(self, deadline):
            self.now = deadline + (.150017 if len(self.published) == 1 else 0.)

    backend = DelayedBackend(state(mode='STOP'))
    with Robot(backend=backend, minimum_motion_duration_s=.01) as robot:
        robot.prepare(mode='low')
        with robot.motion(owned_joints=['arms']) as motion:
            with pytest.raises(RuntimeError) as error:
                motion.servo({'left_shoulder_pitch': 0.}, duration=.02)
            message = str(error.value)
            assert 'gap=160.017 ms segment=1 step=1/2' in message
            assert 'before_wait_ms=0.000' in message
            assert 'wait_ms=160.017' in message
            assert 'deadline_late_ms=150.017' in message
            assert len(backend.published) == 1


def test_gap_between_segments_reports_pre_wait_delay():
    backend = FakeBackend(state(mode='STOP'))
    with Robot(backend=backend, minimum_motion_duration_s=.01) as robot:
        robot.prepare(mode='low')
        with robot.motion(owned_joints=['arms']) as motion:
            motion.servo({'left_shoulder_pitch': 0.}, duration=.02)
            backend.now += .16
            with pytest.raises(RuntimeError) as error:
                motion.servo({'left_shoulder_pitch': 0.}, duration=.02)
            assert 'step=0/2' in str(error.value)
            assert 'before_wait_ms=160.000' in str(error.value)
            assert 'wait_ms=0.000' in str(error.value)


@pytest.mark.parametrize('stale', [False, True])
def test_disabled_gap_gate_records_169ms_but_preserves_freshness(stale):
    class DelayedBackend(FakeBackend):
        def sleep_until(self, deadline):
            if len(self.published) == 1:
                self.now += .169091
            else:
                self.now = max(self.now, deadline)

    backend = DelayedBackend(state(mode='STOP'))
    with Robot(backend=backend, minimum_motion_duration_s=.01) as robot:
        robot.prepare(mode='low')
        with robot.motion(owned_joints=['arms'], sender_gap_gate=False) as motion:
            if stale:
                backend.stale_after = 1
                with pytest.raises(RuntimeError, match='fresh telemetry required'):
                    motion.servo({'left_shoulder_pitch': 0.}, duration=.02)
                assert len(backend.published) == 1
            else:
                motion.servo({'left_shoulder_pitch': 0.}, duration=.02)
                assert len(backend.published) == 3
                delayed = motion.trace[1]
                assert delayed['sender_gap_s'] == pytest.approx(.169091)
                assert delayed['sender_wait_s'] == pytest.approx(.169091)
                assert delayed['sender_gap_exceeded']
                assert delayed['sender_gap_gate'] is False
                assert backend.holds == 0


def test_sender_gap_gate_requires_boolean():
    backend = FakeBackend(state(mode='STOP'))
    with Robot(backend=backend) as robot:
        robot.prepare(mode='low')
        with pytest.raises(TypeError, match='sender_gap_gate must be bool'):
            robot.motion(sender_gap_gate='false')
