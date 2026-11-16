import copy
import importlib.util
from pathlib import Path

import igris_core
import pytest

from igris_object_qp.hoist_authority import ArmHoldHoistRobot
from igris_object_qp.hoist_hold import hoist_motion, MODES

spec = importlib.util.spec_from_file_location('hoist_safety_fixture',
    Path(igris_core.__file__).resolve().parents[1] / 'tests/test_robot.py')
fixture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixture)


class Backend(fixture.FakeBackend):
    def detach_overlay(self):
        self.events.append('detach_overlay')


@pytest.mark.parametrize('fault', ['target', 'stale', 'mode', 'estop', 'publisher', 'none'])
def test_fault_scope_and_cleanup(fault):
    b = Backend(fixture.state(mode='STOP', kinematic_modes=list(MODES)))
    reports, held, stop = [], [], [False]
    def sleep(_):
        held.append(copy.deepcopy(b.published[-1]))
        if len(held) == 3: stop[0] = True
    profile = Path(__file__).resolve().parents[1] / 'config/ig17.hoist_object_qp.toml'
    with ArmHoldHoistRobot(config=profile, backend=b, stopped=lambda: stop[0],
            report=lambda *r: reports.append(r), sleep=sleep) as robot:
        robot.prepare(mode='low')
        def run():
            with hoist_motion(robot) as motion:
                motion.servo({'l_shoulder_pitch': .01}, duration=3.)
                last = copy.deepcopy(b.published[-1])
                if fault == 'stale': b.current['fresh'] = False
                if fault == 'mode': b.current['mode'] = 'STOP'
                if fault == 'estop': b.current['estop'] = True
                if fault == 'publisher':
                    def fail(frame): raise RuntimeError('sender failed')
                    robot._send = fail
                if fault != 'none':
                    raise ValueError('rejected arm target')
                return last
        if fault == 'none': run()
        else:
            with pytest.raises(ValueError, match='rejected'): run()
    assert b.holds == 0 and b.events.count('detach_overlay') == 1
    assert 'stop' not in b.events
    if fault == 'none':
        assert len(held) == 3
        before = b.published[-4]
        for frame in held:
            assert frame['q'] == before['q']
            assert frame['dq'][15:29] == [0.] * 14
            for key in ('q', 'dq', 'tau', 'kp', 'kd'):
                for axis in [*range(15), 29, 30]:
                    assert frame[key][axis] == before[key][axis]
        assert any(r[0] == 'ARM_SAFETY_HOLD' for r in reports)
    else:
        assert not held
        assert reports[-1][0] == 'SENDER_DETACHED_NO_GLOBAL_HOLD'


def test_critical_detach_error_does_not_enter_recovery_or_global_hold():
    b=Backend(fixture.state(mode='STOP',kinematic_modes=list(MODES)))
    reports=[]
    def fail():
        b.events.append('detach_overlay')
        raise RuntimeError('detach failed')
    b.detach_overlay=fail
    profile=Path(__file__).resolve().parents[1]/'config/ig17.hoist_object_qp.toml'
    with pytest.raises(RuntimeError,match='detach failed'):
        with ArmHoldHoistRobot(config=profile,backend=b,stopped=lambda:False,
                report=lambda *r:reports.append(r),sleep=lambda _:pytest.fail('recovery stream')) as robot:
            robot.prepare(mode='low')
            with hoist_motion(robot):
                raise RuntimeError('critical failure')
    assert b.holds==0 and b.events.count('detach_overlay')==1
    assert not b.published
    assert reports[-1][0]=='SENDER_DETACH_FAILED'


def test_before_first_publish_and_explicit_end_only_detach():
    for stopped in (False, True):
        b = Backend(fixture.state(mode='STOP'))
        with ArmHoldHoistRobot(backend=b, stopped=lambda: stopped, report=lambda *r: None) as robot:
            robot.prepare(mode='low')
        assert not b.published and b.holds == 0
        assert b.events.count('detach_overlay') == 1


def test_detach_failure_never_falls_back_to_global_hold():
    b = Backend(fixture.state(mode='STOP'))
    def fail():
        b.events.append('detach_overlay')
        raise RuntimeError('detach failed')
    b.detach_overlay = fail
    with pytest.raises(RuntimeError, match='detach failed'):
        with ArmHoldHoistRobot(backend=b, stopped=lambda: True, report=lambda *r: None) as robot:
            robot.prepare(mode='low')
    assert b.holds == 0 and b.events.count('detach_overlay') == 1
