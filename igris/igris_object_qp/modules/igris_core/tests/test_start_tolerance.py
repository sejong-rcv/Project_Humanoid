import pytest
from igris_core import Robot
from test_robot import FakeBackend, state


@pytest.mark.parametrize('source', ['command', 'measured'])
@pytest.mark.parametrize('value', [-.00057220458984375, -.002, -.0021])
def test_initial_knee_tolerance_before_warmup(source, value):
    s=state(mode='STOP')
    for key in ('command_q','motor_q','joint_q'):s[key][6]=value
    b=FakeBackend(s)
    with Robot(backend=b,safety='limits') as r:
        r.prepare(mode='low')
        if value < -.002:
            with pytest.raises(Exception,match='below_limit|outside|limit'):
                with r.motion(initial_position_source=source):pass
            assert not b.published
        else:
            with r.motion(initial_position_source=source) as m:
                m.move_by({'left_knee_pitch':0.},duration=3.)
                assert all(frame['q'][6]==0. for frame in b.published)
                with pytest.raises(Exception,match='limit'):
                    m.move_by({'left_knee_pitch':-.000572},duration=3.)
