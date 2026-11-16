import pytest
from igris_core import Robot, URDF_JOINT_NAMES
from test_robot import FakeBackend, state


def test_transition_uses_existing_sender_and_preserves_unowned_gains():
    backend=FakeBackend(state(mode='STOP'))
    with Robot(backend=backend, minimum_motion_duration_s=.01) as robot:
        robot.prepare()
        with robot.motion(safety='none',owned_joints='arms') as motion:
            original=motion.gains_snapshot(URDF_JOINT_NAMES[15:29])
            baseline=list(motion._kp)
            target={name:dict(kp=20.,kd=.5) for name in original}
            start=len(backend.published)
            assert motion.transition_gains(target,duration=.05)
            assert len(backend.published)-start==5
            last=backend.published[-1]
            assert last['kp'][15:29]==[20.]*14
            assert last['kd'][15:29]==[.5]*14
            assert last['kp'][:15]+last['kp'][29:]==baseline[:15]+baseline[29:]
            assert motion.transition_gains(original,duration=.05)
            assert motion.gains_snapshot(original)==original
            with pytest.raises(ValueError):
                motion.transition_gains({'waist_yaw':dict(kp=10.,kd=1.)})
