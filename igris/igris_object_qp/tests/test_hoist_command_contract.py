"""Offline audit of the current LOW frame contract; no DDS or devices."""
import importlib.util
from pathlib import Path

import igris_core
from igris_core import Robot


def test_hoist_pjs_low_frame_and_nonowned_gains():
    core = Path(igris_core.__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location('hoist_fixture', core/'tests/test_robot.py')
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)
    state = fixture.state(mode='STOP', kinematic_modes=[1]*5)
    # Deliberately distinguish controller target from measured joint position.
    state['joint_q'][20] = .03
    backend = fixture.FakeBackend(state)
    profile = Path(__file__).resolve().parents[1]/'config/ig17.hoist_object_qp.toml'
    with Robot(config=profile, backend=backend) as robot:
        robot.prepare(mode='low')
        with robot.motion(owned_joints=['arms','waist_yaw','waist_roll','waist_pitch']) as motion:
            motion.move_by({'left_shoulder_pitch':0.0}, duration=3.)
    frame = backend.published[0]
    assert frame['kinematic_modes'] == [1,0,0,1,1]
    # Arm gains are owned by the repository HOIST profile, not the READY playback gains.
    assert frame['kp'][15:22] == [150.,150.,150.,150.,90.,90.,100.]
    assert frame['kp'][22:29] == frame['kp'][15:22]
    # Existing LOW semantics: non-owned axes are actively commanded, not omitted.
    assert frame['kp'][3] == 500.
    assert frame['kp'][1:3] == [100.,100.]
    # Known handover gap: current Core starts from command_q, not measured PJS q.
    assert frame['q'][20] == 0.0
    assert frame['q'][20] != state['joint_q'][20]
