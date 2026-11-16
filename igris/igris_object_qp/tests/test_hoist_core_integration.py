import importlib.util
from pathlib import Path
import pytest
import igris_core
from igris_core import Robot
from igris_object_qp.hoist_hold import hoist_motion, MODES, LEG_KP, LEG_KD


@pytest.mark.parametrize('axis', [0,1,2])
def test_uncommanded_hoist_waist_drift_warns_without_joint_hold(axis):
    core=Path(igris_core.__file__).resolve().parents[1]
    spec=importlib.util.spec_from_file_location('waist_fixture',core/'tests/test_robot.py')
    f=importlib.util.module_from_spec(spec);spec.loader.exec_module(f)
    class DriftBackend(f.FakeBackend):
        def publish(self,command):
            super().publish(command)
            self.current['motor_q'][axis]=.2
            self.current['joint_q'][axis]=.2
    backend=DriftBackend(f.state(mode='STOP',kinematic_modes=list(MODES)))
    profile=Path(__file__).resolve().parents[1]/'config/ig17.hoist_object_qp.toml'
    with Robot(config=profile,backend=backend) as robot:
        robot.prepare(mode='low')
        with hoist_motion(robot) as motion:
            motion.servo({'l_shoulder_pitch':.01},duration=3.)
            assert any(row['fixed_axis_drift_warning'] for row in motion.trace)
            assert backend.holds==0
    assert backend.holds==1  # Explicit normal session exit unchanged.


@pytest.mark.parametrize('fault',['mode','writer','estop','torque','telemetry','nan'])
def test_hoist_critical_fault_withdraws_publisher_without_hold(fault):
    core=Path(igris_core.__file__).resolve().parents[1]
    spec=importlib.util.spec_from_file_location('fault_fixture',core/'tests/test_robot.py')
    f=importlib.util.module_from_spec(spec);spec.loader.exec_module(f)
    class Backend(f.FakeBackend):
        withdrawals=0
        def stop_publishing(self):self.withdrawals+=1
    backend=Backend(f.state(mode='STOP',kinematic_modes=list(MODES)))
    profile=Path(__file__).resolve().parents[1]/'config/ig17.hoist_object_qp.toml'
    with pytest.raises((ValueError,RuntimeError)):
        with Robot(config=profile,backend=backend) as robot:
            robot.prepare(mode='low')
            with hoist_motion(robot) as motion:
                if fault=='mode':backend.current['mode']='STOP'
                elif fault=='writer':backend.current['other_writer']=True
                elif fault=='estop':backend.current['estop']=True
                elif fault=='torque':backend.current['torque_on']=False
                elif fault=='telemetry':backend.current['fresh']=False
                motion.servo({'l_shoulder_pitch':float('nan') if fault=='nan' else .01},duration=3.)
    assert backend.holds==0
    assert backend.withdrawals==1
    assert not backend.published


def test_core_publishes_measured_legs_and_keeps_hold_during_arm_motion():
    core=Path(igris_core.__file__).resolve().parents[1]
    spec=importlib.util.spec_from_file_location('hold_fixture',core/'tests/test_robot.py')
    f=importlib.util.module_from_spec(spec);spec.loader.exec_module(f)
    state=f.state(mode='STOP',kinematic_modes=list(MODES))
    state['motor_q'][6]=state['joint_q'][6]=-.01
    state['motor_q'][7]=.02;state['joint_q'][7]=.04
    state['motor_q'][20]=.01;state['joint_q'][20]=.03
    backend=f.FakeBackend(state)
    profile=Path(__file__).resolve().parents[1]/'config/ig17.hoist_object_qp.toml'
    with Robot(config=profile,backend=backend) as robot:
        robot.prepare(mode='low')
        with hoist_motion(robot) as motion:
            motion.move_by({'left_shoulder_pitch':.01},duration=3.)
            backend.now += .169091
            motion.servo({'left_shoulder_pitch':.01},duration=3.)
            delayed = [row for row in motion.trace if row['sender_gap_exceeded']]
            assert len(delayed) == 1
            assert delayed[0]['sender_gap_s'] == pytest.approx(.169091)
            assert delayed[0]['sender_gap_gate'] is False
            with pytest.raises(ValueError):
                motion.move_by({'left_knee_pitch':.01},duration=3.)
    assert backend.published
    for frame in backend.published:
        assert frame['kinematic_modes']==list(MODES)
        assert frame['q'][3:15]==state['motor_q'][3:15]
        assert frame['q'][20]==.03
        assert frame['kp'][3:15]==list(LEG_KP)
        assert frame['kd'][3:15]==list(LEG_KD)
        assert frame['dq'][3:15]==frame['tau'][3:15]==[0.]*12
    assert backend.published[-1]['q'][15]==pytest.approx(.01)


def test_loaded_shoulder_tracking_error_is_recorded_without_aborting():
    core=Path(igris_core.__file__).resolve().parents[1]
    spec=importlib.util.spec_from_file_location('tracking_fixture',core/'tests/test_robot.py')
    f=importlib.util.module_from_spec(spec);spec.loader.exec_module(f)

    class LoadedBackend(f.FakeBackend):
        def publish(self, command):
            super().publish(command)
            # Synthetic load: neither measured shoulder coordinate follows.
            self.current['motor_q'][17]=0.
            self.current['joint_q'][17]=0.

    backend=LoadedBackend(f.state(mode='STOP',kinematic_modes=list(MODES)))
    profile=Path(__file__).resolve().parents[1]/'config/ig17.hoist_object_qp.toml'
    with Robot(config=profile,backend=backend) as robot:
        robot.prepare(mode='low')
        with hoist_motion(robot) as motion:
            motion.servo({'l_shoulder_yaw': .3},duration=3.)
            assert max(row['tracking_error_rad'] for row in motion.trace) == pytest.approx(.3)
            assert backend.published[-1]['q'][17] == pytest.approx(.3)
            assert backend.holds == 0
            with pytest.raises(ValueError):
                motion.servo({'l_shoulder_yaw': 100.},duration=3.)
    assert backend.holds == 1
