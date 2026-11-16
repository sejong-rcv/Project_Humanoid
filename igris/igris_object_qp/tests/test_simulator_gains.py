from pathlib import Path
import importlib.util
import pytest
import igris_core
from igris_core import Robot,URDF_JOINT_NAMES,BackendCapabilities,ExecutionProfile
from igris_object_qp.simulator_gains import load_owned_gains
from igris_object_qp.simulator_ipc import OWNED

CORE=Path(igris_core.__file__).resolve().parents[1]
PROFILE=CORE/'profiles/ig17.sim.toml'

def test_profile_only_overrides_owned_joints():
    gains,info=load_owned_gains(PROFILE,URDF_JOINT_NAMES,OWNED)
    assert len(gains)==14
    assert gains['l_shoulder_pitch']=={'kp':200.,'kd':5.}
    assert gains['r_elbow_pitch']=={'kp':250.,'kd':5.}
    assert gains['r_wrist_pitch']=={'kp':400.,'kd':3.}
    assert info['fallback_joints']==['waist_yaw']
    assert set(info['ignored_non_owned'])=={'neck_pitch','neck_yaw'}

def test_real_core_motion_publishes_overrides_and_preserves_other_gains():
    spec=importlib.util.spec_from_file_location('core_gain_test_fixture',CORE/'tests/test_robot.py')
    fixture=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixture)
    backend=fixture.FakeBackend(fixture.state(real=False,environment='SIM',mode='WALK_LOW',
        input_lowcmd_hz=100,kinematic_modes=[1]*5))
    backend.capabilities=BackendCapabilities(ExecutionProfile.SIM,services_emulated=False)
    base_kp=backend.current['kp'].copy();base_kd=backend.current['kd'].copy()
    gains,_=load_owned_gains(PROFILE,URDF_JOINT_NAMES,OWNED)
    with Robot(backend=backend,execution_profile='sim',gains=gains,gain_profile='live',
               kinematic_modes=[1]*5,safety='limits',walk_low_minimum_motion_duration_s=.01) as robot:
        robot.prepare(mode='walk_low')
        with robot.motion(owned_joints=['arms','waist_yaw']) as motion:
            motion.servo({'left_shoulder_pitch':0.},duration=.02)
    assert backend.published
    for frame in backend.published:
        for i,name in enumerate(URDF_JOINT_NAMES):
            assert frame['kp'][i]==gains.get(name,{}).get('kp',base_kp[i])
            assert frame['kd'][i]==gains.get(name,{}).get('kd',base_kd[i])

def test_invalid_profile_rejected(tmp_path):
    for value in ('nan','-1','true'):
        p=tmp_path/'gains.toml';p.write_text('[motion.gains.left_elbow_pitch]\nkp = '+value+'\n')
        with pytest.raises(ValueError):load_owned_gains(p,URDF_JOINT_NAMES,OWNED)
