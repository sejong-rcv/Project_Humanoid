"""A biased physical hand pose must not consume wrist range before the waist turn."""
import copy
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation as R

from evaluate import WorldInput
from igris_ik.assets import HAND_TOOL_FRAMES
from igris_ik.geometry import Pose, UpperBodyTargets
from igris_ik.realtime.retarget import DeltaCalibration


def test_home_bias_follows_tool_rotation_and_fades_only_during_approach():
    names=['pelvis',*HAND_TOOL_FRAMES,'torso']
    model=SimpleNamespace(body=lambda name:SimpleNamespace(id=names.index(name)))
    base=np.array([0,0,.87]);points=np.array([[.4,.2,.25],[.4,-.2,.25]])
    bias=np.array([.01,0,-.03]);spin=R.from_euler('x',.06)
    data=SimpleNamespace(xpos=np.vstack([base,base+points+bias,base]),
                         xquat=np.vstack([[1,0,0,0],*[spin.as_quat()[[3,0,1,2]]]*2,[1,0,0,0]]))
    packet=dict(head=dict(pos=[0,0,.6],quat=[0,0,0,1]),arms={})
    for i,s in enumerate(['left','right']):
        packet[s]=dict(pos=points[i].tolist(),quat=[0,0,0,1])
        packet['arms'][s]={k:points[i].tolist() for k in ['shoulder','elbow','wrist']}
    def poses(p):
        return UpperBodyTargets(**{s:Pose(p[s]['pos'],np.array(p[s]['quat'])[[3,0,1,2]]) for s in ['left','right','head']})
    robot=poses(packet);mapping=WorldInput((base,R.identity()));p0=copy.deepcopy(packet)
    mapping.map(p0,2,data,model);cal=DeltaCalibration(body_relative=False);cal.calibrate(poses(p0),robot)
    turn=R.from_euler('z',-.5);rotated=copy.deepcopy(packet)
    for i,s in enumerate(['left','right']):
        rotated[s]=dict(pos=turn.apply(points[i]).tolist(),quat=turn.as_quat().tolist())
    rotated['head']['quat']=turn.as_quat().tolist()
    p=copy.deepcopy(rotated);mapping.map(p,8,data,model);target=cal.map(poses(p))
    for i,s in enumerate(['left','right']):
        np.testing.assert_allclose(getattr(target,s).position,turn.apply(points[i]),atol=1e-9)
        actual=R.from_quat(getattr(target,s).wxyz[[1,2,3,0]])
        assert (actual.inv()*turn).magnitude()<1e-9
    p=copy.deepcopy(rotated);info=mapping.map(p,19,data,model)
    for i,s in enumerate(['left','right']):
        np.testing.assert_allclose(info['world_hand_goals'][s],base+turn.apply(points[i]),atol=1e-9)


def test_hmd_and_box_share_world_heading_after_a_rotated_free_base_clutch():
    names=['pelvis',*HAND_TOOL_FRAMES,'torso']
    model=SimpleNamespace(body=lambda name:SimpleNamespace(id=names.index(name)))
    base=np.array([0,0,.87]);initial=R.from_euler('z',-.27)
    data=SimpleNamespace(xpos=np.tile(base,(4,1)),xquat=np.tile(initial.as_quat()[[3,0,1,2]],(4,1)))
    packet=dict(head=dict(pos=[0,0,.6],quat=[0,0,0,1]),arms={})
    for s in ['left','right']:
        packet[s]=dict(pos=[.4,0,.2],quat=[0,0,0,1])
        packet['arms'][s]={k:[.4,0,.2] for k in ['shoulder','elbow','wrist']}
    mapping=WorldInput((base,R.identity()));zero=copy.deepcopy(packet)
    mapping.map(zero,2,data,model)
    h0=R.from_quat(zero['head']['quat']).as_euler('xyz')[2]
    for yaw in [-.3,.1]:
        current=R.from_euler('z',yaw);data.xquat[0]=current.as_quat()[[3,0,1,2]]
        p=copy.deepcopy(packet);p['head']['quat']=R.from_euler('z',-np.pi/4).as_quat().tolist()
        mapping.map(p,19,data,model)
        h=R.from_quat(p['head']['quat']).as_euler('xyz')[2]
        assert abs(yaw+h-h0+np.pi/4)<1e-9
