import json
import math
import pytest
from igris_object_qp.ready_pose_capture import save_pose


def state():
    return dict(joint_q=[i*.01 for i in range(31)], joint_dq=[0.]*31,
                ages_s={'lowstate':.01}, source_header={'sequence':42},
                received_monotonic_s=123.)


@pytest.mark.parametrize('side,indices',[('left',list(range(15,22))),('right',list(range(22,29)))])
def test_separate_measured_arm_poses(tmp_path,side,indices):
    original=state()
    path=save_pose(tmp_path,side,original,namespace='igris_c_IG17',domain=0)
    data=json.loads(path.read_text())
    assert path.parent.name==side
    assert data['joint_indices']==indices
    assert data['q']==[original['joint_q'][i] for i in indices]
    assert len(data['joint_names'])==7 and data['coordinate_space']=='joint'
    assert not data['trajectory_validated']
    second=save_pose(tmp_path,side,original,namespace='igris_c_IG17',domain=0)
    assert second!=path and path.exists()


@pytest.mark.parametrize('problem',['missing','stale','future','nan','short','invalid_side'])
def test_bad_input_never_writes(tmp_path,problem):
    s=state(); side='left'
    if problem=='missing':s=None
    if problem=='stale':s['ages_s']['lowstate']=1.
    if problem=='future':s['ages_s']['lowstate']=-.1
    if problem=='nan':s['joint_q'][19]=math.nan
    if problem=='short':s['joint_q']=[]
    if problem=='invalid_side':side='both'
    with pytest.raises(ValueError):save_pose(tmp_path,side,s,namespace='robot',domain=0)
    assert not list(tmp_path.iterdir())
