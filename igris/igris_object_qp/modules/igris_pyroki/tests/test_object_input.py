import numpy as np
from igris_pyroki.object_input import object_goal_from_ee_delta


def test_capture_and_translation_and_rotation_have_no_center_jump():
    ee=np.array([1.,0,0,0,.2,-.3,.1])
    box=np.array([1.,0,0,0,.5,0,.2])
    np.testing.assert_allclose(object_goal_from_ee_delta(ee,ee,box),box)
    moved=ee.copy();moved[4:]+=[.1,.2,0]
    np.testing.assert_allclose(object_goal_from_ee_delta(moved,ee,box)[4:],box[4:]+[.1,.2,0])
    rotated=ee.copy();rotated[:4]=[np.sqrt(.5),0,0,np.sqrt(.5)]
    result=object_goal_from_ee_delta(rotated,ee,box)
    np.testing.assert_allclose(result[4:],box[4:])
    np.testing.assert_allclose(result[:4],rotated[:4])


def test_box_local_roll_removed_with_rotated_capture_and_pitch_retained():
    from scipy.spatial.transform import Rotation as R
    def pose(r,p=(0,0,0)):
        return np.r_[np.roll(r.as_quat(),1),p]
    capture=R.from_euler('z',.8)
    ee=pose(R.identity())
    box=pose(capture,(.3,0,.2))
    for roll in (0.,.7,-2.):
        swing=R.from_euler('y',.4)
        desired=capture*swing*R.from_euler('x',roll)
        current=pose(desired*capture.inv(),(.1,0,0))
        goal=object_goal_from_ee_delta(current,ee,box,ignore_box_roll=True)
        actual=R.from_quat(np.roll(goal[:4],-1))
        np.testing.assert_allclose(actual.as_matrix(),(capture*swing).as_matrix(),atol=1e-10)
        np.testing.assert_allclose(goal[4:],[.4,0,.2])
