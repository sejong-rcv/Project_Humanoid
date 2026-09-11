import numpy as np
from scipy.spatial.transform import Rotation
from igris_ik.geometry import Pose
from igris_ik.realtime.retarget import hmd_waist_yaw
from igris_ik.realtime.arm_retarget import ArmRetargeter


def test_hmd_clutch_sign_wrap_limits_and_translation_independence():
    head = Pose([1,2,3], Rotation.from_euler('xyz',[.2,-.1,np.deg2rad(-179)]).as_quat()[[3,0,1,2]])
    limits = np.deg2rad([-88,88])
    assert np.isclose(hmd_waist_yaw(head,np.deg2rad(179),.1,limits), .1-np.deg2rad(2))
    assert np.isclose(hmd_waist_yaw(head,np.deg2rad(179),-limits[1],limits), limits[0])


def test_moving_shoulders_and_clutch_offsets_rotate_without_double_rotation():
    robot = np.array([[[0,.2,.3],[.1,.2,.1],[.3,.2,.1]],[[0,-.2,.3],[.1,-.2,.1],[.3,-.2,.1]]])
    human = robot.copy(); human[:,:,0] += .4
    human[:,1,1] += .03
    mapper = ArmRetargeter(human,robot,yaw=0.)
    rot = Rotation.from_euler('z',.5).as_matrix()
    mapped = mapper.map(human@rot.T, shoulders=robot[:,0]@rot.T, offset_rotation=rot)
    np.testing.assert_allclose(mapped,robot[:,1:]@rot.T,atol=1e-12)
