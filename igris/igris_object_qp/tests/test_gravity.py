import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from igris_object_qp.gravity import (
    IgrisGravityAdapter, LEGACY_TORSO_IMU_WXYZ, pelvis_to_torso_rotation, rotation_matrix,
)


def snapshot(R_W_P, q, mount=LEGACY_TORSO_IMU_WXYZ):
    # Independent scipy construction, matches the URDF order and signed axes.
    R_P_T=Rotation.from_euler("Y",-q[2])*Rotation.from_euler("X",-q[1])*Rotation.from_euler("Z",-q[0])
    R_W_I=R_W_P*R_P_T*Rotation.from_quat(np.roll(mount,-1))
    return dict(imu_quaternion=np.roll(R_W_I.as_quat(),1),joint_q=q,
                ages_s={"lowstate":.1})


@pytest.mark.parametrize("yaw", [-2.,0.,1.3])
def test_imu_yaw_invariance_and_waist_mount_removal(yaw):
    q=np.zeros(31);q[:3]=[.3,-.2,.1]
    tilt=Rotation.from_euler("xy",[.3,-.25])
    R=Rotation.from_euler("z",yaw)*tilt
    adapter=IgrisGravityAdapter(LEGACY_TORSO_IMU_WXYZ)
    gravity=adapter.from_snapshot(snapshot(R,q),qp_q31=q)
    np.testing.assert_allclose(gravity,tilt.inv().apply([0,0,-1]),atol=1e-12)
    model_q=q.copy();model_q[:3]=0
    virtual=adapter.from_snapshot(snapshot(R,q),qp_q31=model_q)
    np.testing.assert_allclose(virtual,pelvis_to_torso_rotation(q).T@gravity,atol=1e-12)


def test_mount_is_explicit_and_quaternion_sign_has_no_effect():
    q=np.zeros(31);R=Rotation.from_euler("xy",[.2,.1])
    mount=np.roll(Rotation.from_euler("xyz",[.1,.7,-.2]).as_quat(),1)
    data=snapshot(R,q,mount)
    adapter=IgrisGravityAdapter(tuple(mount))
    g=adapter.from_snapshot(data,qp_q31=q)
    data["imu_quaternion"] *= -1
    np.testing.assert_allclose(adapter.from_snapshot(data,qp_q31=q),g,atol=1e-12)
    np.testing.assert_allclose(g,R.inv().apply([0,0,-1]),atol=1e-12)


@pytest.mark.parametrize("age", [None,-.01,.51,np.nan])
def test_stale_missing_lowstate_rejected(age):
    data=snapshot(Rotation.identity(),np.zeros(31));data["ages_s"]["lowstate"]=age
    with pytest.raises(ValueError):
        IgrisGravityAdapter(LEGACY_TORSO_IMU_WXYZ).from_snapshot(data,qp_q31=np.zeros(31))


def test_waist_transform_matches_real_urdf_fk():
    from igris_pyroki.bimanual_movel_pyroki import BimanualMoveLPyroki
    adapter=BimanualMoveLPyroki()
    q=adapter.ik.default_configuration().q_sdk.copy();q[:3]=[.3,-.12,-.2]
    fk=np.asarray(adapter.ik.robot.forward_kinematics(adapter.to_pyroki(q)))
    torso=fk[adapter.ik.robot.links.names.index("torso")]
    np.testing.assert_allclose(rotation_matrix(torso[:4]),pelvis_to_torso_rotation(q),atol=1e-6)
