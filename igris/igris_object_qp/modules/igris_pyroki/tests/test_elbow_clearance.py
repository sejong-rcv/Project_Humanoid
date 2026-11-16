import numpy as np
from igris_pyroki.bimanual_object_qp import solve_bimanual_object_qp,BimanualObjectQPConfig
from igris_pyroki.bimanual_movel import VelocityBounds,LinearVelocityConstraints


def test_spread_symmetric_target_and_local_derivative():
    from igris_pyroki.elbow_clearance import spread_direction_task
    vectors=np.array([[.1,.02,-.3],[.1,-.02,-.3]])
    jac=np.stack([np.eye(3),np.eye(3)])
    rows,rates,angles=spread_direction_task(vectors,jac,30.)
    assert min(rates)>0 and max(abs(rates))<=.30
    assert abs(angles[0]-angles[1])<1e-8
    eps=1e-6
    for side,sign in enumerate((1.,-1.)):
        for axis in range(3):
            a=vectors[side].copy();b=a.copy();a[axis]+=eps;b[axis]-=eps
            numerical=sign*(a[1]/np.linalg.norm(a)-b[1]/np.linalg.norm(b))/(2*eps)
            np.testing.assert_allclose(rows[side,axis],numerical,atol=1e-8)
    v=np.array([[0,.5,-np.sqrt(.75)],[0,-.5,-np.sqrt(.75)]])
    _,rates,_=spread_direction_task(v,jac,30.)
    np.testing.assert_allclose(rates,0.,atol=1e-12)


def test_direction_jacobian_and_mirror_convention():
    from igris_pyroki.elbow_clearance import unit_direction_jacobian
    v=np.array([.1,-.2,-.3]);J=np.eye(3)
    d,j=unit_direction_jacobian(v,J)
    eps=1e-6
    numerical=np.column_stack([(unit_direction_jacobian(v+eps*e,J)[0]-unit_direction_jacobian(v-eps*e,J)[0])/(2*eps) for e in J])
    np.testing.assert_allclose(j,numerical,atol=1e-8)
    mirrored=d*[1,-1,1]
    assert mirrored[1]>0
    np.testing.assert_allclose(mirrored[[0,2]],d[[0,2]])


def test_posture_moves_only_redundancy_preserving_tracking_and_bounds():
    left=np.zeros((6,14));left[:,:6]=np.eye(6)
    right=np.zeros((6,14));right[:,7:13]=np.eye(6)
    rows=np.zeros((2,20));rows[0,6]=1.;rows[1,13]=1.
    args=(left,right,np.eye(6),np.eye(6),np.zeros(6),np.zeros(6),
          np.array([.1,0,0,0,0,0]),np.zeros(14),np.zeros(6),VelocityBounds.symmetric(np.ones(14)))
    config=BimanualObjectQPConfig(tracking_qdot_damping_weight=.001,tracking_qdot_continuity_weight=.01)
    baseline=solve_bimanual_object_qp(*args,config=config)
    posture=solve_bimanual_object_qp(*args,config=config,posture_tracking=(rows,np.ones(2)*.2))
    assert baseline.success and posture.success
    assert posture.qdot[6]>.1 and posture.qdot[13]>.1
    np.testing.assert_allclose(posture.object_twist,baseline.object_twist,atol=1e-8)
    np.testing.assert_allclose(posture.attachment_residuals,baseline.attachment_residuals,atol=1e-8)
    collision=LinearVelocityConstraints(rows[:,:14],[-1,-1],[0,0],'blocked')
    blocked=solve_bimanual_object_qp(*args,config=config,posture_tracking=(rows,np.ones(2)*.2),linear_velocity_constraints=(collision,))
    assert blocked.success
    assert max(blocked.qdot[[6,13]])<1e-8
