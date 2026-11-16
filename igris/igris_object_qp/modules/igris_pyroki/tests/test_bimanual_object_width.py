import numpy as np
from igris_pyroki.bimanual_movel import VelocityBounds
from igris_pyroki.bimanual_object_qp import BimanualObjectQPConfig
from igris_pyroki.bimanual_object_width import solve_variable_width_qp, resize_attachments

def run(bounds, request, **kwargs):
    left = np.zeros((6,12)); left[:,:6] = np.eye(6)
    right = np.zeros((6,12)); right[:,6:] = np.eye(6)
    return solve_variable_width_qp(
        left, right, np.eye(6), np.eye(6), np.zeros(6), np.zeros(6),
        np.zeros(6), np.zeros(12), np.zeros(6), bounds,
        width_m=kwargs.pop("width_m", .12), desired_width_rate=request,
        dt_s=.05, width_axis_world=[0,1,0], **kwargs,
        config=BimanualObjectQPConfig(object_continuity_weight=0.),
    )

def test_width_change_preserves_right_and_moves_left():
    r, rate = run(VelocityBounds.symmetric(np.ones(12)), .01)
    assert r.success and .009 < rate <= .01 + 1e-10
    np.testing.assert_allclose(r.qdot[6:], 0., atol=1e-9)
    np.testing.assert_allclose(r.qdot[:6], [0,rate,0,0,0,0], atol=1e-9)
    np.testing.assert_allclose(r.object_twist, [0,rate/2,0,0,0,0], atol=1e-9)
    np.testing.assert_allclose(r.attachment_residuals, 0., atol=1e-9)


def test_center_anchor_splits_width_motion_without_moving_center():
    r,rate=run(VelocityBounds.symmetric(np.ones(12)),.01,center_anchored=True)
    assert r.success and rate>.009
    np.testing.assert_allclose(r.object_twist,0.,atol=1e-9)
    np.testing.assert_allclose(r.qdot[:6],[0,rate/2,0,0,0,0],atol=1e-9)
    np.testing.assert_allclose(r.qdot[6:],[0,-rate/2,0,0,0,0],atol=1e-9)
    np.testing.assert_allclose(r.attachment_residuals,0.,atol=1e-9)

def test_blocked_arms_block_width_instead_of_losing_contact():
    r, rate = run(VelocityBounds(np.zeros(12),np.zeros(12)), -.01)
    assert r.success
    assert abs(rate) < 1e-9
    np.testing.assert_allclose(r.attachment_residuals, 0., atol=1e-9)

def test_released_joystick_freezes_width():
    r, rate = run(VelocityBounds.symmetric(np.ones(12)), 0.)
    assert r.success and abs(rate) < 1e-10

def test_resize_preserves_rotations_and_shifts_opposite_faces():
    a = np.array([[1.,0,0,0,0,.06,0],[1.,0,0,0,0,-.06,0]])
    b = resize_attachments(a,.08)
    np.testing.assert_allclose(b[:, :4],a[:, :4])
    np.testing.assert_allclose(b[:,4:],[[0,.10,0],[0,-.10,0]])

def test_width_limits_block_outward_motion_but_allow_return():
    bounds = VelocityBounds.symmetric(np.ones(12))
    for width, outward in [(.08,-.02),(.24,.02)]:
        result, rate = run(bounds,outward,width_m=width)
        assert result.success and abs(rate)<1e-9
        result, rate = run(bounds,-outward,width_m=width)
        assert result.success and rate*(-outward)>0.

def test_next_step_cannot_cross_width_limit():
    result, rate = run(VelocityBounds.symmetric(np.ones(12)),1.,width_m=.2399)
    assert result.success
    assert .2399 + .05*rate <= .24 + 1e-10
    assert 0 <= rate <= .02

def test_neutral_matches_fixed_width_solver():
    from igris_pyroki.bimanual_object_qp import solve_bimanual_object_qp
    bounds = VelocityBounds.symmetric(np.ones(12))
    left=np.zeros((6,12));left[:,:6]=np.eye(6)
    right=np.zeros((6,12));right[:,6:]=np.eye(6)
    fixed=solve_bimanual_object_qp(
        left,right,np.eye(6),np.eye(6),np.zeros(6),np.zeros(6),
        np.zeros(6),np.zeros(12),np.zeros(6),bounds,
        config=BimanualObjectQPConfig(object_continuity_weight=0.))
    variable,rate=run(bounds,0.)
    assert variable.success and fixed.success
    np.testing.assert_allclose(variable.qdot,fixed.qdot,atol=1e-10)
    np.testing.assert_allclose(variable.object_twist,fixed.object_twist,atol=1e-10)

def test_shifted_object_and_resized_contacts_preserve_world_right_point():
    from igris_pyroki.bimanual_virtual_object import compose_pose_wxyz_xyz, rotate_vector_wxyz
    obj=np.array([np.cos(.4),np.sin(.4),0,0,.3,.2,.1])
    a=np.array([[1.,0,0,0,0,.06,0],[1.,0,0,0,0,-.06,0]])
    before=compose_pose_wxyz_xyz(obj,a[1])
    delta=.04
    obj[4:]+=rotate_vector_wxyz(obj[:4],np.array([0.,delta/2.,0.]))
    after=compose_pose_wxyz_xyz(obj,resize_attachments(a,delta)[1])
    np.testing.assert_allclose(after,before,atol=1e-12)
