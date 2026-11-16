import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from igris_pyroki.palm_horizontal import linearize_palm_horizontal, PalmHorizontalConfig
from igris_pyroki.bimanual_movel import VelocityBounds, LinearVelocityConstraints
from igris_pyroki.bimanual_object_qp import solve_bimanual_object_qp
from igris_pyroki.bimanual_object_width import solve_variable_width_qp


def quat(rotation):
    return np.roll(rotation.as_quat(), 1)


@pytest.mark.parametrize("angle",[0.,40.,90.,135.])
def test_virtual_axis_projection_preserves_attachments(angle):
    from igris_pyroki.palm_horizontal import virtual_palm_z_axis_in_object
    hands=np.tile(np.r_[quat(Rotation.from_euler("y",angle,degrees=True)),[0,0,0]],(2,1))
    palms=np.tile([1.,0,0,0,0,0,0],(2,1))
    original=hands.copy()
    z=virtual_palm_z_axis_in_object(hands,palms)
    assert np.linalg.norm(z)==pytest.approx(1.)
    assert z[2]==0.
    np.testing.assert_array_equal(hands,original)
    np.testing.assert_allclose(z,[1,0,0],atol=1e-12)


@pytest.mark.parametrize("angle", [180., 150., -150., 90., -90., 0.])
def test_forward_branch_including_backward_horizontal(angle):
    R=Rotation.from_euler("y",angle,degrees=True)
    for _ in range(500):
        task=linearize_palm_horizontal(quat(R),[0,0,-1],forward_qp=[1,0,0])
        result=solve(task)
        assert result.success
        R=Rotation.from_rotvec(.02*result.object_twist[3:])*R
    np.testing.assert_allclose(R.apply([1,0,0]),[1,0,0],atol=1e-4)
    np.testing.assert_allclose(R.apply([0,1,0]),[0,1,0],atol=1e-10)


def test_forward_reference_rotates_with_robot_not_world_yaw():
    R=Rotation.from_euler("y",150,degrees=True)
    yaw=Rotation.from_euler("z",1.4)
    a=linearize_palm_horizontal(quat(R),[0,0,-1],forward_qp=[1,0,0])
    b=linearize_palm_horizontal(quat(yaw*R),[0,0,-1],forward_qp=yaw.apply([1,0,0]))
    np.testing.assert_allclose(solve(b).object_twist[3:],yaw.apply(solve(a).object_twist[3:]),atol=1e-8)


def solve(task, *, desired=None, constraints=(), bounds=None):
    left = np.c_[np.eye(6), np.zeros((6, 6))]
    right = np.c_[np.zeros((6, 6)), np.eye(6)]
    return solve_bimanual_object_qp(
        left, right, np.eye(6), np.eye(6), np.zeros(6), np.zeros(6),
        np.zeros(6) if desired is None else desired, np.zeros(12), np.zeros(6),
        VelocityBounds.symmetric(np.ones(12)) if bounds is None else bounds,
        linear_velocity_constraints=constraints, palm_horizontal=task)


def test_scalar_jacobian_matches_finite_difference():
    R = Rotation.from_rotvec([.4, -.3, .2])
    task = linearize_palm_horizontal(quat(R), [.2, -.1, -1.])
    omega = .3*task.normal  # derivative in the permitted roll direction
    eps = 1e-6
    plus = linearize_palm_horizontal(quat(Rotation.from_rotvec(eps*omega)*R), task.gravity)
    minus = linearize_palm_horizontal(quat(Rotation.from_rotvec(-eps*omega)*R), task.gravity)
    assert (plus.error-minus.error)/(2*eps) == pytest.approx(task.angular_row@omega, abs=1e-9)


@pytest.mark.parametrize("yaw", [-2.4, -.5, 0., 1.7])
def test_common_yaw_rotation_is_equivariant(yaw):
    R = Rotation.from_rotvec([.4, -.2, .3])
    yaw_R = Rotation.from_euler("z", yaw)
    first = linearize_palm_horizontal(quat(R), [0.,0.,-1.])
    second = linearize_palm_horizontal(quat(yaw_R*R), [0.,0.,-1.])
    assert first.error == pytest.approx(second.error)
    np.testing.assert_allclose(second.angular_row, yaw_R.apply(first.angular_row), atol=1e-12)
    np.testing.assert_allclose(solve(second).object_twist[3:],
                               yaw_R.apply(solve(first).object_twist[3:]), atol=1e-8)


def test_orientation_conflict_releases_only_leveling_axis_and_preserves_attachment():
    task = linearize_palm_horizontal(quat(Rotation.from_euler("y", .4)), [0,0,-1])
    desired = np.array([.1,.2,.3,0.,.8,.25])
    result = solve(task, desired=desired)
    assert result.success
    assert task.error * (task.angular_row @ result.object_twist[3:]) < 0
    assert result.object_twist[5] > .2  # heading tracking remains available
    np.testing.assert_allclose(result.qdot[:6],result.qdot[6:],atol=1e-8)
    assert np.linalg.norm(result.attachment_residuals) < 1e-8


@pytest.mark.parametrize("angle", [20., -35., 89.9, 90., -90.])
def test_tilt_and_vertical_escape_converge_without_unbounded_motion(angle):
    R = Rotation.from_euler("y", angle, degrees=True)
    original_normal=R.apply([0,1,0])
    initial = abs(linearize_palm_horizontal(quat(R), [0,0,-1]).error)
    saw_degeneracy = False
    for _ in range(300):
        task = linearize_palm_horizontal(quat(R), [0,0,-1])
        saw_degeneracy |= task.degenerate
        result = solve(task)
        assert result.success
        assert np.max(abs(result.qdot)) <= 1. + 1e-9
        R = Rotation.from_rotvec(.02*result.object_twist[3:])*R
    final = linearize_palm_horizontal(quat(R), [0,0,-1])
    assert abs(final.error) < .001 * initial
    np.testing.assert_allclose(final.normal,original_normal,atol=1e-10)
    assert saw_degeneracy == (abs(angle) > 89)


def test_blocked_leveling_does_not_override_joint_or_collision_bounds():
    task = linearize_palm_horizontal(quat(Rotation.from_euler("y", .4)), [0,0,-1])
    # Negative y angular motion is needed; an existing collision row forbids it.
    row = np.zeros((1,12)); row[0,4] = 1.
    collision = LinearVelocityConstraints(row, [0.], [np.inf], "collision")
    result = solve(task, constraints=(collision,))
    assert result.success
    assert result.qdot[4] >= -1e-9
    assert abs(result.diagnostics.horizontal_rate_residual) > .1
    assert result.diagnostics.hard_max_violation <= 1e-9
    locked = solve(task, bounds=VelocityBounds(np.zeros(12),np.zeros(12),"joint_position"))
    assert locked.success
    np.testing.assert_allclose(locked.qdot,0.,atol=1e-10)


def test_width_decision_does_not_shift_horizontal_angular_columns():
    task = linearize_palm_horizontal(quat(Rotation.from_euler("y", .3)), [0,0,-1])
    left=np.c_[np.eye(6),np.zeros((6,6))]; right=np.c_[np.zeros((6,6)),np.eye(6)]
    result,rate=solve_variable_width_qp(
        left,right,np.eye(6),np.eye(6),np.zeros(6),np.zeros(6),np.zeros(6),
        np.zeros(12),np.zeros(6),VelocityBounds.symmetric(np.ones(12)),
        width_m=.2,desired_width_rate=.01,dt_s=.02,width_axis_world=task.normal,
        palm_horizontal=task)
    assert result.success and rate>0
    assert task.error*(task.angular_row@result.object_twist[3:])<0
    np.testing.assert_allclose(result.qdot[:3]-result.qdot[6:9],rate*task.normal,atol=1e-8)
    np.testing.assert_allclose(result.qdot[3:6],result.qdot[9:12],atol=1e-8)


@pytest.mark.parametrize("gravity", [[0,0,0], [np.nan,0,1], [0,1]])
def test_invalid_gravity_is_not_treated_as_level(gravity):
    with pytest.raises(ValueError):
        linearize_palm_horizontal([1,0,0,0],gravity)


def test_tilted_normal_is_not_leveled_when_finger_z_is_already_horizontal():
    R=Rotation.from_euler("x",.5)
    task=linearize_palm_horizontal(quat(R),[0,0,-1])
    assert abs(task.normal@task.gravity)>.4
    assert task.error==pytest.approx(0.)
    np.testing.assert_allclose(solve(task).object_twist,0.,atol=1e-9)


def test_vertical_grasp_axis_does_not_trigger_normal_tilting_escape():
    R=Rotation.from_euler("x",90,degrees=True)
    task=linearize_palm_horizontal(quat(R),[0,0,-1])
    assert task.degenerate and task.escape_rate==0.
    assert abs(task.error)<1e-10
    np.testing.assert_allclose(solve(task).object_twist,0.,atol=1e-9)
    impossible=linearize_palm_horizontal(quat(R),[0,0,-1],finger_axis_object=[0,1,0])
    assert not impossible.reachable_by_roll
    assert impossible.escape_rate==0.
    np.testing.assert_allclose(solve(impossible).object_twist,0.,atol=1e-9)


def test_calibrated_finger_direction_not_nominal_object_x_is_leveled():
    R=Rotation.identity()
    physical_z=np.array([.739,0.,-.669]);physical_z/=np.linalg.norm(physical_z)
    for _ in range(300):
        task=linearize_palm_horizontal(quat(R),[0,0,-1],finger_axis_object=physical_z)
        result=solve(task)
        assert result.success
        R=Rotation.from_rotvec(.02*result.object_twist[3:])*R
    assert abs(R.apply(physical_z)@[0,0,-1])<1e-4
    assert abs(R.apply([1,0,0])@[0,0,-1])>.5
    np.testing.assert_allclose(R.apply([0,1,0]),[0,1,0],atol=1e-10)
