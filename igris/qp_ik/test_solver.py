"""Numerical derivatives, task convergence and constraint behavior."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
import xml.etree.ElementTree as ET

from .solver import TorsoQPIK


@pytest.fixture
def solver():
    return TorsoQPIK()


@pytest.fixture
def seed():
    q = np.zeros(31)
    q[15:29] = [-.4, .5, .1, -1.2, .1, .1, .1,
                -.4, -.5, -.1, -1.2, -.1, -.1, .1]
    return q


def test_geometric_jacobian(solver, seed):
    poses, jac = solver.kinematics(seed)
    numeric = np.zeros((12, 14))
    for k in range(14):
        a, b = seed.copy(), seed.copy()
        a[15+k] += 1e-6
        b[15+k] -= 1e-6
        pa, _ = solver.kinematics(a)
        pb, _ = solver.kinematics(b)
        for s in range(2):
            numeric[6*s:6*s+3, k] = (pa[s, :3]-pb[s, :3])/2e-6
            ra = Rotation.from_quat(pa[s, 3:], scalar_first=True)
            rb = Rotation.from_quat(pb[s, 3:], scalar_first=True)
            numeric[6*s+3:6*s+6, k] = (ra*rb.inv()).as_rotvec()/2e-6
    np.testing.assert_allclose(jac, numeric, atol=2e-7)


def test_distance_jacobian(solver, seed):
    solver.set_q(seed)
    distances, gradients = solver.geometry.linearize(solver.data, solver.dadr)
    numeric = np.zeros_like(gradients)
    for k in range(14):
        a, b = seed.copy(), seed.copy()
        a[15+k] += 1e-6
        b[15+k] -= 1e-6
        solver.set_q(a)
        da = solver.geometry.distances(solver.data)
        solver.set_q(b)
        db = solver.geometry.distances(solver.data)
        numeric[:, k] = (da-db)/2e-6
    np.testing.assert_allclose(gradients, numeric, atol=3e-5)


def test_reachable_and_preserves_nonarm(solver, seed):
    goal_q = seed.copy()
    goal_q[15:29] += np.tile([-.12, .06, .04, -.08, .04, .02, -.02], 2)
    goals, _ = solver.kinematics(goal_q)
    seed[:3] = [.2, .02, -.02]
    result = solver.solve(goals, seed)
    assert result.converged, result
    assert result.position_error_m < .001
    assert result.orientation_error_rad < .01
    np.testing.assert_array_equal(result.q[:15], seed[:15])
    np.testing.assert_array_equal(result.q[29:], seed[29:])


@pytest.mark.parametrize('mode', ['weighted', 'hierarchical'])
def test_rate_and_coupled_bounds(seed, mode):
    solver = TorsoQPIK(mode=mode)
    goals, _ = solver.kinematics(seed)
    goals[:, :3] += [.2, 0, .1]
    r = solver.step(goals, seed, dt=.01)
    assert r.accepted, r
    assert np.max(np.abs(r.q-seed)) <= solver.velocity_limit*.01+1e-8
    assert np.all(solver.A@r.q[15:29] <= solver.b+1e-8)
    assert r.min_distance_m >= solver.clearance-1e-7


def test_quaternion_sign_and_unreachable(solver, seed):
    goals, _ = solver.kinematics(seed)
    goals[:, 3:] *= -1
    result = solver.solve(goals, seed)
    assert result.converged
    goals[:, 0] += 10
    result = solver.solve(goals, seed, max_steps=10)
    assert not result.converged
    assert np.isfinite(result.q).all()


@pytest.mark.parametrize('dt', [0, -1, np.nan, np.inf])
def test_invalid_timestep(solver, seed, dt):
    goals, _ = solver.kinematics(seed)
    with pytest.raises(ValueError):
        solver.step(goals, seed, dt=dt)


def test_bad_input(solver, seed):
    goals, _ = solver.kinematics(seed)
    with pytest.raises(ValueError):
        solver.step(np.zeros((2, 7)), seed)
    bad = seed.copy()
    bad[15] = np.nan
    with pytest.raises(ValueError):
        solver.step(goals, bad)
    bad = seed.copy()
    bad[29] = .1
    with pytest.raises(ValueError):
        solver.step(goals, bad)


def test_collision_ablation_and_invalid_seed(seed):
    solver = TorsoQPIK()
    goals, _ = solver.kinematics(seed)
    goals[0, :3] = [0, 0, .1]
    safe = solver.solve(goals, seed)
    assert safe.accepted and not safe.converged
    assert safe.min_distance_m >= solver.clearance-1e-7
    unsafe = TorsoQPIK(collision=False).solve(goals, seed)
    assert unsafe.min_distance_m < -.01
    rejected = solver.step(goals, unsafe.q)
    assert not rejected.accepted and rejected.reason == 'invalid_seed_collision'
    np.testing.assert_array_equal(rejected.q, unsafe.q)


def test_torso_frame_independent_of_waist(solver, seed):
    initial, _ = solver.kinematics(seed)
    moved = seed.copy()
    moved[:3] = [.5, .1, -.2]
    poses, _ = solver.kinematics(moved)
    np.testing.assert_allclose(poses, initial, atol=1e-12)


def test_hierarchy_preserves_primary_task_velocity(seed):
    s = TorsoQPIK(mode='hierarchical')
    goals, jac = s.kinematics(seed)
    goals[:, :3] += [.02, .01, .01]
    a = s.step(goals, seed, posture=seed[15:29]+.3)
    b = s.step(goals, seed, posture=seed[15:29]-.3)
    assert a.accepted and b.accepted
    assert a.backtracks == b.backtracks == 0
    np.testing.assert_allclose(jac@(a.q[15:29]-b.q[15:29])/.01, 0, atol=2e-7)


def test_target_velocity_feedforward(seed):
    s = TorsoQPIK()
    target_q = seed.copy()
    previous, _ = s.kinematics(seed)
    current = seed.copy()
    for k in range(1, 101):
        target_q[15] = seed[15]-.001*k
        goal, _ = s.kinematics(target_q)
        twist = np.zeros((2, 6))
        twist[:, :3] = (goal[:, :3]-previous[:, :3])/.01
        twist[:, 3:] = (Rotation.from_quat(goal[:, 3:], scalar_first=True)
                        * Rotation.from_quat(previous[:, 3:], scalar_first=True).inv()).as_rotvec()/.01
        r = s.step(goal, current, target_twist=twist)
        assert r.accepted
        current, previous = r.q, goal
    assert r.position_error_m < .001


def test_fk_against_source_pelvis_urdf(solver, seed):
    from igris.hl_ik.common import DESCRIPTION, SDK_NAMES, HAND_Q, origin
    root = ET.parse(DESCRIPTION/'urdf/igris_c_rcv_hand_pelvis.urdf').getroot()
    seed[:3] = [.3, .1, -.1]
    values = dict(zip(SDK_NAMES, seed))
    values.update(HAND_Q)
    transforms = {'base_link': np.eye(4)}
    pending = list(root.findall('joint'))
    while pending:
        before = len(pending)
        for joint in pending[:]:
            parent = joint.find('parent').get('link')
            child = joint.find('child').get('link')
            if parent not in transforms:
                continue
            transform = origin(joint)
            if joint.get('type') in ('revolute', 'continuous'):
                axis = np.fromstring(joint.find('axis').get('xyz'), sep=' ')
                angle = values.get(joint.get('name'), 0.)
                rotation = np.eye(4)
                rotation[:3, :3] = Rotation.from_rotvec(axis*angle).as_matrix()
                transform = transform@rotation
            transforms[child] = transforms[parent]@transform
            pending.remove(joint)
        assert len(pending) < before, 'URDF graph is disconnected'
    poses, _ = solver.kinematics(seed)
    for i, name in enumerate(['end_effector_left', 'end_effector_right']):
        torso_pose = np.linalg.inv(transforms['torso'])@transforms[name]
        np.testing.assert_allclose(torso_pose[:3, 3], poses[i, :3], atol=2e-7)
        error = (Rotation.from_matrix(torso_pose[:3, :3])
                 * Rotation.from_quat(poses[i, 3:], scalar_first=True).inv()).magnitude()
        assert error < 1e-5  # MJCF text serialization of the calibrated EE rotation.
