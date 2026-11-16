import math
import os
from pathlib import Path

import numpy as np
import pytest

from igris_object_qp.walk_step_fk import FootKinematics


def actual_urdf():
    relative = Path("modules/igris_pyroki/src/igris_pyroki/data/igris_c_description/urdf/igris_c_rcv_hand_pelvis.urdf")
    candidates = [Path(os.environ.get("IGRIS_URDF", "")), Path.cwd() / relative]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    pytest.skip("actual packaged IGRIS-C URDF is not available")


@pytest.fixture(scope="module")
def fk():
    return FootKinematics(actual_urdf())


def matrix_quaternion(rotation):
    # Stable enough for the modest test rotations; returns wxyz.
    trace = np.trace(rotation)
    if trace > 0:
        s = math.sqrt(trace + 1.) * 2
        return np.array([s / 4, (rotation[2, 1] - rotation[1, 2]) / s,
                         (rotation[0, 2] - rotation[2, 0]) / s,
                         (rotation[1, 0] - rotation[0, 1]) / s])
    index = int(np.argmax(np.diag(rotation)))
    j, k = (index + 1) % 3, (index + 2) % 3
    q = np.empty(4)
    s = math.sqrt(1 + rotation[index, index] - rotation[j, j] - rotation[k, k]) * 2
    q[index + 1] = s / 4
    q[0] = (rotation[k, j] - rotation[j, k]) / s
    q[j + 1] = (rotation[j, index] + rotation[index, j]) / s
    q[k + 1] = (rotation[k, index] + rotation[index, k]) / s
    return q


def rz(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def test_actual_model_neutral_is_flat_and_sole_is_not_ankle(fk):
    q = np.zeros(31)
    imu = matrix_quaternion(fk._R_T_I)
    result = fk.sample(q, imu, 1.25)
    np.testing.assert_allclose(result.heights_m, (0., 0.), atol=1e-10)
    assert result.at == 1.25

    left, right = fk.raw_sole_positions(q)
    assert left.shape == right.shape == (4, 3)
    # Neutral ankle origins are around z=-0.819 m. The collision-derived sole
    # is another 0.071 m lower and has a real fore/aft and lateral footprint.
    assert np.min(left[:, 2]) < -.88
    assert np.ptp(left[:, 0]) > .19
    assert np.ptp(left[:, 1]) > .06


def test_leg_joint_change_changes_relative_sole_clearance(fk):
    q = np.zeros(31)
    imu = matrix_quaternion(fk._R_T_I)
    neutral = fk.sample(q, imu, 0.)
    q[6] = .25  # measured left knee pitch
    changed = fk.sample(q, imu, .1)
    assert neutral.heights_m == (0., 0.)
    assert max(changed.heights_m) > .005
    assert min(changed.heights_m) == pytest.approx(0.)


def test_waist_imu_consistency_and_global_yaw_invariance(fk):
    q = np.zeros(31)
    q[0:3] = (.31, -.12, .18)
    R_W_I = fk._pelvis_to_torso(q) @ fk._R_T_I
    base = fk.sample(q, matrix_quaternion(R_W_I), 0.)
    yawed = fk.sample(q, matrix_quaternion(rz(1.1) @ R_W_I), .1)
    np.testing.assert_allclose(base.heights_m, (0., 0.), atol=1e-10)
    np.testing.assert_allclose(yawed.heights_m, base.heights_m, atol=1e-10)


def test_custom_sole_points_are_supported():
    points = np.array([[-.1, -.04, -.08], [-.1, .04, -.08], [.1, -.04, -.08], [.1, .04, -.08]])
    model = FootKinematics(actual_urdf(), sole_points=points)
    left, right = model.raw_sole_positions(np.zeros(31))
    np.testing.assert_allclose(left - left.mean(axis=0), right - right.mean(axis=0))


@pytest.mark.parametrize(
    "q,imu,at",
    [
        (np.zeros(30), (1., 0., 0., 0.), 0.),
        (np.r_[np.zeros(30), np.nan], (1., 0., 0., 0.), 0.),
        (np.zeros(31), (0., 0., 0., 0.), 0.),
        (np.zeros(31), (1., 0., 0., 0.), float("nan")),
    ],
)
def test_invalid_sample_inputs(fk, q, imu, at):
    with pytest.raises(ValueError):
        fk.sample(q, imu, at)


def test_invalid_urdf_and_sole_points(tmp_path):
    with pytest.raises(ValueError):
        FootKinematics(tmp_path / "missing.urdf")
    with pytest.raises(ValueError):
        FootKinematics(actual_urdf(), sole_points=np.zeros((2, 2)))
    with pytest.raises(ValueError):
        FootKinematics(actual_urdf(), torso_to_imu_wxyz=(0., 0., 0., 0.))
