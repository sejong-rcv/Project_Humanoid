import json

import numpy as np
import pytest

from igris_object_qp.endpoint_wrench import (
    EndpointWrenchEstimator,
    _shift_jacobian_to_tcp,
    _solve_wrench,
)


def balanced_jacobian():
    # The 0.1 reference length makes all six scaled singular values equal.
    jacobian = np.zeros((6, 7))
    jacobian[:, :6] = np.diag([1.0, 1.0, 1.0, 10.0, 10.0, 10.0])
    return jacobian


def test_scaled_damped_svd_recovers_wrench_from_joint_torque():
    jacobian = balanced_jacobian()
    expected = np.array([12.0, -8.0, 3.0, 0.7, -1.2, 0.4])
    tau = jacobian.T @ expected

    wrench, condition, residual, valid = _solve_wrench(jacobian, tau)

    np.testing.assert_allclose(wrench, expected, rtol=2e-6, atol=2e-6)
    assert condition == pytest.approx(1.0)
    assert residual < 2e-6
    assert valid


def test_tcp_shift_preserves_virtual_work_and_transports_moment():
    rng = np.random.default_rng(782)
    root_jacobian = rng.normal(size=(6, 7))
    offset = np.array([0.12, -0.04, 0.08])
    tcp_jacobian = _shift_jacobian_to_tcp(root_jacobian, offset)
    tcp_wrench = np.array([11.0, -2.0, 5.0, 0.3, -0.7, 1.1])
    root_wrench = np.r_[
        tcp_wrench[:3],
        tcp_wrench[3:] + np.cross(offset, tcp_wrench[:3]),
    ]
    dq = rng.normal(size=7)

    np.testing.assert_allclose(
        tcp_jacobian.T @ tcp_wrench, root_jacobian.T @ root_wrench, atol=1e-12
    )
    assert (tcp_jacobian.T @ tcp_wrench) @ dq == pytest.approx(
        tcp_wrench @ (tcp_jacobian @ dq), abs=1e-12
    )


def test_singular_pose_returns_finite_diagnostics_and_invalid():
    wrench, condition, residual, valid = _solve_wrench(
        np.zeros((6, 7)), np.arange(1.0, 8.0)
    )
    assert np.isfinite(wrench).all()
    assert np.isfinite(condition)
    assert np.isfinite(residual)
    np.testing.assert_array_equal(wrench, np.zeros(6))
    assert residual == pytest.approx(1.0)
    assert not valid


def test_estimate_contract_is_json_friendly_with_pure_kinematics():
    estimator = EndpointWrenchEstimator()
    estimator._contacts = np.array(
        [[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]] * 2
    )
    hands = np.array(
        [
            [1.0, 0.0, 0.0, 0.0, 0.2, 0.3, 0.4],
            [1.0, 0.0, 0.0, 0.0, -0.2, 0.3, 0.4],
        ]
    )
    side = balanced_jacobian()
    left = np.zeros((6, 14))
    right = np.zeros((6, 14))
    left[:, :7] = side
    right[:, 7:] = side
    estimator._linearize = lambda _q: (hands, (left, right))
    expected = np.array([4.0, -3.0, 2.0, 0.2, -0.1, 0.5])
    tau = np.zeros(31)
    tau[15:22] = side.T @ expected
    tau[22:29] = side.T @ -expected

    packet = estimator.estimate(np.zeros(31), tau)

    assert set(packet) == {
        "q",
        "tcp_position",
        "tcp_wxyz",
        "force",
        "moment",
        "condition",
        "residual",
        "valid",
    }
    assert np.asarray(packet["tcp_position"]).shape == (2, 3)
    assert np.asarray(packet["tcp_wxyz"]).shape == (2, 4)
    np.testing.assert_allclose(
        packet["force"], [expected[:3], -expected[:3]], rtol=2e-6
    )
    np.testing.assert_allclose(
        packet["moment"], [expected[3:], -expected[3:]], rtol=2e-6
    )
    assert packet["valid"] == [True, True]
    json.dumps(packet, allow_nan=False)


@pytest.mark.parametrize(
    ("q", "tau"),
    [
        (np.zeros(30), np.zeros(31)),
        (np.zeros((31, 1)), np.zeros(31)),
        (np.r_[np.zeros(30), np.nan], np.zeros(31)),
        (np.zeros(31), np.r_[np.zeros(30), np.inf]),
        (np.zeros(31), ["bad"] * 31),
    ],
)
def test_estimate_rejects_invalid_inputs_before_loading_pyroki(q, tau):
    estimator = EndpointWrenchEstimator()
    with pytest.raises(ValueError, match="finite shape"):
        estimator.estimate(q, tau)
    assert not estimator._initialized


@pytest.mark.skipif(
    __import__("os").environ.get("IGRIS_RUN_ENDPOINT_FK") != "1",
    reason="set IGRIS_RUN_ENDPOINT_FK=1 for the optional JAX/PyRoki compile smoke",
)
def test_actual_cpu_fk_smoke():
    estimator = EndpointWrenchEstimator()
    packet = estimator.estimate(np.zeros(31), np.zeros(31))
    assert np.asarray(packet["tcp_position"]).shape == (2, 3)
    assert np.asarray(packet["tcp_wxyz"]).shape == (2, 4)
    assert np.isfinite(np.asarray(packet["force"])).all()
    assert np.isfinite(packet["condition"]).all()
    assert np.isfinite(packet["residual"]).all()
    json.dumps(packet, allow_nan=False)
