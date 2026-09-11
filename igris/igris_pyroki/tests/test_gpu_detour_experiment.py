"""Experimental batched IK must preserve each independent seed/target."""
import numpy as np


def test_batched_candidates_match_independent_elbow_solves():
    from experiments.gpu_detour_probe import solve_elbow_batch
    from igris_pyroki.solver import BimanualIK

    ik = BimanualIK()
    start = ik.default_configuration()
    hands = ik.forward(start)
    targets = ik.elbow_outward_coordinates(start) + np.array([[0.01], [0.03]])
    expected = []
    for target in targets:
        ik.reset(start)
        expected.append(ik.solve_with_elbow_outward_targets(start, hands.left, hands.right, target))
    saved = ik._last_q.copy()
    actual = solve_elbow_batch(ik, [start, start], hands, targets)
    assert len(actual) == 2
    for a, b in zip(actual, expected):
        assert a.success == b.success
        np.testing.assert_allclose(a.configuration.q_sdk, b.configuration.q_sdk, atol=2e-4, rtol=0)
    # Offline batch evaluation must not leave a random candidate as warm state.
    np.testing.assert_array_equal(ik._last_q, saved)
