import numpy as np
import pytest

from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.solver import BimanualIK


def test_elbow_iteration_budget_is_forwarded_to_optimizer(monkeypatch):
    import jax
    import jax.numpy as jnp
    import igris_pyroki.solver as module
    from dataclasses import replace
    ik = BimanualIK()
    start = ik.default_configuration()
    hands = ik.forward(start)
    received = []
    # Keep cost construction real; intercept only the expensive optimizer boundary.
    class Problem:
        def __init__(self, *, costs, variables):
            self.variable = variables[0]
        def analyze(self):
            return self
        def solve(self, **kwargs):
            received.append(kwargs.get('termination'))
            return kwargs['initial_vals']
    monkeypatch.setattr(module.jaxls, 'LeastSquaresProblem', Problem)
    for budget in (8, 32):
        config = replace(ik.config, elbow_max_iterations=budget)
        with jax.disable_jit():
            module._solve_elbow_outward_jax(ik.robot, ik.collision,
                jnp.asarray([hands.left.wxyz, hands.right.wxyz]),
                jnp.asarray([hands.left.position, hands.right.position]),
                jnp.asarray(ik._target_indices), jnp.asarray(ik._elbow_link_indices),
                jnp.asarray([.3, .3]), jnp.asarray(ik.to_pyroki(start)),
                jnp.asarray(ik._rest_weights), config)
    assert [item.max_iterations for item in received] == [8, 32]


def test_hybrid_budget_only_changes_detour_optimizer():
    import jax
    from igris_pyroki.hybrid_approach import HybridPalmApproach
    ik = BimanualIK()
    planner = HybridPalmApproach(ik, max_iterations=16, device=jax.devices('cpu')[0])
    assert planner.gpu_ik.config.elbow_max_iterations == 16
    assert ik.config.elbow_max_iterations == 100
    assert planner.gpu_ik.config.collision_margin_m == ik.config.collision_margin_m
    for invalid in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match='max_iterations'):
            HybridPalmApproach(ik, max_iterations=invalid, device=jax.devices('cpu')[0])


def test_batch_returns_unclipped_candidates_without_per_lane_result_checks(monkeypatch):
    import igris_pyroki.hybrid_approach as module
    ik = BimanualIK()
    start = ik.default_configuration()
    hands = ik.forward(start)
    batch_sizes = []
    def raw_batch(*args):
        seeds = np.array(args[7], copy=True)
        batch_sizes.append(len(seeds))
        seeds[:, ik.mapping.sdk_to_pyroki_indices[15]] = 100.0
        return seeds
    monkeypatch.setattr(module, '_batch_elbows', raw_batch)
    def forbidden(**kwargs):
        raise AssertionError('GPU must not run per-candidate result checks')
    monkeypatch.setattr(ik, '_build_result', forbidden)
    candidates = module.solve_elbow_batch(ik, [start]*16, hands, np.zeros((16, 2)))
    assert len(candidates) == 16
    assert batch_sizes == [8, 8]
    assert all(q.q_sdk[15] == 100.0 for q in candidates)


def test_candidate_count_keeps_existing_search_extent():
    from igris_pyroki.hybrid_approach import candidate_offsets
    for count in (8, 16, 32):
        offsets = candidate_offsets(count)
        assert len(offsets) == count
        assert offsets[0] == 0.01
        assert offsets[-1] == 0.08
        assert np.all(np.diff(offsets) > 0)
    for invalid in (0, 1, 2.5, True, 65):
        with pytest.raises(ValueError):
            candidate_offsets(invalid)


def test_gpu_candidate_cannot_bypass_fixed_joints_or_joint_limits():
    from igris_pyroki.hybrid_approach import validate_candidate
    ik = BimanualIK()
    start = ik.default_configuration()
    hands = ik.forward(start)
    for index, value in ((0, start.q_sdk[0]+0.1), (15, 100.0), (16, float('nan'))):
        q = start.q_sdk.copy()
        q[index] = value
        with pytest.raises(ValueError):
            validate_candidate(ik, start, q, hands)
    result = validate_candidate(ik, start, start.q_sdk, hands)
    assert result.success
    np.testing.assert_array_equal(result.configuration.q_sdk, start.q_sdk)
