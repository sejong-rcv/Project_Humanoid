import jax
import numpy as np
from igris_pyroki.solver import BimanualIK
from igris_pyroki.geometry import HandPoses


def test_fast_then_precise_fallback_and_fixed_joints():
    from igris_pyroki.fast_carry import FastCarryIK
    base = BimanualIK()
    ik = FastCarryIK(base)
    q = base.default_configuration()
    hands = base.forward(q)
    iterator = ik.solve_candidates(q, hands.left, hands.right)
    first = next(iterator)
    assert first.success, first.reasons
    assert ik.stats['precise_calls'] == 0
    # Even a valid endpoint can fail the external path gate. Asking for the
    # next candidate must run the precise solver from the original start.
    second = next(iterator)
    assert second.success
    assert ik.stats['precise_calls'] == 1
    np.testing.assert_array_equal(first.q_sdk[:15], q.q_sdk[:15])
    np.testing.assert_array_equal(second.q_sdk[29:], q.q_sdk[29:])


def test_batch_predictions_match_scalar_and_are_keyed_by_start_and_goal():
    from igris_pyroki.fast_carry import FastCarryIK
    base = BimanualIK()
    ik = FastCarryIK(base, batch_device=jax.devices('cpu')[0])
    q = base.default_configuration()
    h = base.forward(q)
    targets = [HandPoses(h.left.translated([0,0,.001]), h.right.translated([0,0,.001])),
               HandPoses(h.left.translated([0,0,.002]), h.right.translated([0,0,.002]))]
    expected = next(FastCarryIK(base).solve_candidates(q, targets[0].left, targets[0].right))
    ik.prepare_paths([(q, targets), (q, targets)])
    actual = next(ik.solve_candidates(q, targets[0].left, targets[0].right))
    assert ik.stats['cache_hits'] == 1
    np.testing.assert_allclose(actual.q_sdk, expected.q_sdk, atol=2e-5)
    # Reusing the same goal with a changed start must not hit the old entry.
    changed = q.q_sdk.copy(); changed[18] -= .01
    from igris_pyroki.configuration import RobotConfiguration
    next(ik.solve_candidates(RobotConfiguration(changed), targets[0].left, targets[0].right))
    assert ik.stats['cache_hits'] == 1


def test_nonfinite_fast_prediction_falls_back_without_becoming_a_candidate():
    from igris_pyroki.fast_carry import FastCarryIK
    base = BimanualIK()
    ik = FastCarryIK(base)
    q = base.default_configuration()
    h = base.forward(q)
    ik.cache[ik._key(q,h.left,h.right)] = np.full_like(base.to_pyroki(q), np.nan)
    result = next(ik.solve_candidates(q,h.left,h.right))
    assert result.success
    assert np.isfinite(result.q_sdk).all()
    assert ik.stats['precise_calls'] == 1
