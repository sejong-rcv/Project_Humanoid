import numpy as np

from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.constants import ARM_SDK_INDICES, FIXED_SDK_INDICES


def test_seed_bank_changes_shoulders_elbows_but_not_fixed_joints():
    from igris_pyroki.arm_multistart import arm_seed_bank
    q = RobotConfiguration(np.linspace(-.1, .1, 31))
    lower, upper = np.full(31, -.5), np.full(31, .5)
    seeds = arm_seed_bank(q, (lower, upper))
    assert len(seeds) >= 8
    assert len({s.q_sdk.tobytes() for s in seeds}) == len(seeds)
    for seed in seeds:
        np.testing.assert_array_equal(seed.q_sdk[FIXED_SDK_INDICES], q.q_sdk[FIXED_SDK_INDICES])
        assert np.all(seed.q_sdk[ARM_SDK_INDICES] >= -.5)
        assert np.all(seed.q_sdk[ARM_SDK_INDICES] <= .5)
    changes = np.stack([s.q_sdk - q.q_sdk for s in seeds])
    assert np.all(np.max(np.abs(changes[:, [15,16,17,18,22,23,24,25]]), axis=0) > .1)


def test_seeded_solve_tracks_target_without_mutating_reference():
    from igris_pyroki.arm_multistart import ArmMultistartIK, arm_seed_bank
    ik = ArmMultistartIK()
    q = ik.default_configuration()
    saved = q.q_sdk.copy()
    hands = ik.forward(q)
    seed = arm_seed_bank(q, ik.sdk_limits)[0]
    result = ik.solve_seeded(q, hands.left, hands.right, initial=seed)
    assert result.success, result.reasons
    np.testing.assert_array_equal(result.q_sdk[FIXED_SDK_INDICES], q.q_sdk[FIXED_SDK_INDICES])
    np.testing.assert_array_equal(q.q_sdk, saved)
    actual = ik.forward(result.configuration)
    assert np.linalg.norm(actual.left.position - hands.left.position) < .008
    assert np.linalg.norm(actual.right.position - hands.right.position) < .008
