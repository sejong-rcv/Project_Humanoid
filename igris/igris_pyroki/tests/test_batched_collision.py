"""Compare path batching with the original scalar sampling contract."""
import math

import numpy as np
import pytest

from igris_pyroki.solver import BimanualIK


@pytest.fixture(scope="module")
def ik():
    return BimanualIK()


def test_batch_distances_match_scalar_and_updated_geometry(ik):
    q = ik.default_configuration().q_sdk
    rows = np.tile(q, (32, 1))
    rows[:, 16] += np.linspace(0, -0.6, 32)
    original = ik.collision_spheres
    try:
        for edited in (False, True):
            if edited:
                spheres = ik.collision_spheres
                spheres["torso"]["radii"][0] += 0.025
                ik.replace_collision_spheres(spheres)
            expected = np.array([ik.minimum_self_collision_distance(r) for r in rows])
            actual = ik._minimum_collision_distances_batch(rows)
            np.testing.assert_allclose(actual, expected, atol=2e-7, rtol=0)
    finally:
        ik.replace_collision_spheres(original)


@pytest.mark.parametrize("motion", [0.0, 0.05, -0.8])
def test_path_retains_scalar_first_block_and_last_safe(ik, motion):
    start = ik.default_configuration().q_sdk
    end = start.copy()
    end[16] += motion
    count = max(1, int(math.ceil(np.max(np.abs(end-start))/math.radians(0.5))))
    rows = [start + i/count * (end-start) for i in range(count+1)]
    distances = [ik.minimum_self_collision_distance(row) for row in rows]
    # Test normal clearance, start blocked, and a crossing within the path.
    for margin in (ik.config.collision_margin_m, max(distances)+0.001,
                   max(0.0, (min(distances)+max(distances))/2)):
        blocked = next((i for i, d in enumerate(distances) if d < margin), None)
        result = ik.check_self_collision_path(start, end, clearance_m=margin)
        checked = len(rows) if blocked is None else blocked+1
        assert result.collision_free == (blocked is None)
        assert result.checked_samples == checked
        assert result.first_blocked_fraction == (None if blocked is None else blocked/count)
        safe = len(rows)-1 if blocked is None else max(0, blocked-1)
        np.testing.assert_array_equal(result.last_safe_configuration.q_sdk, rows[safe])
        assert result.min_collision_distance_m == pytest.approx(min(distances[:checked]), abs=2e-7)
