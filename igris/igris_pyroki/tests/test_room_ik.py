import importlib.util
from pathlib import Path
import numpy as np
import pytest


def load_module(name):
    path = Path(__file__).parents[1] / 'experiments' / (name+'.py')
    assert path.exists(), f'{name} not implemented'
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_rotated_cylinder_is_enclosed_on_its_axis():
    capture = load_module('room_isaac_capture')
    assert capture.cylinder_box_size(.02, .7, 'Y') == [.04, .7, .04]


def test_palm_targets_have_opposed_x_and_correct_up_axes():
    module = load_module('check_room_ik')
    poses = module.pregrasp_matrices(np.eye(4), [.345, .23, .17], 1, .05)
    left, right = poses
    np.testing.assert_allclose(left[:3, 0], [0,-1,0])
    np.testing.assert_allclose(right[:3, 0], [0,1,0])
    np.testing.assert_allclose(left[:3, 1], [0,0,-1])
    np.testing.assert_allclose(right[:3, 1], [0,0,1])
    np.testing.assert_allclose(left[:3,3]+.125*left[:3,2], [0,.165,0])
    np.testing.assert_allclose(right[:3,3]+.125*right[:3,2], [0,-.165,0])


def test_batched_box_guard_detects_overlap_and_separation():
    module = load_module('check_room_ik')
    a = np.eye(4)[None]
    b = np.repeat(a, 2, axis=0)
    b[:,0,3] = [.75,1.25]
    gaps = module.box_gaps(a, np.ones((1,3)), b, np.ones((2,3)))
    np.testing.assert_allclose(gaps, [[-.25,.25]], atol=1e-8)


def test_folded_goal_seeds_retract_shoulders_without_changing_fixed_q():
    module = load_module('check_room_ik')
    reference = np.linspace(-.01,.01,31)
    seeds = module.folded_pregrasp_seeds(reference)
    assert len(seeds) >= 3
    fixed = [i for i in range(31) if i not in (0,15,18,22,25)]
    for seed in seeds:
        np.testing.assert_array_equal(seed[fixed],reference[fixed])
        assert 0 < seed[15] <= np.radians(60)
        np.testing.assert_allclose(seed[[18,25]],np.radians([-60,-60]))
    np.testing.assert_array_equal(reference,np.linspace(-.01,.01,31))
