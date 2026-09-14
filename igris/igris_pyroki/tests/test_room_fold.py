import numpy as np
import importlib.util
from pathlib import Path


def load_module(name):
    path = Path(__file__).parents[1]/'experiments'/(name+'.py')
    assert path.exists(), 'fold path probe not implemented'
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_shoulder_first_preserves_fixed_joints_and_samples_both_segments():
    module = load_module('check_room_fold')
    q = np.linspace(-.01, .01, 31)
    path = module.fold_path(q, 60, -60, 'shoulder_first')
    np.testing.assert_array_equal(path[0], q)
    fixed = np.array([i for i in range(31) if i not in (15,18,22,25)])
    np.testing.assert_array_equal(path[:,fixed], np.broadcast_to(q[fixed], path[:,fixed].shape))
    np.testing.assert_allclose(path[-1,[15,18,22,25]], np.radians([60,-60,60,-60]))
    assert np.max(np.abs(np.diff(path,axis=0))) <= np.radians(.5)+1e-12
    first_elbow = np.flatnonzero(np.abs(path[:,18]-q[18])>1e-10)[0]
    np.testing.assert_allclose(path[first_elbow-1,[15,22]], np.radians([60,60]))


def test_invalid_start_cannot_be_hidden_by_valid_fold_endpoint():
    module = load_module('check_room_fold')
    result = module.summarize_clearances([
        dict(self_m=-.001, environment_m=.03),
        dict(self_m=.008, environment_m=.04)])
    assert result['endpoint_pass']
    assert not result['sampled_path_pass']
    assert result['first_blocked_sample'] == 0
