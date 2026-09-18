"""Check the two frame/ordering hazards that affect native SDK deployment."""
import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    "slow_policy_runtime", Path(__file__).parents[1]/"scripts"/"slow_policy_runtime.py")
runtime = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runtime)


def test_native_ankle_profile_preserves_other_gains_and_rejects_unknown_contract():
    kp, kd = np.full(31, 30.), np.full(31, 3.)
    slots = [7, 8, 13, 14]
    kp[slots], kd[slots] = [93.373568, 77.634366]*2, [14.863025, 12.355893]*2
    mapped_kp, mapped_kd = runtime.map_vendor_ankle_gains(kp, kd)
    np.testing.assert_allclose(mapped_kp[slots], [56.0487, 56.0572]*2)
    np.testing.assert_allclose(mapped_kd[slots], [8.92108, 8.92244]*2)
    other = [i for i in range(31) if i not in slots]
    np.testing.assert_array_equal(mapped_kp[other], kp[other])
    np.testing.assert_array_equal(mapped_kd[other], kd[other])
    assert kp[7] == 93.373568  # Caller input is unchanged.
    kp[7] = 100.
    try:
        runtime.map_vendor_ankle_gains(kp, kd)
    except ValueError:
        pass
    else:
        raise AssertionError("Unvalidated gains must not use this profile")


def test_history_repeats_first_sample_and_groups_by_term():
    history = runtime.ObservationHistory()
    first = np.arange(58, dtype=np.float32)
    second = first+100
    seeded = history.push(first)
    result = history.push(second)
    offset, frame_offset = 0, 0
    for size in runtime.TERM_SIZES:
        np.testing.assert_array_equal(seeded[offset:offset+size], first[frame_offset:frame_offset+size])
        np.testing.assert_array_equal(seeded[offset+size:offset+2*size], first[frame_offset:frame_offset+size])
        np.testing.assert_array_equal(result[offset:offset+size], first[frame_offset:frame_offset+size])
        np.testing.assert_array_equal(result[offset+size:offset+2*size], second[frame_offset:frame_offset+size])
        offset += 2*size
        frame_offset += size
    assert result.shape == (116,)


def test_vendor_y90_imu_mount_converts_orientation_and_gyro():
    mount = np.array([np.sqrt(.5),0,np.sqrt(.5),0])
    # Body yaw +90 deg, sensor rigidly mounted +90 deg about body Y.
    body = np.array([np.sqrt(.5),0,0,np.sqrt(.5)])
    sensor = runtime.quat_multiply(body,mount)
    quat, gyro = runtime.torso_imu(sensor, [1,2,3], mount)
    np.testing.assert_allclose(quat,body,atol=1e-12)
    np.testing.assert_allclose(gyro,[3,2,-1],atol=1e-12)
    np.testing.assert_allclose(runtime.gravity_in_body(quat),[0,0,-1],atol=1e-7)
