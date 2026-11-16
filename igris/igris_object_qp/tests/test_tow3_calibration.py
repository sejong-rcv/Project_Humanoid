from dataclasses import replace

import numpy as np
import pytest
from igris_core import JOINT_POSITION_MIN, JOINT_POSITION_MAX
from igris_object_qp.tow3_calibration import (
    POSITIVE_INPUT_MAX_DEG, SHOULDER_PITCH_AXES, calibrate_tow3_shoulder_pitch,
    calibrate_tow3_shoulders,
)
from igris_object_qp.tow3_adapter import Tow3ObjectCommandAdapter
from tow3.transport import MasterArmSample


@pytest.mark.parametrize('fraction', [0., .25, .5, 1., 1.5])
def test_positive_pitch_mapping_and_saturation_without_mutating_raw(fraction):
    raw = np.linspace(-.2, .2, 31)
    raw[list(SHOULDER_PITCH_AXES)] = np.deg2rad(POSITIVE_INPUT_MAX_DEG)*fraction
    before = raw.copy()
    raw.setflags(write=False)
    q = calibrate_tow3_shoulder_pitch(raw)
    for axis in SHOULDER_PITCH_AXES:
        assert q[axis] == pytest.approx(min(np.deg2rad(55)*fraction, np.deg2rad(55), JOINT_POSITION_MAX[axis]))
    others = [i for i in range(31) if i not in SHOULDER_PITCH_AXES]
    np.testing.assert_array_equal(q[others], raw[others])
    np.testing.assert_array_equal(raw, before)


def test_negative_pitch_unchanged_and_mapping_continuous_monotone_at_zero():
    values = np.linspace(-.5, .8, 500)
    outputs = []
    for angle in values:
        raw = np.zeros(31); raw[[15,22]] = angle
        q = calibrate_tow3_shoulder_pitch(raw)
        if angle <= 0: np.testing.assert_array_equal(q, raw)
        outputs.append(q[[15,22]])
    assert (np.diff(outputs, axis=0) >= 0).all()
    for angle in (-1e-10, 0., 1e-10):
        raw = np.zeros(31); raw[[15,22]] = angle
        assert np.max(np.abs(calibrate_tow3_shoulder_pitch(raw))) < 6e-10


@pytest.mark.parametrize('angle,degrees', [(0.,0.), (.085,27.5), (.170,55.), (.340,55.)])
def test_user_confirmed_pitch_endpoint_in_radians(angle, degrees):
    raw = np.zeros(31)
    raw[[15,22]] = angle
    np.testing.assert_allclose(calibrate_tow3_shoulder_pitch(raw)[[15,22]],
                               np.deg2rad([degrees,degrees]), atol=1e-12)


@pytest.mark.parametrize('bad', [[0.]*30, [float('nan')]*31, [float('inf')]*31])
def test_invalid_inputs_rejected(bad):
    with pytest.raises(ValueError, match='31 finite'):
        calibrate_tow3_shoulder_pitch(bad)


def test_adapter_applies_mapping_once_per_raw_sample():
    raw = np.zeros(31); raw[[15,22]] = np.deg2rad(POSITIVE_INPUT_MAX_DEG)/2
    sample = MasterArmSample(sequence=1,received_ns=10_000_000_000,q31=raw,
        right_a_pressed=False,axes=np.zeros(6),buttons=(0,)*8)
    adapter = Tow3ObjectCommandAdapter()
    for i in range(2):
        out = adapter.consume(replace(sample,sequence=i+1,received_ns=10_000_000_000+i*10_000_000),now=10.+i*.01)
        np.testing.assert_allclose(np.asarray(out.command.q)[[15,22]], np.deg2rad([27.5,27.5]))
        np.testing.assert_allclose(np.asarray(out.command.q)[[16,23]], np.deg2rad([1,-1]))
    np.testing.assert_allclose(raw[[15,22]], np.deg2rad(POSITIVE_INPUT_MAX_DEG)/2)
    np.testing.assert_array_equal(raw[[16,23]], [0.,0.])


@pytest.mark.parametrize('fraction', [-.1, 0., .25, .5, 1., 1.5])
def test_roll_maps_inward_zero_to_1_and_preserves_outer_limits(fraction):
    raw = np.linspace(-.1,.1,31)
    raw[[18,25]] = -.1  # elbow flexion must be nonpositive in Core coordinates
    outer = np.array([JOINT_POSITION_MAX[16], -JOINT_POSITION_MIN[23]])
    raw[[16,23]] = outer * [1.,-1.] * fraction
    before = raw.copy()
    q = calibrate_tow3_shoulders(raw)
    expected = (np.deg2rad(1)+(outer-np.deg2rad(1))*np.clip(fraction,0,1))*[1.,-1.]
    np.testing.assert_allclose(q[[16,23]], expected)
    others = [i for i in range(31) if i not in (15,16,22,23)]
    np.testing.assert_array_equal(q[others], raw[others])
    np.testing.assert_array_equal(raw, before)
    np.testing.assert_array_equal(q[[15,22]], calibrate_tow3_shoulder_pitch(raw)[[15,22]])
    from igris_object_qp.core_limits import CoreArmLimits
    CoreArmLimits().validate(q)


def test_roll_is_mirrored_continuous_monotone_and_does_not_accumulate():
    results=[]
    for angle in np.linspace(-.1,3.3,401):
        raw=np.zeros(31);raw[[16,23]]=[angle,-angle]
        q=calibrate_tow3_shoulders(raw)
        np.testing.assert_array_equal(q,calibrate_tow3_shoulders(raw))
        assert q[16] == pytest.approx(-q[23])
        results.append(q[16])
    assert np.min(np.diff(results)) >= 0.
    # The clamp is continuous at the neutral and outer endpoints.
    for boundary in (0.,JOINT_POSITION_MAX[16]):
        raw=np.zeros(31);raw[16]=boundary-1e-9
        below=calibrate_tow3_shoulders(raw)[16]
        raw[16]=boundary+1e-9
        assert abs(calibrate_tow3_shoulders(raw)[16]-below)<2e-9
