import numpy as np
import pytest

from lerobot.datasets.igris_schema import MOTOR_NAMES, SDK_UPPER_BODY_INDICES, TORQUE_NAMES
from lerobot.utils.feature_utils import build_dataset_frame


@pytest.mark.parametrize("key,names", [("joint_tau_est_Nm", TORQUE_NAMES), ("motor_tau_est_Nm", MOTOR_NAMES)])
def test_named_torque_uses_sdk_array_not_position_values(key, names):
    feature = f"observation.{key}"
    features = {feature: {"dtype": "float32", "shape": (17,), "names": list(reversed(names))}}
    values = {key: np.arange(31, dtype=np.float32) + 100}
    values.update(dict.fromkeys(names, -500))
    frame = build_dataset_frame(features, values, "observation")
    np.testing.assert_array_equal(frame[feature], np.array(SDK_UPPER_BODY_INDICES)[::-1] + 100)


@pytest.mark.parametrize("bad", [np.zeros(17), np.full(31, np.nan)])
def test_named_torque_rejects_invalid_sdk_array(bad):
    features = {"observation.joint_tau_est_Nm": {"dtype": "float32", "shape": (17,), "names": TORQUE_NAMES}}
    with pytest.raises(ValueError, match="finite 31D SDK torque"):
        build_dataset_frame(features, {"joint_tau_est_Nm": bad}, "observation")


def test_generic_named_position_vector_keeps_name_lookup():
    features = {"observation.state": {"dtype": "float32", "shape": (2,), "names": ["right.pos", "left.pos"]}}
    frame = build_dataset_frame(features, {"left.pos": 1.0, "right.pos": 2.0}, "observation")
    np.testing.assert_array_equal(frame["observation.state"], [2.0, 1.0])
