"""ACT model subsets retain the six-sensor source slots without connecting DDS."""

import copy
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
from test_ros2_bundle import bundle, header

from lerobot.robots.igris_c.act_runtime import make_sensors
from lerobot.utils.ros2_sensor import Ros2SensorConfig


@pytest.mark.parametrize("front,source,slot", [("head_cam", "gopro", 2), ("realsense", "realsense", 3)])
def test_act_selects_front_camera_and_keeps_tactile_mapping(front, source, slot):
    cfg = {
        "ros2_bundle": {"topic": "/sensors/bundle6", "bundle_message_type": "five_sensor_msgs/msg/CameraTactileBundle6"},
        "cameras": {
            name: {"type": "ros2", "topic": f"/sensors/{sensor}/image_raw/compressed", "width": 8, "height": 6, "fps": 15}
            for name, sensor in ((front, source), ("left_cam", "usb_camera_0"), ("right_cam", "usb_camera_1"))
        },
        "tactile": {"tactile_left": {"topic": "/sensors/tactile_1/pressure"},
                    "tactile_right": {"topic": "/sensors/tactile_0/pressure"}},
    }
    contract = SimpleNamespace(fps=15, policy_type="act", images={
        **dict.fromkeys(cfg["cameras"], (6, 8, 3)),
        "tactile_left_heatmap": (80, 320, 3), "tactile_right_heatmap": (80, 320, 3),
    })
    _, _, receiver = make_sensors(cfg, contract)
    assert receiver.camera_features[front] == slot
    assert receiver.tactile_features == {"tactile_left": 1, "tactile_right": 0}
    assert not receiver.is_connected
    message = bundle()
    realsense = copy.deepcopy(message.images[0])
    realsense.header = header("realsense", 1_005_000_000)
    message.images.append(realsense)
    message.span_ns = 5_000_000
    for camera, image in zip(receiver.cameras, message.images, strict=True):
        frame = cv2.imdecode(np.frombuffer(image.data, np.uint8), cv2.IMREAD_COLOR)
        ok, encoded = cv2.imencode(".jpg", cv2.resize(frame, (camera.width, camera.height)))
        assert ok
        image.data = encoded.tobytes()
    for pressure, value in zip(message.pressures, (.25, .75), strict=True):
        pressure.data = np.full((12, 32), value, "<f4").tobytes()
    data = receiver.decode(message)
    receiver.subscription.get = Mock(return_value=(data, 10.0))
    diagnostics = {}
    images, pressures, _ = receiver.read(diagnostics=diagnostics)
    assert set(images) == set(cfg["cameras"])
    assert diagnostics["sensors"][front]["source"] == source
    assert diagnostics["sensors"]["tactile_left_heatmap"]["source"] == "tactile_1"
    np.testing.assert_array_equal(images[front], data["images"][slot])
    np.testing.assert_allclose(pressures["tactile_left"][0], .75)
    np.testing.assert_allclose(pressures["tactile_right"][0], .25)
    with pytest.raises(ValueError, match="Repeated"):
        receiver.decode(message)
    message.images.pop()
    with pytest.raises(ValueError, match="images"):
        receiver.decode(message)


def test_unknown_bundle_message_type_is_rejected():
    with pytest.raises(ValueError, match="Unsupported"):
        Ros2SensorConfig(topic="/sensors/bundle6", bundle_message_type="unknown/Bundle")
