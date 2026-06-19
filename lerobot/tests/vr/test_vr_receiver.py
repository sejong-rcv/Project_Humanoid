import numpy as np
import pytest

pytest.importorskip("zmq")

from lerobot.vr.vr_receiver import VRReceiver, VRReceiverConfig


def test_receiver_connects_and_returns_decoded_frame(vr_publisher):
    pub = vr_publisher(port=5561, width=64, height=48)
    receiver = VRReceiver(VRReceiverConfig(address="127.0.0.1", port=5561, warmup_s=3.0))
    receiver.connect()
    try:
        assert receiver.is_connected
        # Resolution auto-detected from the first frame.
        assert (receiver.height, receiver.width) == (48, 64)

        frame = receiver.get_latest(timeout_ms=2000)
        assert frame.image_rgb.shape == (48, 64, 3)
        assert frame.image_rgb.dtype == np.uint8
        mean = frame.image_rgb.reshape(-1, 3).mean(axis=0)
        assert mean[0] > mean[1] > mean[2]  # RGB order preserved
        assert set(frame.pose_values) >= {"left_ee.x", "right_ee.y", "left_ee.gripper"}
        assert frame.pose_values["left_ee.gripper"] == 0.0
        assert frame.seq is not None
    finally:
        receiver.disconnect()
        assert not receiver.is_connected


def test_get_latest_raises_timeout_when_no_publisher():
    receiver = VRReceiver(VRReceiverConfig(address="127.0.0.1", port=5562, warmup_s=0.5))
    with pytest.raises(ConnectionError):
        receiver.connect()  # no publisher -> warmup yields no frame
