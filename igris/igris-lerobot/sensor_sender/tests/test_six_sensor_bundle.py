import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from five_sensor_msgs.msg import CameraTactileBundle6
from rclpy.serialization import deserialize_message, serialize_message

from sensor_dds import compressed_message, image_message, load_config, set_header
from sensor_igris_camera import ros_message
from sensor_sync import SyncReceiver, topics_for
from sensor_sync_core import stamp_ns

BASE = 1792068800_000000000


def test_six_sources_match_before_publish_and_keep_original_timestamps():
    config = load_config(Path(__file__).parents[1] / "sensors_six.yaml")
    now, sent = [0.0], []
    rx = SyncReceiver(config, sent.append, clock=lambda: now[0],
                      wall_clock=lambda: BASE + round(now[0] * 1e9))
    assert topics_for(config)["/sensors/bundle6"] == "five_sensor_msgs/msg/CameraTactileBundle6"
    sources = {}
    for sensor in config["sensors"]:
        name = sensor["name"]
        sources[name] = (image_message(np.full((sensor["rows"], sensor["cols"]), .25, np.float32), BASE, name, "32FC1")
                         if sensor["kind"] == "tactile" else
                         compressed_message(np.full((6, 8, 3), 100, np.uint8), BASE, name))

    def cycle(index, *, missing=False, skew=False):
        now[0] = index / 30 + .2
        for slot, (name, source) in enumerate(sources.items()):
            if name == "realsense" and missing:
                continue
            message = copy.deepcopy(source)
            offset = config["sync"]["time_offsets_ms"].get(name, 0) * 1e6
            stamp = BASE + round(now[0] * 1e9 - offset) + slot * 100_000
            if name == "realsense" and skew:
                stamp -= 500_000_000
            set_header(message, stamp, name)
            rx.receive(name, message, name.startswith("tactile"))
        now[0] += .002
        rx.tick()

    for i in range(10):
        cycle(i, missing=True)
    assert not sent
    for i in range(10, 70):
        cycle(i)
    assert 28 <= len(sent) <= 31
    previous = [0] * 6
    for original in sent:
        message = deserialize_message(serialize_message(original), CameraTactileBundle6)
        assert [m.header.frame_id for m in message.images] == ["usb_camera_0", "usb_camera_1", "gopro", "realsense"]
        stamps = [stamp_ns(m) for m in [*message.images, *message.pressures]]
        assert all(a > b for a, b in zip(stamps, previous))
        assert message.span_ns == max(stamps) - min(stamps)
        assert stamp_ns(message) == stamp_ns(message.images[2])
        previous = stamps
    assert rx.matcher.snapshot()["skew_max_ms"] <= 30
    count = len(sent)
    for i in range(70, 100):
        cycle(i, missing=True)
    assert count <= len(sent) <= count + 1  # A previously completed set may still be paced out.
    count = len(sent)
    for i in range(100, 110):
        cycle(i, skew=True)
    assert len(sent) == count


def test_native_dds_conversion_preserves_capture_stamp_and_jpeg():
    raw = SimpleNamespace(header=SimpleNamespace(sec=123, nanosec=456), format="jpeg", image_data=b"\xff\xd8abc")
    message = ros_message(raw, "realsense")
    assert stamp_ns(message) == 123_000000456
    assert bytes(message.data) == raw.image_data
    assert message.header.frame_id == "realsense"
    raw.header.nanosec = 1_000_000_000
    with pytest.raises(ValueError):
        ros_message(raw, "realsense")
