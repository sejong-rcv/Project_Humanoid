"""Only synthetic ROS messages; no nodes, camera opens, or hardware control."""
import pytest
from sensor_msgs.msg import CompressedImage

from sensor_message_filters import MessageFilterMatcher
from sensor_sync_core import sync_options

BASE = 1_000_000_000
SENSORS = [
    {"name": name, "kind": "usb"}
    for name in ("usb_camera_0", "usb_camera_1", "gopro")
] + [{"name": f"tactile_{i}", "kind": "tactile"} for i in range(2)]


def test_corrected_matching_preserves_original_stamps_and_rejects_reuse():
    options = sync_options({"sensors": SENSORS, "sync": {"reference": "gopro"}})
    options["time_offsets_ms"] = {"usb_camera_1": 90}
    now = [1.09]
    matcher = MessageFilterMatcher(SENSORS, options, clock=lambda: now[0],
                                  wall_clock=lambda: BASE + round(now[0]*1e9),
                                  tactile_images=False)
    for s in SENSORS:
        ns = 2_000_000_000 if s["name"] == "usb_camera_1" else 2_090_000_000
        msg = CompressedImage()
        msg.header.frame_id = s["name"]
        msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(ns, 10**9)
        matcher.add(s["name"], msg, now[0], pressure=s["kind"] == "tactile")
    now[0] = 1.18
    emitted = matcher.poll(now[0])
    assert len(emitted) == 1
    anchor, samples = emitted[0]
    assert anchor == 2_090_000_000
    usb = next(s for s in samples if s.name == "usb_camera_1")
    assert usb.stamp == 2_000_000_000
    assert usb.image.header.stamp.nanosec == 0
    assert matcher.snapshot()["skew_max_ms"] == 0
    now[0] = 1.25
    assert matcher.poll(now[0]) == []


@pytest.mark.parametrize("offsets", [{"missing": 90}, {"usb_camera_1": float("nan")},
                                    {"usb_camera_1": True}, {"usb_camera_1": 500}])
def test_invalid_offsets_rejected(offsets):
    with pytest.raises(ValueError):
        sync_options({"sensors": SENSORS, "sync": {"time_offsets_ms": offsets}})
