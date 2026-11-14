"""Frame identity and receive-rate diagnostics without any ROS connections."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from lerobot.cameras.ros2 import Ros2Camera, Ros2CameraConfig
from lerobot.robots.igris_c.ros2_tactile import Ros2Tactile, Ros2TactileConfig
from lerobot.utils.ros2_bundle import Ros2Bundle, SENSOR_NAMES
from lerobot.utils.ros2_sensor import Ros2SensorConfig, Ros2Subscription


def header(ns, name="sensor"):
    sec, nanosec = divmod(ns, 1_000_000_000)
    return SimpleNamespace(frame_id=name, stamp=SimpleNamespace(sec=sec, nanosec=nanosec))


def jpeg(ns, name="camera"):
    pixels = np.full((6, 8, 3), 40, np.uint8)
    ok, encoded = cv2.imencode(".jpg", pixels)
    assert ok
    return SimpleNamespace(header=header(ns, name), format="jpeg", data=encoded.tobytes())


def pressure(ns, name="pressure"):
    return SimpleNamespace(header=header(ns, name), encoding="32FC1", height=12, width=32,
                           step=128, is_bigendian=False, data=np.full((12, 32), .5, "<f4").tobytes())


def bundle(sequence, ns):
    images = [jpeg(ns + i * 1_000_000, name) for i, name in enumerate(SENSOR_NAMES[:3])]
    pressures = [pressure(ns + (i + 3) * 1_000_000, name)
                 for i, name in enumerate(SENSOR_NAMES[3:])]
    return SimpleNamespace(header=header(ns, "bundle"), sequence=sequence,
                           reference_sensor=SENSOR_NAMES[0], span_ns=4_000_000,
                           images=images, pressures=pressures)


def bundle_receiver():
    cameras = [Ros2CameraConfig(topic=f"/{name}", width=8, height=6) for name in SENSOR_NAMES[:3]]
    pads = [Ros2TactileConfig(topic=f"/{name}") for name in SENSOR_NAMES[3:]]
    receiver = Ros2Bundle(Ros2SensorConfig(topic="/bundle"), cameras, pads)
    receiver.camera_features = {"left_cam": 0, "right_cam": 1, "head_cam": 2}
    receiver.tactile_features = {"tactile_left": 1, "tactile_right": 0}
    return receiver


class SensorDiagnosticsTest(unittest.TestCase):
    def test_identical_pixels_with_new_source_timestamps_are_new_frames(self):
        camera = Ros2Camera(Ros2CameraConfig(topic="/camera", width=8, height=6))
        identity = 1_793_587_000_123_456_789
        first, second = {}, {}
        camera._rx._callback(jpeg(identity))
        a, stamp_a = camera.async_read_with_timestamp(diagnostics=first)
        camera._rx._callback(jpeg(identity + 66_666_667))
        b, stamp_b = camera.async_read_with_timestamp(diagnostics=second)
        np.testing.assert_array_equal(a, b)
        self.assertNotEqual(first["frame_id"], second["frame_id"])
        self.assertEqual(first["frame_id"], str(identity))
        self.assertEqual(first["source_stamp_ns"], identity)
        self.assertEqual((first["receive_count"], second["receive_count"]), (1, 2))
        self.assertEqual(first["received_at"], stamp_a)
        self.assertEqual(second["received_at"], stamp_b)
        self.assertEqual(second["kind"], "camera")

    def test_repeated_or_old_source_does_not_refresh_identity_rate_or_age(self):
        clock = [10.]
        receiver = Ros2Subscription(Ros2SensorConfig(topic="/test", timeout_s=.1), "Image", lambda m: m.value)
        with patch("lerobot.utils.ros2_sensor.time.perf_counter", side_effect=lambda: clock[0]):
            receiver._callback(SimpleNamespace(header=header(100), value="first"))
            first = {}
            self.assertEqual(receiver.get(diagnostics=first), ("first", 10.))
            clock[0] = 10.05
            for stamp in (100, 99):
                receiver._callback(SimpleNamespace(header=header(stamp), value="duplicate"))
            again = {}
            self.assertEqual(receiver.get(diagnostics=again), ("first", 10.))
            self.assertEqual(again, first)
            clock[0] = 10.2
            receiver._callback(SimpleNamespace(header=header(100), value="still duplicate"))
            with self.assertRaises(TimeoutError):
                receiver.get(diagnostics={})

    def test_receive_events_count_arrivals_even_if_consumer_skips_frames(self):
        clock = [10.]
        receiver = Ros2Subscription(Ros2SensorConfig(topic="/test"), "Image", lambda m: m.value)
        with patch("lerobot.utils.ros2_sensor.time.perf_counter", side_effect=lambda: clock[0]):
            for i in range(4):
                clock[0] = 10. + i / 15
                receiver._callback(SimpleNamespace(header=header(i + 1), value=i))
            diagnostic = {}
            data, stamp = receiver.get(new=True, diagnostics=diagnostic)
        self.assertEqual(data, 3)
        self.assertEqual(diagnostic["receive_count"], 4)
        self.assertEqual(diagnostic["receive_events"], [10. + i / 15 for i in range(4)])
        self.assertEqual(diagnostic["received_at"], stamp)

    def test_bundle_diagnostics_match_consumed_frame_when_callback_already_advanced(self):
        receiver = bundle_receiver()
        old = receiver.decode(bundle(1, 1_000_000_000))

        def raced_get(wait_s, *, new, diagnostics):
            receiver.decode(bundle(2, 2_000_000_000))
            diagnostics.update(receive_count=1, receive_events=[10.], source="/bundle")
            return old, 10.

        receiver.subscription.get = raced_get
        diagnostic = {"old": True}
        images, pads, stamp = receiver.read(diagnostics=diagnostic)
        self.assertEqual(receiver.sequence, 2)
        self.assertEqual(diagnostic["bundle_sequence"], 1)
        self.assertEqual(diagnostic["mode"], "ros2_bundle")
        self.assertEqual(diagnostic["received_at"], stamp)
        self.assertNotIn("old", diagnostic)
        self.assertEqual(set(diagnostic["sensors"]), {*images, *(k + "_heatmap" for k in pads)})
        left = diagnostic["sensors"]["left_cam"]
        self.assertEqual(left["frame_id"], "1000000000")
        self.assertEqual(left["source"], "usb_camera_0")
        self.assertEqual(left["received_at"], 10.)
        tactile = diagnostic["sensors"]["tactile_left_heatmap"]
        self.assertEqual(tactile["frame_id"], "1004000000")
        self.assertEqual(tactile["source"], "tactile_1")
        self.assertEqual(tactile["kind"], "tactile")

    def test_new_bundle_with_repeated_sensor_timestamp_remains_rejected(self):
        receiver = bundle_receiver()
        receiver.decode(bundle(1, 1_000_000_000))
        with self.assertRaisesRegex(ValueError, "Repeated or out-of-order"):
            receiver.decode(bundle(2, 1_000_000_000))

    def test_individual_tactile_repeated_read_exposes_same_identity(self):
        sensor = Ros2Tactile(Ros2TactileConfig(topic="/pressure"))
        sensor._rx._callback(pressure(123_456_789))
        first, again = {}, {}
        a = sensor.get_with_timestamp(diagnostics=first)
        b = sensor.get_with_timestamp(diagnostics=again)
        self.assertEqual(first, again)
        self.assertEqual(first["frame_id"], "123456789")
        self.assertEqual(first["kind"], "tactile")
        self.assertEqual(first["received_at"], a[2])
        np.testing.assert_array_equal(a[0], b[0])


if __name__ == "__main__":
    unittest.main()
