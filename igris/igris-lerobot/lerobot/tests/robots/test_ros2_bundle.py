"""CameraTactileBundle decoding and synchronized viewer checks; no robot transport."""

import copy
import heapq
import queue
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

from lerobot.cameras.ros2 import Ros2CameraConfig
from lerobot.robots.igris_c.ros2_tactile import Ros2TactileConfig
from lerobot.utils.ros2_bundle import Ros2Bundle
from lerobot.utils.ros2_sensor import Ros2SensorConfig


def header(name, ns):
    sec, nanosec = divmod(ns, 1_000_000_000)
    return SimpleNamespace(frame_id=name, stamp=SimpleNamespace(sec=sec, nanosec=nanosec))


def bundle(sequence=1, ns=1_000_000_000):
    images = []
    for i, name in enumerate(("usb_camera_0", "usb_camera_1", "gopro")):
        bgr = np.full((6, 8, 3), (10 + i, 50, 200), np.uint8)
        ok, data = cv2.imencode(".jpg", bgr)
        assert ok
        images.append(
            SimpleNamespace(header=header(name, ns + i * 1_000_000), format="jpeg", data=data.tobytes())
        )
    pressures = [
        SimpleNamespace(
            header=header(f"tactile_{i}", ns + (3 + i) * 1_000_000),
            height=12,
            width=32,
            step=128,
            encoding="32FC1",
            is_bigendian=False,
            data=np.full((12, 32), 0.5, "<f4").tobytes(),
        )
        for i in range(2)
    ]
    return SimpleNamespace(
        header=header("sensor_bundle", ns),
        sequence=sequence,
        reference_sensor="usb_camera_0",
        span_ns=4_000_000,
        images=images,
        pressures=pressures,
    )


def receiver(offsets=None):
    cameras = [
        Ros2CameraConfig(topic=f"/sensors/{name}/image_raw/compressed", width=8, height=6)
        for name in ("usb_camera_0", "usb_camera_1", "gopro")
    ]
    pads = [Ros2TactileConfig(topic=f"/sensors/tactile_{i}/pressure") for i in range(2)]
    config = Ros2SensorConfig(topic="/sensors/bundle", bundle_time_offsets_ms=offsets or {})
    return Ros2Bundle(config, cameras, pads)


class BundleTest(unittest.TestCase):
    def test_native_eight_rows_survive_five_and_six_sensor_bundles(self):
        for six in (False, True):
            with self.subTest(six=six):
                message = bundle()
                cameras = [Ros2CameraConfig(topic=f"/sensors/{name}/image_raw/compressed", width=8, height=6)
                           for name in ("usb_camera_0", "usb_camera_1", "gopro")]
                if six:
                    image = copy.deepcopy(message.images[0])
                    image.header = header("realsense", 1_003_000_000)
                    message.images.append(image)
                    cameras.append(Ros2CameraConfig(topic="/sensors/realsense/image_raw/compressed", width=8, height=6))
                expected = []
                for index, pressure in enumerate(message.pressures):
                    values = np.linspace(.1 + index * .1, .7 + index * .1, 8 * 32, dtype="<f4").reshape(8, 32)
                    pressure.height, pressure.data = 8, values.tobytes()
                    expected.append(values)
                config = Ros2SensorConfig(
                    topic="/sensors/bundle6" if six else "/sensors/bundle",
                    bundle_message_type="five_sensor_msgs/msg/CameraTactileBundle" + ("6" if six else ""),
                )
                rx = Ros2Bundle(config, cameras, [Ros2TactileConfig(topic=f"/sensors/tactile_{i}/pressure") for i in range(2)])
                rx.subscription._callback(message)
                _, pressure, _ = rx.read(wait_s=0)
                for index, values in enumerate(expected):
                    np.testing.assert_array_equal(pressure[f"tactile_{index}"][0], values)

    def test_monitor_tactile_uses_same_bundle_without_entering_model_inputs(self):
        from lerobot.robots.igris_c.act_runtime import observe

        rx = receiver()
        rx.camera_features = {"head_cam": 2}
        rx.tactile_features = {}
        data = rx.decode(bundle())
        rx.subscription.get = Mock(return_value=(data, 1.0))
        contract = SimpleNamespace(images={"head_cam": (6, 8, 3)}, observation=Mock(return_value={"model": True}))
        backend = SimpleNamespace(
            snapshot=lambda: {"joint_q": np.zeros(31), "ages_s": {"lowstate": .01}}, clock=lambda: 1.02
        )
        monitor = {"old": np.zeros(1)}
        observation, stamp = observe(backend, {}, {}, contract, bundle=rx, preview_images=monitor)
        self.assertEqual(observation, {"model": True})
        self.assertEqual(stamp, 1.0)
        self.assertEqual(set(contract.observation.call_args.args[1]), {"head_cam"})
        self.assertEqual(set(monitor), {
            "observation.images.tactile_left_heatmap", "observation.images.tactile_right_heatmap"
        })
        self.assertTrue(all(image.shape == (80, 320, 3) and image.dtype == np.uint8 for image in monitor.values()))
        rx.subscription.get.assert_called_once()
        self.assertEqual(rx.tactile_features, {})

    def test_calibration_selects_older_usb_frame_without_rewriting_original_stamps(self):
        message = bundle()
        message.images[1].header = header("usb_camera_1", 911_000_000)
        message.span_ns = 93_000_000
        data = receiver({"usb_camera_1": 90}).decode(message)
        self.assertEqual(data["span_ns"], 93_000_000)
        self.assertEqual(data["aligned_span_ns"], 4_000_000)
        self.assertEqual(message.images[1].header.stamp.nanosec, 911_000_000)
        with self.assertRaises(ValueError):
            receiver().decode(message)

    def test_mismatched_calibration_rejects_nominally_close_read_timestamps(self):
        with self.assertRaises(ValueError):
            receiver({"usb_camera_1": 90}).decode(bundle())

    def test_invalid_calibration_rejected_before_connecting(self):
        for offsets in ({"missing": 90}, {"usb_camera_1": float("nan")},
                        {"usb_camera_1": True}, {"usb_camera_1": 400}):
            with self.subTest(offsets=offsets), self.assertRaises(ValueError):
                receiver(offsets)

    def test_all_five_inputs_come_from_one_bundle_with_crop_and_rgb(self):
        rx = receiver()
        data = rx.decode(bundle())
        self.assertEqual(data["sequence"], 1)
        self.assertEqual(len(data["images"]), 3)
        np.testing.assert_allclose(data["images"][0][0, 0], [200, 50, 10], atol=2)
        for raw, visual in data["pressures"]:
            self.assertEqual(raw.shape, (8, 32))
            np.testing.assert_allclose(raw, 0.5)
            np.testing.assert_allclose(visual, 0.1)
        self.assertEqual(rx.subscription.message_name, "five_sensor_msgs/msg/CameraTactileBundle")
        self.assertFalse(rx.subscription.reliable)

    def test_reject_wrong_order_span_reference_duplicates_and_partial_bundle(self):
        mutations = [
            lambda m: setattr(m.images[0].header, "frame_id", "usb_camera_1"),
            lambda m: setattr(m, "span_ns", 40_000_001),
            lambda m: setattr(m, "span_ns", 1),
            lambda m: setattr(m, "reference_sensor", "missing"),
            lambda m: setattr(m.header.stamp, "nanosec", 1),
            lambda m: m.images.pop(),
        ]
        for mutate in mutations:
            with self.subTest(mutate=mutate):
                message = bundle()
                mutate(message)
                with self.assertRaises(ValueError):
                    receiver().decode(message)
        rx = receiver()
        rx.decode(bundle())
        for message in (bundle(), bundle(2), bundle(1, 2_000_000_000)):
            with self.assertRaises(ValueError):
                rx.decode(message)

    def test_invalid_right_pad_does_not_advance_left_ema(self):
        rx = receiver()
        bad = copy.deepcopy(bundle())
        bad.pressures[1].encoding = "mono8"
        with self.assertRaises(ValueError):
            rx.decode(bad)
        data = rx.decode(bundle())
        for _, visual in data["pressures"]:
            np.testing.assert_allclose(visual, 0.1)

    def test_viewer_defaults_to_bundle_and_15hz_deadlines(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples/igris"))
        import port_visualizer as pv

        args = pv.parse_args([])
        self.assertEqual(args.ros2_input, "bundle")
        self.assertEqual(args.bundle_topic, "/sensors/bundle")
        deadline = 10.0
        for i in range(1, 31):
            deadline = pv.next_view_tick(deadline, deadline + 0.005)
            self.assertAlmostEqual(deadline, 10 + i / 15)
        self.assertGreater(pv.next_view_tick(deadline, deadline + 1), deadline + 1)

    def test_viewer_displays_new_15hz_bundles_without_an_extra_frame_wait(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples/igris"))
        import port_visualizer as pv

        app = pv.App.__new__(pv.App)
        app.closing, app.bundle_mode = False, True
        app.next_tick = app.last_scan = 10.0
        app.displayed_bundle = None
        app.scan_results = queue.Queue()
        app.args = SimpleNamespace(bundle_topic="/sensors/bundle")
        app.bundle = SimpleNamespace(lock=threading.RLock(), sequence=0, span_ns=0, aligned_span_ns=0)
        app.footer, app.summary, app.root = Mock(), Mock(), Mock()
        now, timers, receipts = [10.0], [], {}
        drawn = [{} for _ in range(5)]

        def refresh(index):
            sequence = app.bundle.sequence
            if sequence and sequence not in drawn[index]:
                drawn[index][sequence] = now[0]
            return True

        app.panels = [SimpleNamespace(refresh=lambda i=i: refresh(i)) for i in range(5)]
        app.root.after.side_effect = lambda ms, fn: heapq.heappush(timers, (now[0] + ms / 1000, fn))
        with patch.object(pv.time, "monotonic", side_effect=lambda: now[0]):
            app.tick()
            for sequence in range(1, 31):
                at = 10 + (sequence - 1) / 15 + .005
                while timers[0][0] <= at:
                    now[0], callback = heapq.heappop(timers)
                    callback()
                app.bundle.sequence = sequence
                receipts[sequence] = at
            while timers[0][0] <= at + .1:
                now[0], callback = heapq.heappop(timers)
                callback()
        self.assertEqual(set(drawn[0]), set(receipts))
        self.assertTrue(all(panel == drawn[0] for panel in drawn))
        self.assertLess(max(drawn[0][seq] - at for seq, at in receipts.items()), .011)

    def test_bundle_panels_report_arrival_rate_independently_of_render_work(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples/igris"))
        import port_visualizer as pv

        now = [10.0]
        with patch.object(pv.time, "perf_counter", side_effect=lambda: now[0]):
            views = [pv.Stream(None, None, i) for i in range(5)]
            for frame in range(40):
                received = 10 + frame / 15
                for i, view in enumerate(views):
                    now[0] = received + (i * .006 if frame % 2 else 0)
                    view.publish(None, received)
                self.assertEqual(len({round(view.fps, 6) for view in views}), 1)
        self.assertAlmostEqual(views[0].fps, 15.0, places=6)
        self.assertTrue(all(view.count == 40 for view in views))


if __name__ == "__main__":
    unittest.main()
