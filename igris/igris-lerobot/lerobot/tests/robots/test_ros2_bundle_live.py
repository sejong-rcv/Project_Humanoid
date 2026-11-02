"""Opt-in 15 Hz bundle publisher/GUI test on an isolated ROS domain."""

import os
import sys
import threading
import time
import unittest
from pathlib import Path

import cv2
import numpy as np


@unittest.skipUnless(os.environ.get("LEROBOT_TEST_ROS2_GUI") == "1", "requires isolated ROS2 and Xvfb")
class BundleLiveTest(unittest.TestCase):
    def test_bundle_wire_gui_stale_recovery_and_stop(self):
        import tkinter as tk

        import rclpy
        from ament_index_python.packages import get_package_prefix
        from five_sensor_msgs.msg import CameraTactileBundle
        from rclpy.qos import ReliabilityPolicy
        from sensor_msgs.msg import CompressedImage, Image

        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples/igris"))
        import port_visualizer as pv

        self.assertNotEqual(os.environ.get("ROS_DOMAIN_ID", "0"), "0")
        prefix = Path(get_package_prefix("five_sensor_msgs"))
        self.assertTrue((prefix / "share/five_sensor_msgs/msg/CameraTactileBundle.msg").is_file())
        rclpy.init(args=[])
        node = rclpy.create_node("test_bundle_publisher")
        pub = node.create_publisher(CameraTactileBundle, "/sensors/bundle", 1)
        args = pv.parse_args([])
        sources = pv.bundle_sources(args)
        message = CameraTactileBundle(reference_sensor="usb_camera_0", span_ns=93_000_000)
        message.header.frame_id = "sensor_bundle"
        images = []
        for source in sources[:3]:
            c = source.config
            ok, jpeg = cv2.imencode(".jpg", np.full((c.height, c.width, 3), (10, 50, 200), np.uint8))
            self.assertTrue(ok)
            images.append(CompressedImage(format="jpeg", data=jpeg.tobytes()))
        message.images = images
        message.pressures = [
            Image(
                height=12,
                width=32,
                step=128,
                encoding="32FC1",
                data=np.full((12, 32), value, "<f4").tobytes(),
            )
            for value in (0.2, 0.8)
        ]
        for name, sample in zip(pv.SENSOR_NAMES, [*message.images, *message.pressures], strict=True):
            sample.header.frame_id = name
        stop, pause = threading.Event(), threading.Event()

        def publish():
            deadline = time.monotonic()
            while not stop.is_set():
                deadline += 1 / 15
                if not pause.is_set():
                    message.sequence += 1
                    ns = time.time_ns()
                    message.header.stamp.sec, message.header.stamp.nanosec = divmod(ns, 1_000_000_000)
                    for i, sample in enumerate([*message.images, *message.pressures]):
                        sample.header.stamp.sec, sample.header.stamp.nanosec = divmod(
                            ns + i * 1_000_000 - (90_000_000 if i == 1 else 0), 1_000_000_000
                        )
                    pub.publish(message)
                stop.wait(max(0, deadline - time.monotonic()))

        thread = threading.Thread(target=publish)
        thread.start()
        app = pv.App(tk.Tk(), args)
        errors = []
        app.root.report_callback_exception = lambda *args: errors.append(str(args))
        ticks = []
        refresh = app.panels[0].refresh

        def timed_refresh():
            previous = app.panels[0].drawn
            live = refresh()
            if live and app.panels[0].drawn != previous:
                ticks.append(time.monotonic())
            return live

        app.panels[0].refresh = timed_refresh

        def pump(seconds):
            end = time.monotonic() + seconds
            while time.monotonic() < end:
                app.root.update()
                time.sleep(0.002)

        try:
            pump(6)
            self.assertEqual(errors, [])
            self.assertEqual(app.summary.cget("text"), "5 / 5 LIVE")
            self.assertEqual(pub.get_subscription_count(), 1)
            self.assertEqual(
                node.get_subscriptions_info_by_topic("/sensors/bundle")[0].qos_profile.reliability,
                ReliabilityPolicy.BEST_EFFORT,
            )
            with app.bundle.lock:
                frames = [p.stream.snapshot() for p in app.panels]
            self.assertEqual(len({f[1] for f in frames}), 1)
            self.assertEqual(len({f[2] for f in frames}), 1)
            self.assertTrue(all(13 < f[3] < 17 for f in frames), [f[3] for f in frames])
            self.assertAlmostEqual(frames[3][4], 0.2)
            self.assertAlmostEqual(frames[4][4], 0.8)
            self.assertTrue(all(p.photo is not None for p in app.panels))
            recent = [t for t in ticks if t >= ticks[-1] - 3]
            display_hz = (len(recent) - 1) / (recent[-1] - recent[0])
            self.assertTrue(14 < display_hz < 16, display_hz)
            print(
                {
                    "received_hz": frames[0][3],
                    "display_hz": display_hz,
                    "bundle_frames": frames[0][2],
                    "subscriptions": 1,
                }
            )
            if output := os.environ.get("LEROBOT_TEST_ROS2_SCREENSHOT"):
                from PIL import ImageGrab

                ImageGrab.grab().save(output)
            context = app.bundle.sensor.subscription._context
            pause.set()
            pump(0.8)
            self.assertEqual(app.summary.cget("text"), "0 / 5 LIVE")
            pause.clear()
            pump(0.5)
            self.assertEqual(app.summary.cget("text"), "5 / 5 LIVE")
            self.assertIs(app.bundle.sensor.subscription._context, context)
            app.panels[0].stop()
            pump(3.5)
            self.assertFalse(app.bundle.thread.is_alive())
            self.assertEqual(pub.get_subscription_count(), 0)
        finally:
            stop.set()
            thread.join(2)
            app.stop_all()
            if app.bundle:
                app.bundle.thread.join(12)
            app.close()
            node.destroy_node()
            rclpy.shutdown()


if __name__ == "__main__":
    unittest.main()
