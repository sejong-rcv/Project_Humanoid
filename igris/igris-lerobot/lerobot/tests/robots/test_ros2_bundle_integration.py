"""Atomic bundle inputs for recording and ACT; no robot transport or commands."""

import copy
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import draccus
import numpy as np
from test_ros2_bundle import bundle

from lerobot.cameras import CameraConfig
from lerobot.configs.dataset import DatasetRecordConfig
from lerobot.robots.camera_only import CameraOnly, CameraOnlyConfig
from lerobot.robots.igris_c import IgrisC, IgrisCConfig, IgrisCUmi, IgrisCUmiConfig
from lerobot.robots.igris_c.act_runtime import make_sensors, observe
from lerobot.robots.igris_c.ros2_tactile import Ros2TactileConfig
from lerobot.scripts.lerobot_record import RecordConfig
from lerobot.utils.ros2_bundle import Ros2Bundle
from lerobot.utils.ros2_sensor import Ros2SensorConfig


def settings():
    return {
        "ros2_bundle": {"topic": "/sensors/bundle", "timeout_s": 0.15},
        "cameras": {
            alias: {"type": "ros2", "topic": f"/sensors/{sensor}/image_raw/compressed",
                    "width": 8, "height": 6, "fps": 15}
            for alias, sensor in (("head_cam", "gopro"), ("right_cam", "usb_camera_1"),
                                  ("left_cam", "usb_camera_0"))
        },
        "tactile": {
            "right": {"topic": "/sensors/tactile_1/pressure"},
            "left": {"topic": "/sensors/tactile_0/pressure"},
        },
    }


def configs():
    cfg = settings()
    return {
        "ros2_bundle": draccus.decode(Ros2SensorConfig, cfg["ros2_bundle"]),
        "cameras": {k: draccus.decode(CameraConfig, v) for k, v in cfg["cameras"].items()},
        "tactile": {k: draccus.decode(Ros2TactileConfig, v) for k, v in cfg["tactile"].items()},
    }


def distinct_message():
    message = bundle()
    for pressure, value in zip(message.pressures, (0.25, 0.75), strict=True):
        values = np.full((12, 32), value, "<f4")
        values[:4] = 1  # Top four rows must not enter model/recorded raw values.
        pressure.data = values.tobytes()
    return message


class IntegrationTest(unittest.TestCase):
    def test_generic_rollout_cannot_label_bundle_frames_as_30hz(self):
        from lerobot.policies.act.configuration_act import ACTConfig
        from lerobot.rollout.configs import EpisodicStrategyConfig, RolloutConfig

        robot = IgrisCConfig(**configs())
        with self.assertRaisesRegex(ValueError, "15"):
            RolloutConfig(robot=robot, policy=ACTConfig(device="cpu"), fps=30)
        with self.assertRaisesRegex(ValueError, "15"):
            RolloutConfig(
                robot=robot, policy=ACTConfig(device="cpu"), fps=15,
                strategy=EpisodicStrategyConfig(),
                dataset=DatasetRecordConfig(repo_id="local/check", single_task="check", fps=30),
            )
        RolloutConfig(robot=robot, policy=ACTConfig(device="cpu"), fps=15)

    def test_names_are_mapped_by_source_not_dict_order_and_reads_are_unique(self):
        cfg = configs()
        receiver = Ros2Bundle.for_observation(cfg["ros2_bundle"], cfg["cameras"], cfg["tactile"])
        receiver.subscription._callback(distinct_message())
        images, pressure, stamp = receiver.read(wait_s=0)
        self.assertGreater(stamp, 0)
        np.testing.assert_allclose(images["head_cam"][0, 0], [200, 50, 12], atol=2)
        np.testing.assert_allclose(pressure["left"][0], .25)
        np.testing.assert_allclose(pressure["right"][0], .75)
        np.testing.assert_allclose(pressure["left"][1], .05)
        with self.assertRaises(TimeoutError):
            receiver.read(wait_s=0)  # Never duplicate a bundle to manufacture 15 Hz.

    def test_default_read_waits_for_delayed_fresh_bundle(self):
        cfg = configs()
        cfg["ros2_bundle"].timeout_s = 0.7
        receiver = Ros2Bundle.for_observation(cfg["ros2_bundle"], cfg["cameras"], cfg["tactile"])
        receiver.subscription._callback(distinct_message())
        _, _, first_stamp = receiver.read(wait_s=0)
        message = distinct_message()
        message.sequence += 1
        for sample in (message, *message.images, *message.pressures):
            sample.header.stamp.sec += 1
        timer = threading.Timer(0.55, receiver.subscription._callback, args=(message,))
        timer.start()
        try:
            _, _, stamp = receiver.read()
            self.assertGreater(stamp, first_stamp)
            self.assertEqual(receiver.sequence, message.sequence)
            with self.assertRaises(TimeoutError):
                receiver.read(wait_s=0)
        finally:
            timer.join()

    def test_mapping_rejects_unknown_duplicate_sources_and_domain_mismatch(self):
        for change in (
            lambda c: setattr(c["cameras"]["head_cam"], "topic", "/sensors/missing/image_raw/compressed"),
            lambda c: c["cameras"].update(other=copy.deepcopy(c["cameras"]["head_cam"])),
            lambda c: setattr(c["cameras"]["head_cam"], "domain_id", 232),
        ):
            cfg = configs()
            cfg["ros2_bundle"].domain_id = 0
            change(cfg)
            with self.assertRaises(ValueError):
                Ros2Bundle.for_observation(cfg["ros2_bundle"], cfg["cameras"], cfg["tactile"])

    def test_act_uses_one_bundle_and_never_reads_individual_topics(self):
        cfg = settings()
        images = dict.fromkeys(cfg["cameras"], (6, 8, 3))
        images.update({k + "_heatmap": (80, 320, 3) for k in cfg["tactile"]})
        contract = SimpleNamespace(images=images, fps=15, policy_type="act", observation=Mock(return_value={"ok": True}))
        cameras, tactile, receiver = make_sensors(cfg, contract)
        for camera in cameras.values():
            camera.async_read_with_timestamp = Mock(side_effect=AssertionError("individual camera read"))
        for pad in tactile.values():
            pad.get_with_timestamp = Mock(side_effect=AssertionError("individual tactile read"))
        receiver.subscription._callback(distinct_message())
        backend = Mock()
        backend.snapshot.return_value = {"joint_q": [0.] * 31, "ages_s": {"lowstate": 0.001}}
        backend.clock.return_value = receiver.subscription._received + .01
        observation, _ = observe(backend, cameras, tactile, contract, bundle=receiver)
        self.assertEqual(observation, {"ok": True})
        frames = contract.observation.call_args.args[1]
        self.assertEqual(set(frames), set(images))
        self.assertEqual(len({stamp for _, stamp in frames.values()}), 1)
        self.assertEqual(frames["left_heatmap"][0].shape, (80, 320, 3))
        contract.fps = 30
        with self.assertRaisesRegex(ValueError, "15"):
            make_sensors(cfg, contract)

    def test_umi_recording_uses_bundle_even_with_timing_enabled(self):
        for timing in (False, True):
            robot = IgrisCUmi(IgrisCUmiConfig(**configs(), record_vive=False, record_timing=timing))
            receiver = robot._sensor_bundle
            receiver.subscription.connect = Mock()
            receiver.subscription.disconnect = Mock()
            for sensor in (*robot._local_cameras.values(), *robot._tactile.values()):
                sensor.connect = Mock(side_effect=AssertionError("extra subscription"))
            with patch.dict(sys.modules, {"igris_io": None}):
                robot.connect()
                receiver.subscription._callback(distinct_message())
                observation = robot.get_observation()
                robot.disconnect()
            self.assertEqual(set(observation), set(robot.observation_features))
            np.testing.assert_allclose(observation["left_raw"], .25)
            np.testing.assert_allclose(observation["right_raw"], .75)
            self.assertEqual(observation["left_heatmap"].shape, (80, 320, 3))
            if timing:
                times = [v[0] for k, v in observation.items() if k.endswith("_receive_time_s")]
                self.assertEqual(len(set(times)), 1)
            receiver.subscription.connect.assert_called_once()
            receiver.subscription.disconnect.assert_called_once()

    def test_robot_recording_and_camera_only_preserve_features_and_cleanup(self):
        cfg = configs()
        robot = IgrisC(IgrisCConfig(**cfg))
        rx = Mock()
        rx.get.return_value = {"joint_pos": np.arange(31), "images": {}, "tactile": {}}
        robot._sensor_bundle.subscription.connect = Mock()
        robot._sensor_bundle.subscription.disconnect = Mock()
        with patch.dict(sys.modules, {"igris_io": SimpleNamespace(IgrisReceiver=Mock(return_value=rx))}):
            robot.connect()
            robot._sensor_bundle.subscription._callback(distinct_message())
            observation = robot.get_observation()
            self.assertEqual(set(observation), set(robot.observation_features))
            self.assertEqual(observation["waist_yaw.pos"], 0)
            self.assertIsNone(robot._lowcmd_pub)
            robot.disconnect()
        rx.stop.assert_called_once()

        camera_config = CameraOnlyConfig(cameras=cfg["cameras"], ros2_bundle=cfg["ros2_bundle"])
        camera = CameraOnly(camera_config)
        camera._sensor_bundle.subscription._callback(distinct_message())
        self.assertEqual(set(camera.get_observation()), set(camera.observation_features))
        with self.assertRaisesRegex(ValueError, "15"):
            RecordConfig(robot=camera_config,
                         dataset=DatasetRecordConfig(repo_id="local/check", single_task="check", fps=30))
        RecordConfig(robot=camera_config,
                     dataset=DatasetRecordConfig(repo_id="local/check", single_task="check", fps=15))


@unittest.skipUnless(os.environ.get("LEROBOT_TEST_ROS2") == "1", "isolated ROS2 environment required")
class BundleWireIntegrationTest(unittest.TestCase):
    def test_single_subscription_record_reload_subset_act_and_disconnect(self):
        import rclpy
        from five_sensor_msgs.msg import CameraTactileBundle
        from sensor_msgs.msg import CompressedImage, Image

        from lerobot.configs.video import RGBEncoderConfig
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        from lerobot.utils.feature_utils import build_dataset_frame, hw_to_dataset_features

        self.assertNotEqual(os.environ.get("ROS_DOMAIN_ID", "0"), "0")
        rclpy.init(args=[])
        node = rclpy.create_node("test_atomic_sensor_bundle")
        publisher = node.create_publisher(CameraTactileBundle, "/sensors/bundle", 1)
        message = CameraTactileBundle(reference_sensor="gopro", span_ns=93_000_000)
        message.header.frame_id = "sensor_bundle"
        images, pressures = [], []
        cfg = configs()
        cfg["ros2_bundle"].bundle_time_offsets_ms = {"usb_camera_1": 90}
        # Include native-size unused images to verify ego/tactile checkpoint subsets.
        for c in cfg["cameras"].values():
            c.width = 1280 if "/gopro/" in c.topic else 640
            c.height = 720 if "/gopro/" in c.topic else 480
        for name, size in (("usb_camera_0", (480, 640)), ("usb_camera_1", (480, 640)),
                           ("gopro", (720, 1280))):
            ok, jpeg = cv2.imencode(".jpg", np.full((*size, 3), (10, 50, 200), np.uint8))
            self.assertTrue(ok)
            image = CompressedImage(format="jpeg", data=jpeg.tobytes())
            image.header.frame_id = name
            images.append(image)
        for index, value in enumerate((.25, .75)):
            pressure = Image(height=12, width=32, step=128, encoding="32FC1",
                             data=np.full((12, 32), value, "<f4").tobytes())
            pressure.header.frame_id = f"tactile_{index}"
            pressures.append(pressure)
        message.images, message.pressures = images, pressures
        stop, pause = threading.Event(), threading.Event()

        def publish():
            deadline = time.monotonic()
            while not stop.is_set():
                if not pause.is_set():
                    ns = time.time_ns()
                    message.sequence += 1
                    for i, sample in enumerate([*message.images, *message.pressures]):
                        raw_ns = ns + i * 1_000_000 - (90_000_000 if i == 1 else 0)
                        sample.header.stamp.sec, sample.header.stamp.nanosec = divmod(raw_ns, 10**9)
                    message.header.stamp = message.images[2].header.stamp
                    publisher.publish(message)
                deadline += 1 / 15
                stop.wait(max(0, deadline - time.monotonic()))

        thread = threading.Thread(target=publish)
        thread.start()
        robot = IgrisCUmi(IgrisCUmiConfig(**cfg, record_vive=False, record_timing=True))
        receiver = None
        try:
            with patch.dict(sys.modules, {"igris_io": None}):
                robot.connect()
                self.assertEqual(publisher.get_subscription_count(), 1)
                frames = [robot.get_observation() for _ in range(8)]
            times = [float(obs["head_cam_receive_time_s"][0]) for obs in frames]
            self.assertTrue(all(b > a for a, b in zip(times, times[1:], strict=False)))
            self.assertIsNone(robot._rx)
            for obs in frames:
                np.testing.assert_allclose(obs["left_raw"], .25)
                np.testing.assert_allclose(obs["right_raw"], .75)
            features = hw_to_dataset_features(robot.observation_features, "observation")
            with tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary) / "dataset"
                dataset = LeRobotDataset.create(
                    repo_id="local/bundle_test", root=root, fps=15, features=features,
                    image_writer_threads=5, rgb_encoder=RGBEncoderConfig(vcodec="h264"),
                )
                try:
                    for obs in frames:
                        dataset.add_frame({**build_dataset_frame(features, obs, "observation"),
                                           "task": "synthetic atomic bundle"})
                    dataset.save_episode()
                finally:
                    dataset.finalize()
                loaded = LeRobotDataset("local/bundle_test", root=root, video_backend="pyav")
                self.assertEqual(len(loaded), 8)
                self.assertEqual(tuple(loaded[0]["observation.images.head_cam"].shape), (3, 720, 1280))
                np.testing.assert_allclose(loaded[0]["observation.left_raw"], .25)
            pause.set()
            time.sleep(.25)
            with self.assertRaises(TimeoutError):
                robot.get_observation()
            robot.disconnect()
            pause.clear()
            selected = settings()
            selected["ros2_bundle"]["bundle_time_offsets_ms"] = {"usb_camera_1": 90}
            selected["cameras"] = {
                "head_cam": {"type": "ros2", "topic": "/sensors/gopro/image_raw/compressed",
                             "width": 1280, "height": 720, "fps": 15}
            }
            contract = SimpleNamespace(
                fps=15, images={"head_cam": (480, 640, 3),
                                "left_heatmap": (80, 320, 3), "right_heatmap": (80, 320, 3)},
                observation=lambda q, frames, **kw: frames,
            )
            cameras, tactile, receiver = make_sensors(selected, contract)
            receiver.connect()
            backend = SimpleNamespace(
                snapshot=lambda: {"joint_q": np.zeros(31), "ages_s": {"lowstate": 0}},
                clock=time.perf_counter,
            )
            observation, _ = observe(backend, cameras, tactile, contract, bundle=receiver)
            self.assertEqual(set(observation), set(contract.images))
            self.assertEqual(len({stamp for _, stamp in observation.values()}), 1)
            self.assertEqual(publisher.get_subscription_count(), 1)
            self.assertEqual(
                [topic for topic, _ in receiver.subscription._node.get_subscriber_names_and_types_by_node(
                    receiver.subscription._node.get_name(), "/") if topic.startswith("/sensors/")],
                ["/sensors/bundle"],
            )
        finally:
            if receiver is not None:
                receiver.disconnect()
            robot.disconnect()
            stop.set()
            thread.join(2)
            node.destroy_node()
            rclpy.shutdown()


if __name__ == "__main__":
    unittest.main()
