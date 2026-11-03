"""Offline: uv run --no-sync python tests/robots/test_ros2_sensors.py.

Set LEROBOT_TEST_ROS2=1 inside an isolated ROS2 Jazzy environment for real pub/sub.
"""

import os
import sys
import tempfile
import threading
import time
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import draccus
import numpy as np
import yaml

from lerobot.cameras.ros2 import Ros2Camera, Ros2CameraConfig
from lerobot.robots.igris_c.act_runtime import make_sensors, observe
from lerobot.robots.igris_c.ros2_tactile import Ros2Tactile, Ros2TactileConfig

ROOT = Path(__file__).resolve().parents[2]


def header(ns=1_000_000_000):
    return SimpleNamespace(stamp=SimpleNamespace(sec=ns // 1_000_000_000, nanosec=ns % 1_000_000_000))


def pressure(value=0.5, *, rows=12, big=False, padding=0, ns=1_000_000_000):
    data = np.full((rows, 32 + padding), value, dtype=">f4" if big else "<f4")
    if rows == 12:
        data[:4, :32] = 1.0  # Discarded top rows must never reach recordings or inference.
    return SimpleNamespace(
        header=header(ns),
        encoding="32FC1",
        height=rows,
        width=32,
        step=data.strides[0],
        is_bigendian=int(big),
        data=data.tobytes(),
    )


def jpeg(width=640, height=480):
    image = np.full((height, width, 3), (10, 50, 200), dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok
    return SimpleNamespace(header=header(), format="rgb8; jpeg compressed bgr8", data=encoded.tobytes())


class SensorTest(unittest.TestCase):
    def test_jpeg_rgb_dimensions_and_corruption(self):
        camera = Ros2Camera(Ros2CameraConfig(topic="/camera"))
        decoded = camera._decode(jpeg())
        self.assertEqual(decoded.shape, (480, 640, 3))
        np.testing.assert_allclose(decoded[0, 0], [200, 50, 10], atol=2)
        for message in (
            jpeg(320, 240),
            SimpleNamespace(format="jpeg", data=b"broken"),
            SimpleNamespace(format="png", data=b"broken"),
        ):
            with self.assertRaises(ValueError):
                camera._decode(message)

    def test_pressure_stride_endian_no_recalibration_and_ema(self):
        for big in (False, True):
            sensor = Ros2Tactile(Ros2TactileConfig(topic="/pressure"))
            raw, visual = sensor._decode(pressure(big=big, padding=2))
            np.testing.assert_array_equal(raw, np.full((8, 32), 0.5, dtype=np.float32))
            np.testing.assert_allclose(visual, 0.1)
            _, visual = sensor._decode(pressure(big=big))
            np.testing.assert_allclose(visual, 0.18)
        sensor = Ros2Tactile(Ros2TactileConfig(topic="/pressure"))
        for value in (float("nan"), float("inf"), -0.1, 1.1):
            with self.assertRaises(ValueError):
                sensor._decode(pressure(value))
        for field, value in (
            ("width", 31),
            ("height", 10),
            ("step", 124),
            ("encoding", "16UC1"),
            ("data", b"bad"),
        ):
            message = pressure()
            setattr(message, field, value)
            with self.assertRaises(ValueError):
                sensor._decode(message)

    def test_drop_only_top_four_rows_and_keep_native_eight_rows(self):
        from lerobot.robots.igris_c.igris_c import _tactile_heatmap
        from lerobot.robots.igris_c.tactile import SerialTactileConfig

        grid = np.arange(12 * 32, dtype=np.float32).reshape(12, 32) / 384
        for big in (False, True):
            sensor = Ros2Tactile(Ros2TactileConfig(topic="/pressure", heatmap_alpha=1.0))
            for source in (grid, grid[4:]):
                message = pressure(rows=len(source), big=big, padding=2)
                padded = np.zeros((len(source), 34), dtype=">f4" if big else "<f4")
                padded[:, :32] = source
                message.data = padded.tobytes()
                raw, visual = sensor._decode(message)
                np.testing.assert_array_equal(raw, grid[4:12, :])
                np.testing.assert_array_equal(visual, raw)
                heatmap = _tactile_heatmap(visual, cv2.COLORMAP_VIRIDIS)
                self.assertEqual(heatmap.shape, (80, 320, 3))
                expected = cv2.cvtColor(cv2.applyColorMap((grid[4:] * 255).astype(np.uint8),
                                                        cv2.COLORMAP_VIRIDIS), cv2.COLOR_BGR2RGB)
                np.testing.assert_array_equal(heatmap[::10, ::10], expected)
        with self.assertRaises(ValueError):
            _tactile_heatmap(grid[:10])
        for config_type, kwargs in ((Ros2TactileConfig, {"topic": "/p"}),
                                    (SerialTactileConfig, {"port": "test"})):
            for shape in (((12, 32), (8, 31)) if config_type is SerialTactileConfig else ((10, 32), (8, 31))):
                with self.assertRaises(ValueError):
                    config_type(**kwargs, rows=shape[0], cols=shape[1])

    def test_full_twelve_rows_match_augmented_training_resize(self):
        from lerobot.robots.igris_c.igris_c import _tactile_heatmap

        sensor = Ros2Tactile(Ros2TactileConfig(topic="/pressure", rows=12, heatmap_alpha=1.0))
        raw, visual = sensor._decode(pressure(value=0.3, padding=2, big=True))
        self.assertEqual(raw.shape, (12, 32))
        np.testing.assert_array_equal(raw[:4], np.ones((4, 32), np.float32))
        full = _tactile_heatmap(visual, cv2.COLORMAP_VIRIDIS)
        self.assertEqual(full.shape, (120, 320, 3))
        resized = cv2.resize(full, (320, 80), interpolation=cv2.INTER_AREA)
        cropped = _tactile_heatmap(visual[4:], cv2.COLORMAP_VIRIDIS)
        self.assertFalse(np.array_equal(resized, cropped))
        with self.assertRaisesRegex(ValueError, "12"):
            sensor._decode(pressure(rows=8))

    def test_duplicate_stale_invalid_recovery_and_copy(self):
        sensor = Ros2Tactile(Ros2TactileConfig(topic="/pressure", timeout_s=0.1))
        rx = sensor._rx
        rx._callback(pressure())
        raw, visual, stamp = sensor.get_with_timestamp()
        raw.fill(0)
        rx._callback(pressure(0.9))  # Same source stamp: not a new measurement.
        again, smooth, second_stamp = sensor.get_with_timestamp()
        np.testing.assert_allclose(again, 0.5)
        np.testing.assert_allclose(smooth, visual)
        self.assertEqual(stamp, second_stamp)
        with patch("time.perf_counter", return_value=stamp + 0.2), self.assertRaises(TimeoutError):
            sensor.get_with_timestamp()
        rx._callback(pressure(-1, ns=2_000_000_000))
        with self.assertRaisesRegex(RuntimeError, "calibrated"):
            sensor.get()
        rx._callback(pressure(0.7, ns=3_000_000_000))
        np.testing.assert_allclose(sensor.get()[0], 0.7)
        rx._callback(pressure(ns=0))
        with self.assertRaisesRegex(RuntimeError, "nonzero"):
            sensor.get()
        sensor.disconnect()
        with self.assertRaisesRegex(RuntimeError, "disconnected"):
            sensor.get()

    def test_all_recording_inference_yaml_and_visualizer(self):
        from lerobot.scripts.lerobot_record import RecordConfig

        for name in (
            "record_robot_local.yaml",
            "record_umi_local.yaml",
            "record_cameras.yaml",
            "record_sensors_30hz.yaml",
        ):
            config = draccus.parse(RecordConfig, config_path=str(ROOT / "examples/igris" / name), args=[])
            six = name == "record_robot_local.yaml"
            self.assertEqual(config.robot.ros2_bundle.topic, "/sensors/bundle6" if six else "/sensors/bundle")
            self.assertEqual(config.robot.ros2_bundle.bundle_message_type,
                             "five_sensor_msgs/msg/CameraTactileBundle6" if six
                             else "five_sensor_msgs/msg/CameraTactileBundle")
            self.assertEqual(config.dataset.fps, 15)
            self.assertTrue(all(isinstance(c, Ros2CameraConfig) for c in config.robot.cameras.values()))
            self.assertTrue(
                all(isinstance(t, Ros2TactileConfig) and (t.rows, t.cols) == (8, 32)
                    for t in getattr(config.robot, "tactile", {}).values())
            )
        for path in [
            *(ROOT / "examples/igris").glob("act_inference*.yaml"),
            ROOT / "examples/igris/act_walk_low_sensors.example.yaml",
        ]:
            settings = yaml.safe_load(path.read_text())
            settings = {k: settings[k] for k in ("cameras", "tactile", "ros2_bundle") if k in settings}
            images = dict.fromkeys(settings["cameras"], (480, 640, 3))
            images.update(dict.fromkeys((k + "_heatmap" for k in settings.get("tactile", {})), (80, 320, 3)))
            cams, pads, bundle = make_sensors(settings, SimpleNamespace(images=images, fps=15, policy_type="act"))
            self.assertTrue(all(isinstance(c, Ros2Camera) for c in cams.values()))
            self.assertTrue(all(isinstance(t, Ros2Tactile) for t in pads.values()))
            self.assertIsNotNone(bundle)
            for name in pads:
                incompatible = {**images, name + "_heatmap": (100, 320, 3)}
                with self.assertRaisesRegex(ValueError, "tactile sensor layout"):
                    make_sensors(settings, SimpleNamespace(images=incompatible, fps=15, policy_type="act"))
        sys.path.insert(0, str(ROOT / "examples/igris"))
        import port_visualizer as pv

        sources = pv.ros2_sources(pv.parse_args(["--domain-id", "9"]))
        self.assertEqual(len(sources), 5)
        for index, source in enumerate(sources):
            self.assertEqual(source.config.domain_id, 9)
            self.assertIsInstance(
                pv.Stream(source, pv.parse_args([]), index).make_sensor(), (Ros2Camera, Ros2Tactile)
            )

    def test_visualizer_preserves_inference_tactile_names_and_topics(self):
        sys.path.insert(0, str(ROOT / "examples/igris"))
        import port_visualizer as pv

        path = ROOT / "examples/igris/act_inference_walk_grasp15_ego_tactile.yaml"
        sources = pv.ros2_sources(pv.parse_args(["--config", str(path)]))
        self.assertEqual({s.name: s.address for s in sources}, {
            "head_cam": "/sensors/gopro/image_raw/compressed",
            "usb_tactile_left": "/sensors/tactile_0/pressure",
            "usb_tactile_right": "/sensors/tactile_1/pressure",
        })


@unittest.skipUnless(os.environ.get("LEROBOT_TEST_ROS2") == "1", "isolated ROS2 environment required")
class Ros2WireTest(unittest.TestCase):
    @unittest.skipUnless((ROOT.parent / "ros2/.pixi/envs/default/bin/python").exists(), "local Pixi runtime required")
    def test_launcher_exposes_rerun_in_spawned_recording_worker(self):
        import subprocess

        # Keep Pixi's Python while exposing the matching Viewer and spawned-worker imports.
        script = (
            "import rclpy, rerun, shutil, subprocess, sys; "
            "from pathlib import Path; "
            f"assert Path(sys.executable).parent == Path({str(ROOT.parent / 'ros2/.pixi/envs/default/bin')!r}); "
            "viewer = shutil.which('rerun'); "
            "assert viewer is not None, 'Rerun Viewer missing from PATH'; "
            "version = subprocess.check_output([viewer, '--version'], text=True, timeout=15); "
            "assert f'rerun-cli {rerun.__version__} ' in version, version; "
            "from lerobot.utils.import_utils import require_package; "
            "require_package('rerun-sdk', extra='viz', import_name='rerun'); "
            "subprocess.run([sys.executable, '-c', 'import rerun; import rerun.blueprint'], check=True)"
        )
        # An activated venv must not hide a missing PATH setup in the launcher.
        environment = os.environ.copy()
        environment["PATH"] = os.pathsep.join(
            path for path in environment["PATH"].split(os.pathsep) if Path(path) != ROOT / ".venv/bin"
        )
        result = subprocess.run(
            ["bash", str(ROOT.parent / "ros2/run.sh"), "python", "-"],
            env=environment, input=script, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless((ROOT.parent / "ros2/.pixi/envs/default/bin/python").exists(), "local Pixi runtime required")
    def test_launcher_pins_sensor_transport_and_preserves_joint_dds_and_domain(self):
        import json
        import subprocess

        launcher = ROOT.parent / "ros2/run.sh"
        default = str(ROOT.parent / "ros2/fastdds_sensors.xml")
        environment = os.environ.copy()
        for key in ("FASTRTPS_DEFAULT_PROFILES_FILE", "FASTDDS_DEFAULT_PROFILES_FILE", "RMW_IMPLEMENTATION"):
            environment.pop(key, None)
        environment.update(ROS_LOCALHOST_ONLY="1", ROS_AUTOMATIC_DISCOVERY_RANGE="OFF",
                           CYCLONEDDS_URI="file:///tmp/joint-dds.xml")
        expected = {
            "FASTRTPS_DEFAULT_PROFILES_FILE": default,
            "FASTDDS_DEFAULT_PROFILES_FILE": None,
            "RMW_IMPLEMENTATION": "rmw_fastrtps_cpp",
            "ROS_LOCALHOST_ONLY": "0",
            "ROS_AUTOMATIC_DISCOVERY_RANGE": "SUBNET",
            "CYCLONEDDS_URI": environment["CYCLONEDDS_URI"],
            "ROS_DOMAIN_ID": environment["ROS_DOMAIN_ID"],
        }
        script = f"import json, os; print(json.dumps({{k: os.environ.get(k) for k in {list(expected)!r}}}))"
        for overrides in (
            {},
            {"FASTRTPS_DEFAULT_PROFILES_FILE": "/tmp/operator-profile.xml"},
            {"FASTDDS_DEFAULT_PROFILES_FILE": "/tmp/operator-profile.xml"},
            {"RMW_IMPLEMENTATION": "rmw_cyclonedds_cpp"},
        ):
            with self.subTest(overrides=overrides):
                result = subprocess.run(
                    ["bash", str(launcher), "python", "-"],
                    env={**environment, **overrides}, input=script, capture_output=True, text=True,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(json.loads(result.stdout), expected)

    @unittest.skipUnless((ROOT.parent / "ros2/.pixi/envs/default/bin/python").exists(), "local Pixi runtime required")
    def test_launcher_stops_before_recording_if_fragment_settings_were_reset(self):
        import subprocess

        with tempfile.TemporaryDirectory() as tmp:
            sysctl = Path(tmp) / "sysctl"
            for limit, seconds in ((4194304, 3), (134217728, 30)):
                with self.subTest(limit=limit, seconds=seconds):
                    sysctl.write_text(
                        f'#!/bin/sh\ncase "$2" in *high_thresh) echo {limit};; *) echo {seconds};; esac\n'
                    )
                    sysctl.chmod(0o755)
                    result = subprocess.run(
                        ["bash", str(ROOT.parent / "ros2/run.sh"), "python", "-"],
                        env={**os.environ, "PATH": tmp + os.pathsep + os.environ["PATH"]},
                        input='raise AssertionError("must not start the application")',
                        text=True, capture_output=True,
                    )
                    self.assertEqual(result.returncode, 2)
                    self.assertIn("sudo sysctl -w net.ipv4.ipfrag_high_thresh=134217728", result.stderr)
                    self.assertEqual(result.stdout, "")

    def test_visualizer_keeps_subscription_across_receive_gap(self):
        import rclpy
        from rclpy.context import Context
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import CompressedImage, Image

        sys.path.insert(0, str(ROOT / "examples/igris"))
        import port_visualizer as pv

        self.assertNotEqual(os.environ.get("ROS_DOMAIN_ID", "0"), "0")
        context = Context()
        rclpy.init(args=[], context=context)
        node = rclpy.create_node("test_sensor_gap", context=context)
        camera = Ros2Camera(Ros2CameraConfig(topic="/gap/camera", timeout_s=0.1))
        tactile = Ros2Tactile(Ros2TactileConfig(topic="/gap/pressure", timeout_s=0.1))
        p = pressure()
        publishers = [
            (node.create_publisher(CompressedImage, camera.config.topic, qos_profile_sensor_data),
             CompressedImage(format="jpeg", data=jpeg().data)),
            (node.create_publisher(Image, tactile.config.topic, qos_profile_sensor_data),
             Image(height=12, width=32, encoding="32FC1", step=128, data=p.data)),
        ]
        stop, pause = threading.Event(), threading.Event()

        def publish():
            while not stop.wait(1 / 30):
                if not pause.is_set():
                    for publisher, message in publishers:
                        message.header.stamp = node.get_clock().now().to_msg()
                        publisher.publish(message)

        def wait_for(predicate, timeout=5):
            deadline = time.monotonic() + timeout
            while not predicate() and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertTrue(predicate(), [s.snapshot()[5:] for s in streams])

        streams = []
        for index, (kind, sensor) in enumerate((("camera", camera), ("tactile", tactile))):
            source = pv.Source(kind, sensor.config.topic, kind, config=sensor.config)
            stream = pv.Stream(source, pv.parse_args([]), index)
            stream.make_sensor = lambda sensor=sensor: sensor
            streams.append(stream)
        thread = threading.Thread(target=publish)
        thread.start()
        for stream in streams:
            stream.thread.start()
        try:
            wait_for(lambda: all(s.snapshot()[5] == "LIVE" for s in streams))
            contexts = [s._rx._context for s in (camera, tactile)]
            pause.set()
            wait_for(lambda: all(s.snapshot()[5] == "STALE" for s in streams), timeout=2)
            self.assertTrue(all(s.snapshot()[0] is None for s in streams))
            self.assertEqual(contexts, [s._rx._context for s in (camera, tactile)])
            pause.clear()
            wait_for(lambda: all(s.snapshot()[5] == "LIVE" for s in streams), timeout=0.8)
            self.assertEqual(contexts, [s._rx._context for s in (camera, tactile)])
        finally:
            stop.set()
            thread.join(timeout=2)
            for stream in streams:
                stream.stop.set()
            for stream in streams:
                stream.thread.join(timeout=12)
            node.destroy_node()
            context.try_shutdown()
        self.assertTrue(all(not s.thread.is_alive() for s in streams))

    def test_five_streams_record_reload_act_stale_restart_and_cleanup(self):
        import rclpy
        from rclpy.context import Context
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import CompressedImage, Image

        from lerobot.configs.video import RGBEncoderConfig
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        from lerobot.robots.camera_only import CameraOnly, CameraOnlyConfig
        from lerobot.robots.igris_c import IgrisCUmi, IgrisCUmiConfig
        from lerobot.robots.igris_c.act_policy import OWNED, PolicyContract
        from lerobot.robots.igris_c.igris_c import joint_names
        from lerobot.utils.feature_utils import build_dataset_frame, hw_to_dataset_features

        self.assertNotEqual(os.environ.get("ROS_DOMAIN_ID", "0"), "0", "Never test on the robot domain")
        settings = yaml.safe_load((ROOT / "examples/igris/record_sensors_30hz.yaml").read_text())
        config = draccus.decode(IgrisCUmiConfig, {k: v for k, v in settings["robot"].items() if k != "type"})
        config.ros2_bundle = None  # Exercise the retained individual-topic backend in this test.
        context = Context()
        rclpy.init(args=[], context=context)
        node = rclpy.create_node("test_sensor_publisher", context=context)
        publishers = []
        for c in config.cameras.values():
            msg = CompressedImage(format="jpeg", data=jpeg(c.width, c.height).data)
            publishers.append((node.create_publisher(CompressedImage, c.topic, qos_profile_sensor_data), msg))
        for c in config.tactile.values():
            p = pressure()
            msg = Image(height=12, width=32, encoding="32FC1", is_bigendian=0, step=128, data=p.data)
            publishers.append((node.create_publisher(Image, c.topic, qos_profile_sensor_data), msg))
        stop, pause = threading.Event(), threading.Event()

        def publish():
            while not stop.wait(1 / 30):
                if pause.is_set():
                    continue
                for publisher, message in publishers:
                    message.header.stamp = node.get_clock().now().to_msg()
                    publisher.publish(message)

        thread = threading.Thread(target=publish)
        thread.start()
        robot = IgrisCUmi(config)
        extra = Ros2Camera(next(iter(config.cameras.values())))
        app = None
        try:
            robot.connect()
            extra.connect()  # Concurrent visualizer/recorder subscriptions are independent.
            extra.async_read()
            extra.disconnect()
            if os.environ.get("LEROBOT_TEST_ROS2_GUI") == "1":
                import tkinter as tk

                sys.path.insert(0, str(ROOT / "examples/igris"))
                import port_visualizer as pv

                app = pv.App(tk.Tk(), pv.parse_args(["--ros2-input", "individual"]))
                deadline = time.monotonic() + 10
                while time.monotonic() < deadline and app.summary.cget("text") != "5 / 5 LIVE":
                    app.root.update()
                    time.sleep(0.02)
                self.assertEqual(app.summary.cget("text"), "5 / 5 LIVE")
                self.assertEqual(app.panels[3].stream.snapshot()[0].shape, (8, 32, 3))
                if output := os.environ.get("LEROBOT_TEST_ROS2_SCREENSHOT"):
                    from PIL import ImageGrab

                    ImageGrab.grab().save(output)
            frames = []
            for _ in range(3):
                obs = robot.get_observation()
                self.assertEqual(obs["head_cam"].shape, (720, 1280, 3))
                np.testing.assert_array_equal(obs["tactile_left_raw"], np.full(256, 0.5))
                self.assertEqual(obs["tactile_left_heatmap"].shape, (80, 320, 3))
                frames.append(obs)
            features = hw_to_dataset_features(robot.observation_features, "observation")
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp) / "dataset"
                dataset = LeRobotDataset.create(
                    repo_id="local/ros2_test",
                    root=root,
                    fps=15,
                    features=features,
                    image_writer_threads=5,
                    rgb_encoder=RGBEncoderConfig(vcodec="h264"),
                )
                try:
                    for obs in frames:
                        frame = build_dataset_frame(features, obs, "observation")
                        dataset.add_frame({**frame, "task": "synthetic ROS2 sensors"})
                    dataset.save_episode()
                finally:
                    dataset.finalize()
                loaded = LeRobotDataset("local/ros2_test", root=root, video_backend="pyav")
                self.assertEqual(len(loaded), 3)
                self.assertEqual(tuple(loaded[0]["observation.images.head_cam"].shape), (3, 720, 1280))
                np.testing.assert_array_equal(loaded[0]["observation.tactile_left_raw"], np.full(256, 0.5))
                self.assertEqual(tuple(loaded[0]["observation.images.tactile_left_heatmap"].shape), (3, 80, 320))

            # Exercise checkpoint resizing and freshness without model weights or control I/O.
            labels = [joint_names()[i] + ".pos" for i in OWNED]
            inputs = {"observation.state": {"type": "STATE", "shape": [len(OWNED)]}}
            metadata = {k: {"shape": [len(OWNED)], "names": labels} for k in ("observation.state", "action")}
            for name in (*config.cameras, *(name + "_heatmap" for name in config.tactile)):
                h, w = (80, 320) if name.endswith("_heatmap") else (48, 64)
                key = "observation.images." + name
                inputs[key] = {"type": "VISUAL", "shape": [3, h, w]}
                metadata[key] = {"shape": [h, w, 3]}
            contract = PolicyContract(
                {
                    "type": "act",
                    "n_obs_steps": 1,
                    "n_action_steps": 1,
                    "input_features": inputs,
                    "output_features": {"action": {"type": "ACTION", "shape": [len(OWNED)]}},
                },
                {"fps": 15, "features": metadata},
            )
            backend = SimpleNamespace(
                snapshot=lambda: {"joint_q": np.zeros(31), "ages_s": {"lowstate": 0}}, clock=time.perf_counter
            )
            observation, _ = observe(backend, robot._local_cameras, robot._tactile, contract)
            self.assertEqual(observation["observation.images.tactile_left_heatmap"].shape, (80, 320, 3))
            self.assertEqual(observation["observation.images.head_cam"].shape, (48, 64, 3))
            aligned = CameraOnly(
                CameraOnlyConfig(
                    cameras=config.cameras, camera_latency_ms=dict.fromkeys(config.cameras, 0.0)
                )
            )
            try:
                aligned.connect()
                aligned_obs = aligned.get_observation()
                self.assertEqual(aligned_obs["head_cam"].shape, (720, 1280, 3))
                self.assertIn("left_cam_estimated_capture_time_s", aligned_obs)
            finally:
                aligned.disconnect()
            bad = Ros2Camera(replace(extra.config, topic="/missing", startup_timeout_s=0.15))
            with self.assertRaises(TimeoutError):
                bad.connect()
            self.assertIsNone(bad._rx._context)
            pause.set()
            time.sleep(0.7)
            with self.assertRaises(TimeoutError):
                robot.get_observation()
            pause.clear()
            time.sleep(0.2)
            robot.get_observation()
            robot.disconnect()
            robot.connect()
            robot.get_observation()
        finally:
            if app is not None:
                app.close()
                deadline = time.monotonic() + 12
                while any(p.stream and p.stream.thread.is_alive() for p in app.panels):
                    if time.monotonic() >= deadline:
                        self.fail("ROS2 visualizer readers did not stop")
                    app.root.update()
                    time.sleep(0.02)
            extra.disconnect()
            robot.disconnect()
            stop.set()
            thread.join(timeout=2)
            node.destroy_node()
            context.try_shutdown()
        self.assertFalse(any(t.name.startswith("lerobot_sensor_") for t in threading.enumerate()))


if __name__ == "__main__":
    unittest.main()
