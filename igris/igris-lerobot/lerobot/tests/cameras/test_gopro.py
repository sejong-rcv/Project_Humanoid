"""Run without hardware: uv run --no-sync python tests/cameras/test_gopro.py."""

import io
import unittest
from unittest.mock import Mock, PropertyMock, patch
from urllib.error import HTTPError

import cv2
import draccus
import numpy as np

from lerobot.cameras.gopro import GoProCamera, GoProCameraConfig
from lerobot.robots.igris_c import IgrisC, IgrisCConfig
from lerobot.utils.feature_utils import build_dataset_frame, hw_to_dataset_features


class GoProTest(unittest.TestCase):
    def test_letterboxed_640x480(self):
        config = GoProCameraConfig(ip_address="172.28.170.51", width=640, height=480)
        robot = IgrisC(IgrisCConfig(cameras={"cam_gopro": config}))
        camera = robot.cameras["cam_gopro"]
        self.assertEqual(robot.observation_features["cam_gopro"], (480, 640, 3))
        for default_stream, shape in [(False, (720, 1280, 3)), (True, (1080, 1920, 3))]:
            camera._default_stream = default_stream
            bgr = np.zeros(shape, dtype=np.uint8)
            bgr[:, :, 2] = 255
            rgb = camera._postprocess_image(bgr)
            self.assertEqual(rgb.shape, (480, 640, 3))
            self.assertEqual(rgb.dtype, np.uint8)
            self.assertTrue((rgb[:60] == 0).all())
            self.assertTrue((rgb[420:] == 0).all())
            self.assertTrue((rgb[60:420] == [255, 0, 0]).all())
            with self.assertRaises(RuntimeError):
                camera._postprocess_image(bgr[:100])

    def test_http_status_and_errors(self):
        camera = GoProCamera(GoProCameraConfig(ip_address="172.28.170.51"))
        camera._http = Mock()
        camera._http.open.return_value = io.BytesIO(b'{"status":4,"error":0}')
        self.assertEqual(camera._command("webcam/status")["status"], 4)
        camera._http.open.return_value = io.BytesIO(b'{"status":4,"error":7}')
        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            camera._command("webcam/start", res=7, port=8554)
        self.assertIn("res=7&port=8554", camera._http.open.call_args.args[0])

    def test_config_and_observation(self):
        config = draccus.parse(
            IgrisCConfig,
            args=[
                "--cameras={cam_gopro: {type: gopro, ip_address: 172.28.170.51}}",
                "--cam_channels=[]",
                "--tactile_channels=[]",
            ],
        )
        robot = IgrisC(config)
        self.assertIsInstance(robot.cameras["cam_gopro"], GoProCamera)
        self.assertEqual(robot.observation_features["cam_gopro"], (720, 1280, 3))
        camera = robot.cameras["cam_gopro"]
        bgr = np.zeros((720, 1280, 3), dtype=np.uint8)
        bgr[:, :, 2] = 255
        rgb = camera._postprocess_image(bgr)
        self.assertEqual(rgb[0, 0].tolist(), [255, 0, 0])
        with self.assertRaises(RuntimeError):
            camera._postprocess_image(bgr[:100])
        robot._rx = Mock()
        robot._rx.get.return_value = {"joint_pos": np.zeros(31)}
        with patch.object(camera, "async_read", return_value=rgb):
            observation = robot.get_observation()
            self.assertEqual(set(observation), set(robot.observation_features))
            features = hw_to_dataset_features(robot.observation_features, "observation")
            frame = build_dataset_frame(features, observation, "observation")
            self.assertIs(frame["observation.images.cam_gopro"], rgb)
        with self.assertRaisesRegex(ValueError, "collide"):
            IgrisC(IgrisCConfig(cameras={"cam_egoview": camera.gopro_config}))
        for changes in ({"width": 640}, {"fps": 60}, {"port": 0}, {"ip_address": "invalid"}):
            with self.assertRaises(ValueError):
                GoProCameraConfig(**({"ip_address": "172.28.170.51"} | changes))

    def test_failed_start_cleans_up(self):
        camera = GoProCamera(GoProCameraConfig(ip_address="172.28.170.51"))
        with patch.object(
            camera, "_command", side_effect=[{"status": {"8": 0, "10": 0}}, {}, TimeoutError(), {}, {}]
        ) as command:
            with self.assertRaises(TimeoutError):
                camera.connect()
            self.assertEqual(
                [call.args[0] for call in command.call_args_list],
                [
                    "camera/state",
                    "camera/control/wired_usb",
                    "webcam/start",
                    "webcam/stop",
                    "webcam/exit",
                ],
            )
        self.assertFalse(camera.is_connected)
        self.assertFalse(camera._stream_started)

    def test_hero13_resolution_fallback(self):
        camera = GoProCamera(GoProCameraConfig(ip_address="172.28.170.51"))
        invalid_res = HTTPError("http://camera", 400, "Bad Request", {}, io.BytesIO(b'{"error":6}'))
        ready = {"status": {"8": 0, "10": 0}}
        with (
            patch.object(
                camera, "_command", side_effect=[ready, {}, invalid_res, ready, {}, {}, {}]
            ) as command,
            patch.object(GoProCamera, "is_connected", new_callable=PropertyMock, return_value=False),
            patch("lerobot.cameras.gopro.camera_gopro.cv2.VideoCapture") as capture,
            patch.object(camera, "_start_read_thread"),
        ):
            camera.connect(warmup=False)
            params = capture.call_args.args[2]
            self.assertEqual(dict(zip(params[::2], params[1::2], strict=False))[cv2.CAP_PROP_N_THREADS], 1)
            self.assertEqual(command.call_args_list[4].kwargs, {"port": 8554})
            bgr = np.zeros((1080, 1920, 3), dtype=np.uint8)
            bgr[:, :, 2] = 255
            rgb = camera._postprocess_image(bgr)
            self.assertEqual(rgb.shape, (720, 1280, 3))
            self.assertEqual(rgb[0, 0].tolist(), [255, 0, 0])
            camera.disconnect()


if __name__ == "__main__":
    unittest.main()
