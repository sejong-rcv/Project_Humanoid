"""Run without hardware: uv run --no-sync python tests/cameras/test_gopro.py."""

import io
import subprocess
import sys
import unittest
from unittest.mock import MagicMock, Mock, patch
from urllib.error import HTTPError, URLError

import av
import draccus
import numpy as np

from lerobot.cameras.gopro import GoProCamera, GoProCameraConfig
from lerobot.robots.igris_c import IgrisC, IgrisCConfig
from lerobot.utils.feature_utils import build_dataset_frame, hw_to_dataset_features


class GoProTest(unittest.TestCase):
    def test_native_ffmpeg_output_is_quiet(self):
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                """
from unittest.mock import patch
import av
from lerobot.cameras.gopro import GoProCamera, GoProCameraConfig
camera = GoProCamera(GoProCameraConfig(ip_address="127.0.0.1"))
with patch.object(camera, "_wait_ready", side_effect=RuntimeError("no hardware")):
    try:
        camera.connect()
    except RuntimeError:
        pass
av.logging.restore_default_callback()
av.logging.log(av.logging.WARNING, "h264", "Invalid NAL unit 0, skipping.\\n")
av.logging.log(av.logging.WARNING, "swscaler", "deprecated pixel format used\\n")
av.logging.log(av.logging.ERROR, "h264", "error while decoding MB\\n")
""",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertNotIn("Invalid NAL", result.stderr)
        self.assertNotIn("deprecated pixel", result.stderr)
        self.assertNotIn("error while decoding MB", result.stderr)

    def test_rtsp_server_starting_retries_without_stopping_webcam(self):
        camera = GoProCamera(GoProCameraConfig(ip_address="127.0.0.1"))
        container = MagicMock()
        with (
            patch.object(camera, "_wait_ready"),
            patch.object(camera, "_command") as command,
            patch(
                "lerobot.cameras.gopro.camera_gopro.av.open",
                side_effect=[
                    av.error.OSError(111, "Connection refused"),
                    av.error.HTTPNotFoundError(404, "Not Found"),
                    container,
                ],
            ) as capture,
            patch.object(camera, "_start_read_thread"),
        ):
            camera.connect(warmup=False)
            self.assertTrue(camera.is_connected)
            self.assertEqual(capture.call_count, 3)
            self.assertNotIn("webcam/stop", [c.args[0] for c in command.call_args_list])
            camera.disconnect()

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
            camera._command("webcam/start", res=7, protocol="RTSP")
        self.assertIn("res=7&protocol=RTSP", camera._http.open.call_args.args[0])

    def test_http_timeout_identifies_control_request(self):
        for error in (TimeoutError("timed out"), URLError(TimeoutError("timed out"))):
            with self.subTest(error=type(error).__name__):
                camera = GoProCamera(GoProCameraConfig(ip_address="127.0.0.1"))
                camera._http = Mock()
                camera._http.open.side_effect = error
                with self.assertRaisesRegex(TimeoutError, "GoPro HTTP camera/state.*127.0.0.1:8080"):
                    camera.connect()
                camera._http.open.assert_called_once()
                self.assertFalse(camera._stream_started)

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
            patch("lerobot.cameras.gopro.camera_gopro.av.open") as capture,
            patch.object(camera, "_start_read_thread"),
        ):
            camera.connect(warmup=False)
            capture.assert_called_once_with(
                "rtsp://172.28.170.51:554/live", options={"rtsp_transport": "tcp"}, timeout=(10.0, 1.0)
            )
            self.assertEqual(capture.return_value.streams.video[0].codec_context.thread_count, 1)
            self.assertEqual(command.call_args_list[2].kwargs, {"res": 7, "protocol": "RTSP"})
            self.assertEqual(command.call_args_list[4].kwargs, {"protocol": "RTSP"})
            bgr = np.zeros((1080, 1920, 3), dtype=np.uint8)
            bgr[:, :, 2] = 255
            rgb = camera._postprocess_image(bgr)
            self.assertEqual(rgb.shape, (720, 1280, 3))
            self.assertEqual(rgb[0, 0].tolist(), [255, 0, 0])
            camera.disconnect()

    def test_rtsp_frames_and_disconnect(self):
        camera = GoProCamera(GoProCameraConfig(ip_address="127.0.0.1", port=18554))
        bgr = np.zeros((720, 1280, 3), dtype=np.uint8)
        bgr[:, :, 2] = 255
        with (
            patch.object(camera, "_wait_ready"),
            patch.object(camera, "_command") as command,
            patch("lerobot.cameras.gopro.camera_gopro.av.open") as capture,
            patch.object(camera, "_start_read_thread"),
        ):
            container = capture.return_value
            container.decode.return_value = iter([av.VideoFrame.from_ndarray(bgr, format="bgr24")])
            camera.connect(warmup=False)
            self.assertTrue(camera.is_connected)
            capture.assert_called_once_with(
                "rtsp://127.0.0.1:18554/live", options={"rtsp_transport": "tcp"}, timeout=(10.0, 1.0)
            )
            command.assert_any_call("webcam/start", res=7, protocol="RTSP")
            rgb = camera._postprocess_image(camera._read_from_hardware())
            self.assertEqual(rgb[0, 0].tolist(), [255, 0, 0])
            with self.assertRaisesRegex(Exception, "RTSP stream ended"):
                camera._read_from_hardware()
            camera.disconnect()
            container.close.assert_called_once()
            self.assertFalse(camera.is_connected)
            self.assertIsNone(camera._frames)
            self.assertEqual([c.args[0] for c in command.call_args_list[-2:]], ["webcam/stop", "webcam/exit"])

    def test_rtsp_startup_timeout_cleans_up_without_transport_fallback(self):
        camera = GoProCamera(GoProCameraConfig(ip_address="127.0.0.1"))
        with (
            patch.object(camera, "_wait_ready"),
            patch("lerobot.cameras.gopro.camera_gopro.time.monotonic", side_effect=[0, 0, 11]),
            patch("lerobot.cameras.gopro.camera_gopro.time.sleep"),
            patch.object(camera, "_command") as command,
            patch(
                "lerobot.cameras.gopro.camera_gopro.av.open", side_effect=av.error.OSError(111, "refused")
            ) as capture,
        ):
            with self.assertRaisesRegex(ConnectionError, "not ready after 10s"):
                camera.connect()
            self.assertEqual(capture.call_count, 2)
            self.assertEqual(
                [c for c in command.call_args_list if c.args[0] == "webcam/start"][0].kwargs,
                {"res": 7, "protocol": "RTSP"},
            )
            self.assertFalse(camera.is_connected)
            self.assertFalse(camera._stream_started)
            self.assertEqual([c.args[0] for c in command.call_args_list[-2:]], ["webcam/stop", "webcam/exit"])

    def test_rtsp_authentication_error_is_not_retried(self):
        camera = GoProCamera(GoProCameraConfig(ip_address="127.0.0.1"))
        with (
            patch.object(camera, "_wait_ready"),
            patch.object(camera, "_command"),
            patch(
                "lerobot.cameras.gopro.camera_gopro.av.open",
                side_effect=av.error.HTTPUnauthorizedError(401, "Unauthorized"),
            ) as capture,
        ):
            with self.assertRaisesRegex(ConnectionError, "over TCP"):
                camera.connect()
            capture.assert_called_once()
            self.assertFalse(camera.is_connected)

    def test_cleanup_waits_for_decoder(self):
        camera = GoProCamera(GoProCameraConfig(ip_address="127.0.0.1"))
        container = camera._container = Mock()
        camera.thread = Mock()
        camera.stop_event = Mock()
        camera.thread.is_alive.return_value = True
        with self.assertRaises(TimeoutError):
            camera.disconnect()
        container.close.assert_not_called()
        camera.thread.is_alive.return_value = False
        camera.disconnect()
        container.close.assert_called_once()
        self.assertFalse(camera.is_connected)


if __name__ == "__main__":
    unittest.main()
