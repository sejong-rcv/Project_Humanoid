"""Control a USB GoPro over HTTP and receive its MPEG-TS stream as RGB frames."""

import json
import logging
import time
from typing import Any
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import ProxyHandler, build_opener

import cv2
from numpy.typing import NDArray

from lerobot.utils.decorators import check_if_already_connected

from ..opencv import OpenCVCamera, OpenCVCameraConfig
from .configuration_gopro import GoProCameraConfig

logger = logging.getLogger(__name__)


class GoProCamera(OpenCVCamera):
    def __init__(self, config: GoProCameraConfig):
        super().__init__(
            OpenCVCameraConfig(
                index_or_path=0,
                width=config.width,
                height=config.height,
                fps=config.fps,
            )
        )
        self.gopro_config = config
        self._http = build_opener(ProxyHandler({}))
        self._stream_started = False
        self._default_stream = False

    def __str__(self) -> str:
        return f"GoProCamera({self.gopro_config.ip_address}:{self.gopro_config.port})"

    @staticmethod
    def find_cameras() -> list[dict[str, Any]]:
        # Explicit USB IP selection; never enumerate unrelated /dev/video devices.
        return []

    def _command(self, endpoint: str, **params: int) -> dict[str, Any]:
        url = f"http://{self.gopro_config.ip_address}:8080/gopro/{endpoint}"
        if params:
            url += "?" + urlencode(params)
        with self._http.open(url, timeout=5) as response:
            result = json.load(response)
        # HERO13 can report undocumented status=4. Preserve it, but always check error.
        if not isinstance(result, dict) or (endpoint.startswith("webcam/") and result.get("error") != 0):
            raise RuntimeError(
                f"GoPro {endpoint} failed: {result}. "
                "For error=7 (unavailable), check the camera's USB/lens mode."
            )
        return result

    def _wait_ready(self) -> None:
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            status = self._command("camera/state")["status"]
            if status.get("8") == 0 and status.get("10") == 0:  # BUSY, ENCODING
                return
            time.sleep(0.1)
        raise TimeoutError("GoPro is busy or recording; webcam was not started.")

    @check_if_already_connected
    def connect(self, warmup: bool = True) -> None:
        try:
            self._wait_ready()
            self._command("camera/control/wired_usb", p=0)
            # Mark before sending so a timed-out start is also stopped during cleanup.
            self._stream_started = True
            self._default_stream = False
            try:
                self._command(
                    "webcam/start", res={480: 7, 720: 7, 1080: 12}[self.height], port=self.gopro_config.port
                )
            except HTTPError as error:
                with error:
                    if error.code != 400 or json.load(error).get("error") != 6:
                        raise
                # HERO13 firmware rejects res even for 1080p; its default stream is 1080p.
                logger.warning(
                    "GoPro rejected resolution selection; receiving default 1080p "
                    "and resizing to %sx%s on the host if needed.",
                    self.width,
                    self.height,
                )
                self._default_stream = True
                self._wait_ready()
                self._command("webcam/start", port=self.gopro_config.port)
            url = f"udp://0.0.0.0:{self.gopro_config.port}?overrun_nonfatal=1&fifo_size=1000000"
            self.videocapture = cv2.VideoCapture(
                url,
                cv2.CAP_FFMPEG,
                [
                    # FFmpeg frame threading adds queued frames (16 threads ~= 500ms at 30fps).
                    cv2.CAP_PROP_N_THREADS,
                    1,
                    cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
                    10000,
                    cv2.CAP_PROP_READ_TIMEOUT_MSEC,
                    1000,
                ],
            )
            if not self.videocapture.isOpened():
                raise ConnectionError(f"Cannot receive {self}; check USB routing and UDP port ownership.")
            # Stream resolution is set via HTTP, not CAP_PROP_FRAME_WIDTH/HEIGHT.
            # Inherited postprocessing validates every frame and converts BGR to RGB.
            self._start_read_thread()
            if warmup:
                deadline = time.monotonic() + 1
                while time.monotonic() < deadline:
                    self.async_read(timeout_ms=10000)
        except BaseException:
            self.disconnect()
            raise

    def _postprocess_image(self, image: NDArray[Any]) -> NDArray[Any]:
        if self.height == 480:
            expected = (1080, 1920, 3) if self._default_stream else (720, 1280, 3)
            if image.shape != expected:
                raise RuntimeError(f"Unexpected GoPro stream shape: {image.shape}; expected {expected}")
            image = cv2.resize(image, (640, 360), interpolation=cv2.INTER_AREA)
            image = cv2.copyMakeBorder(image, 60, 60, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
            return super()._postprocess_image(image)
        if self._default_stream:
            if image.shape != (1080, 1920, 3):
                raise RuntimeError(f"Unexpected GoPro default stream shape: {image.shape}")
            if self.height == 720:
                image = cv2.resize(image, (1280, 720), interpolation=cv2.INTER_AREA)
        return super()._postprocess_image(image)

    def disconnect(self) -> None:
        try:
            self._cleanup_resources()
        finally:
            if self._stream_started:
                self._stream_started = False
                for endpoint in ("webcam/stop", "webcam/exit"):
                    try:
                        self._command(endpoint)
                    except Exception:
                        logger.exception("Failed to send GoPro %s", endpoint)
