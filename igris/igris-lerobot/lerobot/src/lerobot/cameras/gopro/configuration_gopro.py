"""GoPro USB webcam configuration (Open GoPro HTTP API)."""

from dataclasses import dataclass
from ipaddress import IPv4Address

from ..configs import CameraConfig


@CameraConfig.register_subclass("gopro")
@dataclass(kw_only=True)
class GoProCameraConfig(CameraConfig):
    ip_address: str
    width: int = 1280
    height: int = 720
    fps: int = 30
    port: int = 554

    def __post_init__(self) -> None:
        IPv4Address(self.ip_address)
        if (self.width, self.height) not in {(640, 480), (1280, 720), (1920, 1080)}:
            raise ValueError("GoPro output supports 640x480 (letterboxed), 1280x720 or 1920x1080.")
        if self.fps != 30:
            raise ValueError("GoPro webcam supports 30 fps.")
        if type(self.port) is not int or not 1 <= self.port <= 65535:
            raise ValueError("GoPro RTSP server port must be between 1 and 65535.")
