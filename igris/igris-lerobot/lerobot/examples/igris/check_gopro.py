"""Receive GoPro frames without connecting to or commanding the robot."""

import time

import draccus
import numpy as np

from lerobot.cameras.gopro import GoProCamera, GoProCameraConfig


def main() -> None:
    config = draccus.parse(GoProCameraConfig)
    # Connect twice to verify that disconnect releases the receiver and camera mode.
    for attempt in range(2):
        with GoProCamera(config) as camera:
            start = time.monotonic()
            for _ in range(60):
                frame = camera.async_read(timeout_ms=2000)
                assert frame.shape == (config.height, config.width, 3)
                assert frame.dtype == np.uint8
            print(f"PASS {attempt + 1}: RGB {frame.shape}, {60 / (time.monotonic() - start):.1f} fps")


if __name__ == "__main__":
    main()
