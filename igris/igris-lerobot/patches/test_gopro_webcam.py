"""Run with /usr/bin/python3 to check the installed GoPro viewer's decoder setup."""

from unittest.mock import patch

import cv2
import numpy as np

from open_gopro.demos.gui.util import BufferlessVideoCapture

with (
    patch("open_gopro.demos.gui.util.cv2.VideoCapture") as capture,
    patch("open_gopro.demos.gui.util.threading.Thread.start"),
    patch("open_gopro.demos.gui.util.threading.Thread.join") as join,
    patch("open_gopro.demos.gui.util.queue.Queue.get", return_value=np.zeros((2, 2, 3), dtype=np.uint8)),
    patch("open_gopro.demos.gui.util.cv2.imshow"),
    patch("open_gopro.demos.gui.util.cv2.waitKey", return_value=ord("q")),
    patch("open_gopro.demos.gui.util.cv2.destroyAllWindows"),
):
    BufferlessVideoCapture("udp://0.0.0.0:8554", printer=lambda _: None)
    assert capture.call_args.args[2] == [cv2.CAP_PROP_N_THREADS, 1, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 1000]
    join.assert_called_once()
    capture.return_value.release.assert_called_once()
print("PASS: gopro-webcam requests one FFmpeg decoder thread")
