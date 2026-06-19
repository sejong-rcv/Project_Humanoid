import json
import threading
import time

import numpy as np
import pytest

try:
    import zmq
except ImportError:  # pyzmq is an optional extra; tests that need it skip via the fixture below.
    zmq = None


class MockVRPublisher:
    """Background ZMQ PUB that emits synthetic VR messages with a monotonically moving pose.

    Sends ZMQ multipart messages: [json_bytes, raw_image_bytes].
    Default channel count is 4 (RGBA) to exercise the alpha-drop path.

    left_ee.x and right_ee.y both advance by 0.01 per published frame, so tests can verify
    ordering and the 1-frame action shift.
    """

    def __init__(
        self,
        port: int = 5560,
        width: int = 64,
        height: int = 48,
        fps: int = 120,
        c: int = 4,
        order: str = "RGBA",
        flip_v: bool = False,
    ):
        self.port = port
        self.width = width
        self.height = height
        self.fps = fps
        self.c = c
        self.order = order
        self.flip_v = flip_v
        self.ep = "2026-06-18T00:00:00Z"
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.PUB)
        self.socket.setsockopt(zmq.SNDHWM, 4)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.bind(f"tcp://*:{port}")
        self._running = False
        self._thread: threading.Thread | None = None
        self.seq = 0

    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        # Build a synthetic raw image with detectable per-channel values.
        # R=200, G=100, B=50, A=255 (if c==4) — RGB order preserved after alpha drop.
        h, w, c = self.height, self.width, self.c
        img = np.zeros((h, w, c), dtype=np.uint8)
        img[..., 0] = 200  # R (or B for BGR orders — but tests use RGB/RGBA)
        img[..., 1] = 100  # G
        img[..., 2] = 50   # B
        if c == 4:
            img[..., 3] = 255  # A
        raw_bytes = img.tobytes()

        while self._running:
            self.seq += 1
            t = self.seq * 0.01
            meta = {
                "t_capture": time.time(),
                "seq": self.seq,
                "ep": self.ep,
                "image": {
                    "h": h,
                    "w": w,
                    "c": c,
                    "order": self.order,
                    "flip_v": self.flip_v,
                },
                "left": {"pos": [t, 0.0, 0.0], "quat": [0.0, 0.0, 0.0, 1.0]},
                "right": {"pos": [0.0, t, 0.0], "quat": [0.0, 0.0, 0.0, 1.0]},
            }
            json_bytes = json.dumps(meta).encode("utf-8")
            try:
                self.socket.send_multipart([json_bytes, raw_bytes], zmq.NOBLOCK)
            except zmq.Again:
                pass
            time.sleep(1.0 / self.fps)

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self.socket.close()
        self.context.term()


@pytest.fixture
def vr_publisher():
    if zmq is None:
        pytest.skip("pyzmq not installed (install with: uv sync --extra pyzmq-dep)")
    publishers: list[MockVRPublisher] = []

    def _make(
        port: int = 5560,
        width: int = 64,
        height: int = 48,
        fps: int = 120,
        c: int = 4,
        order: str = "RGBA",
        flip_v: bool = False,
    ) -> MockVRPublisher:
        pub = MockVRPublisher(
            port=port, width=width, height=height, fps=fps,
            c=c, order=order, flip_v=flip_v,
        )
        pub.start()
        publishers.append(pub)
        return pub

    yield _make

    for pub in publishers:
        pub.stop()
