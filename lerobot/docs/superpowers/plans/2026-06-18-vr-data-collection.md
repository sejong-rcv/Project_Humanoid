# VR Data Collection Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Record a `LeRobotDataset` from a VR stream (head-cam RGB + both controller 6-DoF poses) over ZMQ, with no robot/IK, reusing lerobot's dataset/Rerun/keyboard/video machinery.

**Architecture:** A single ZMQ SUB receiver (`VRReceiver`) consumes one combined JSON message per VR frame (`{t_capture, seq, head_image, left, right}`) and decodes it into a `VRFrame` (RGB image + 16 pose floats). A dedicated record script (`lerobot_record_vr.py`) builds the dataset features directly, runs its own fps-paced episode loop, applies a 1-frame action shift (`action[t] = pose[t+1]`), and calls lerobot's existing `LeRobotDataset`, `log_rerun_data`, `init_keyboard_listener`, and `VideoEncodingManager` helpers. Image, `observation.state`, and `action` all come from the same VR message, so they are frame-synchronized by construction.

**Tech Stack:** Python 3.12+, pyzmq, OpenCV (`cv2`), numpy, lerobot (datasets, configs, utils), draccus (CLI), pytest.

## Global Constraints

- Python 3.12+ (repo floor). Run all commands with `uv run` (not raw `python`/`pip`).
- `pyzmq` is an optional dependency under the `pyzmq-dep` extra — import it lazily/guarded via `require_package("pyzmq", extra="pyzmq-dep", import_name="zmq")`, never at module top level unguarded.
- `opencv-python-headless` and `numpy` are core deps — safe to import directly.
- Rerun (`rerun-sdk`) is under the `viz` extra and is already lazily required inside `init_rerun`/`log_rerun_data` — do not import `rerun` directly.
- All new `.py` files start with the Apache 2.0 license header used across the repo (copy from any file in `src/lerobot/`).
- `lerobot.vr` is NOT in the mypy-strict module list, so full type annotations are not mandatory; still annotate public signatures.
- Dataset frame contract (`lerobot.datasets.dataset_writer.add_frame` + `validate_frame`): each frame dict MUST contain a `"task"` key and MUST NOT contain any of `timestamp/frame_index/episode_index/index/task_index` (auto-added). Per-feature values must match the declared dtype/shape.
- State/action vector layout is fixed and ordered (16 floats): `left_ee.{x,y,z,qx,qy,qz,qw,gripper}` then `right_ee.{x,y,z,qx,qy,qz,qw,gripper}`. `gripper` is always `0.0` in v1.
- Quaternion order is scalar-last `[x, y, z, w]`, normalized on receive.
- Install for development/test: `uv sync --extra dataset --extra viz --extra pyzmq-dep` (adds dataset writing, Rerun, and ZMQ). Tests that write video also need `ffmpeg`; the integration test in this plan uses `video=False` to avoid that dependency.

---

### Task 1: VR message decoding + dataset feature schema (`vr_messages.py`)

Pure functions only — no ZMQ, no I/O. Fully unit-testable.

**Files:**
- Create: `src/lerobot/vr/__init__.py`
- Create: `src/lerobot/vr/vr_messages.py`
- Test: `tests/vr/test_vr_messages.py`

**Interfaces:**
- Produces (consumed by Tasks 2-4):
  - `VR_STATE_NAMES: list[str]` — the 16 ordered feature names.
  - `@dataclass VRFrame` with fields `image_rgb: np.ndarray`, `pose_values: dict[str, float]`, `t_capture: float`, `seq: int | None = None`.
  - `decode_image(image_b64: str, bgr_to_rgb: bool = False) -> np.ndarray` — `(H, W, 3)` uint8.
  - `normalize_quat(quat) -> tuple[float, float, float, float]` — scalar-last, unit norm; identity `(0,0,0,1)` if near-zero.
  - `poses_to_values(left: dict, right: dict) -> dict[str, float]` — 16 keys, gripper=0.0.
  - `decode_message(data: dict, bgr_to_rgb: bool = False) -> VRFrame`.
  - `build_vr_features(width: int, height: int, use_video: bool = True) -> dict[str, dict]` — the LeRobot features dict.

- [ ] **Step 1: Write the failing tests**

Create `tests/vr/test_vr_messages.py`:

```python
import base64

import cv2
import numpy as np
import pytest

from lerobot.vr.vr_messages import (
    VR_STATE_NAMES,
    VRFrame,
    build_vr_features,
    decode_image,
    decode_message,
    normalize_quat,
    poses_to_values,
)


def _encode_rgb_jpeg(image_rgb: np.ndarray, quality: int = 95) -> str:
    ok, buf = cv2.imencode(".jpg", image_rgb, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    assert ok
    return base64.b64encode(buf).decode("utf-8")


def test_state_names_are_16_ordered():
    assert len(VR_STATE_NAMES) == 16
    assert VR_STATE_NAMES[0] == "left_ee.x"
    assert VR_STATE_NAMES[7] == "left_ee.gripper"
    assert VR_STATE_NAMES[8] == "right_ee.x"
    assert VR_STATE_NAMES[15] == "right_ee.gripper"


def test_decode_image_roundtrip_preserves_rgb_channel_order():
    # Distinct per-channel values so a channel swap would be detectable.
    img = np.zeros((4, 6, 3), dtype=np.uint8)
    img[..., 0] = 200  # R
    img[..., 1] = 100  # G
    img[..., 2] = 50   # B
    decoded = decode_image(_encode_rgb_jpeg(img))
    assert decoded.shape == (4, 6, 3)
    assert decoded.dtype == np.uint8
    # JPEG is lossy; channel order must be preserved (R > G > B).
    mean = decoded.reshape(-1, 3).mean(axis=0)
    assert mean[0] > mean[1] > mean[2]


def test_normalize_quat_unit_norm():
    x, y, z, w = normalize_quat([0.0, 0.0, 0.0, 2.0])
    assert (x, y, z, w) == (0.0, 0.0, 0.0, 1.0)
    nx, ny, nz, nw = normalize_quat([1.0, 1.0, 1.0, 1.0])
    assert abs((nx**2 + ny**2 + nz**2 + nw**2) - 1.0) < 1e-6


def test_normalize_quat_zero_returns_identity():
    assert normalize_quat([0.0, 0.0, 0.0, 0.0]) == (0.0, 0.0, 0.0, 1.0)


def test_poses_to_values_keys_and_gripper_zero():
    left = {"pos": [1.0, 2.0, 3.0], "quat": [0.0, 0.0, 0.0, 1.0]}
    right = {"pos": [4.0, 5.0, 6.0], "quat": [0.0, 0.0, 0.0, 1.0]}
    values = poses_to_values(left, right)
    assert set(values) == set(VR_STATE_NAMES)
    assert values["left_ee.x"] == 1.0
    assert values["right_ee.z"] == 6.0
    assert values["left_ee.gripper"] == 0.0
    assert values["right_ee.gripper"] == 0.0


def test_decode_message_builds_vrframe():
    img = np.full((8, 8, 3), 128, dtype=np.uint8)
    data = {
        "t_capture": 123.5,
        "seq": 7,
        "head_image": _encode_rgb_jpeg(img),
        "left": {"pos": [0.1, 0.2, 0.3], "quat": [0.0, 0.0, 0.0, 1.0]},
        "right": {"pos": [0.4, 0.5, 0.6], "quat": [0.0, 0.0, 0.0, 1.0]},
    }
    frame = decode_message(data)
    assert isinstance(frame, VRFrame)
    assert frame.image_rgb.shape == (8, 8, 3)
    assert frame.t_capture == 123.5
    assert frame.seq == 7
    assert frame.pose_values["left_ee.x"] == pytest.approx(0.1)


def test_build_vr_features_schema():
    feats = build_vr_features(width=640, height=480, use_video=True)
    assert feats["action"] == {
        "dtype": "float32",
        "shape": (16,),
        "names": VR_STATE_NAMES,
    }
    assert feats["observation.state"]["shape"] == (16,)
    assert feats["observation.images.head"] == {
        "dtype": "video",
        "shape": (480, 640, 3),
        "names": ["height", "width", "channels"],
    }
    img_feats = build_vr_features(width=640, height=480, use_video=False)
    assert img_feats["observation.images.head"]["dtype"] == "image"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/vr/test_vr_messages.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'lerobot.vr'`.

- [ ] **Step 3: Create the package and implementation**

Create `src/lerobot/vr/__init__.py`:

```python
# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""VR data collection: receive head-cam + controller poses over ZMQ and record a LeRobotDataset."""
```

Create `src/lerobot/vr/vr_messages.py`:

```python
# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Pure decoding + schema helpers for the VR data-collection pipeline (no ZMQ, no I/O)."""

import base64
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

# Fixed, ordered 16-float state/action layout. gripper is always 0.0 in v1.
VR_STATE_NAMES: list[str] = [
    "left_ee.x",
    "left_ee.y",
    "left_ee.z",
    "left_ee.qx",
    "left_ee.qy",
    "left_ee.qz",
    "left_ee.qw",
    "left_ee.gripper",
    "right_ee.x",
    "right_ee.y",
    "right_ee.z",
    "right_ee.qx",
    "right_ee.qy",
    "right_ee.qz",
    "right_ee.qw",
    "right_ee.gripper",
]


@dataclass
class VRFrame:
    """A single decoded VR frame: head image + both controller poses."""

    image_rgb: np.ndarray  # (H, W, 3) uint8
    pose_values: dict[str, float] = field(default_factory=dict)  # keys == VR_STATE_NAMES
    t_capture: float = 0.0
    seq: int | None = None


def decode_image(image_b64: str, bgr_to_rgb: bool = False) -> np.ndarray:
    """Decode a base64 JPEG string into an (H, W, 3) uint8 array.

    cv2.imencode/imdecode preserve channel order through the JPEG round-trip, so if the
    VR sender encoded an RGB-ordered array the result is RGB. Set ``bgr_to_rgb=True`` only
    if the sender is known to produce BGR-ordered arrays.
    """
    img_bytes = base64.b64decode(image_b64)
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Failed to decode JPEG image from VR message")
    if bgr_to_rgb:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return frame


def normalize_quat(quat: Sequence[float]) -> tuple[float, float, float, float]:
    """Normalize a scalar-last [x, y, z, w] quaternion. Returns identity if near zero."""
    x, y, z, w = (float(v) for v in quat)
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm < 1e-8:
        return (0.0, 0.0, 0.0, 1.0)
    return (x / norm, y / norm, z / norm, w / norm)


def poses_to_values(left: dict[str, Any], right: dict[str, Any]) -> dict[str, float]:
    """Flatten both controller poses into the 16-key state/action dict (gripper=0.0)."""
    values: dict[str, float] = {}
    for side, ctrl in (("left", left), ("right", right)):
        pos = ctrl["pos"]
        qx, qy, qz, qw = normalize_quat(ctrl["quat"])
        values[f"{side}_ee.x"] = float(pos[0])
        values[f"{side}_ee.y"] = float(pos[1])
        values[f"{side}_ee.z"] = float(pos[2])
        values[f"{side}_ee.qx"] = qx
        values[f"{side}_ee.qy"] = qy
        values[f"{side}_ee.qz"] = qz
        values[f"{side}_ee.qw"] = qw
        values[f"{side}_ee.gripper"] = 0.0
    return values


def decode_message(data: dict[str, Any], bgr_to_rgb: bool = False) -> VRFrame:
    """Decode one VR JSON message into a VRFrame."""
    return VRFrame(
        image_rgb=decode_image(data["head_image"], bgr_to_rgb=bgr_to_rgb),
        pose_values=poses_to_values(data["left"], data["right"]),
        t_capture=float(data.get("t_capture", 0.0)),
        seq=data.get("seq"),
    )


def build_vr_features(width: int, height: int, use_video: bool = True) -> dict[str, dict]:
    """Build the LeRobot dataset features dict for the VR recorder."""
    return {
        "action": {
            "dtype": "float32",
            "shape": (len(VR_STATE_NAMES),),
            "names": VR_STATE_NAMES,
        },
        "observation.state": {
            "dtype": "float32",
            "shape": (len(VR_STATE_NAMES),),
            "names": VR_STATE_NAMES,
        },
        "observation.images.head": {
            "dtype": "video" if use_video else "image",
            "shape": (height, width, 3),
            "names": ["height", "width", "channels"],
        },
    }
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/vr/test_vr_messages.py -v`
Expected: PASS (7 tests).

- [ ] **Step 5: Commit**

```bash
git add src/lerobot/vr/__init__.py src/lerobot/vr/vr_messages.py tests/vr/test_vr_messages.py
git commit -m "feat(vr): add VR message decoding and dataset feature schema"
```

---

### Task 2: ZMQ receiver (`vr_receiver.py`) + mock publisher fixture

**Files:**
- Create: `src/lerobot/vr/vr_receiver.py`
- Create: `tests/vr/conftest.py`
- Test: `tests/vr/test_vr_receiver.py`

**Interfaces:**
- Consumes: `decode_message`, `VRFrame` from Task 1.
- Produces (consumed by Tasks 3-4):
  - `@dataclass VRReceiverConfig` fields: `address: str = "127.0.0.1"`, `port: int = 5557`, `timeout_ms: int = 1000`, `warmup_s: float = 2.0`, `width: int | None = None`, `height: int | None = None`, `image_input_is_bgr: bool = False`.
  - `class VRReceiver(config: VRReceiverConfig)` with: `is_connected: bool` (property), `width: int | None`, `height: int | None`, `connect() -> None`, `get_latest(timeout_ms: float | None = None) -> VRFrame`, `disconnect() -> None`.
  - `tests/vr/conftest.py` exposes a `vr_publisher` pytest fixture (factory) yielding a started `MockVRPublisher` with `.port`, `.width`, `.height`, `.stop()`.

- [ ] **Step 1: Write the mock publisher fixture + failing tests**

Create `tests/vr/conftest.py`:

```python
import base64
import json
import threading
import time

import cv2
import numpy as np
import pytest

try:
    import zmq
except ImportError:  # pyzmq is an optional extra; tests that need it skip via the fixture below.
    zmq = None


def _encode_rgb_jpeg(image_rgb: np.ndarray, quality: int = 90) -> str:
    ok, buf = cv2.imencode(".jpg", image_rgb, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    assert ok
    return base64.b64encode(buf).decode("utf-8")


class MockVRPublisher:
    """Background ZMQ PUB that emits synthetic VR messages with a monotonically moving pose.

    left_ee.x and right_ee.y both advance by 0.01 per published frame, so tests can verify
    ordering and the 1-frame action shift.
    """

    def __init__(self, port: int = 5560, width: int = 64, height: int = 48, fps: int = 120):
        self.port = port
        self.width = width
        self.height = height
        self.fps = fps
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.PUB)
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
        # Solid RGB image (R>G>B) lets the receiver test confirm channel order.
        img = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        img[..., 0] = 200
        img[..., 1] = 100
        img[..., 2] = 50
        encoded = _encode_rgb_jpeg(img)
        while self._running:
            self.seq += 1
            t = self.seq * 0.01
            message = {
                "t_capture": time.time(),
                "seq": self.seq,
                "head_image": encoded,
                "left": {"pos": [t, 0.0, 0.0], "quat": [0.0, 0.0, 0.0, 1.0]},
                "right": {"pos": [0.0, t, 0.0], "quat": [0.0, 0.0, 0.0, 1.0]},
            }
            try:
                self.socket.send_string(json.dumps(message), zmq.NOBLOCK)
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

    def _make(port: int = 5560, width: int = 64, height: int = 48, fps: int = 120) -> MockVRPublisher:
        pub = MockVRPublisher(port=port, width=width, height=height, fps=fps)
        pub.start()
        publishers.append(pub)
        return pub

    yield _make

    for pub in publishers:
        pub.stop()
```

Create `tests/vr/test_vr_receiver.py`:

```python
import numpy as np
import pytest

pytest.importorskip("zmq")

from lerobot.vr.vr_receiver import VRReceiver, VRReceiverConfig


def test_receiver_connects_and_returns_decoded_frame(vr_publisher):
    pub = vr_publisher(port=5561, width=64, height=48)
    receiver = VRReceiver(VRReceiverConfig(address="127.0.0.1", port=5561, warmup_s=3.0))
    receiver.connect()
    try:
        assert receiver.is_connected
        # Resolution auto-detected from the first frame.
        assert (receiver.height, receiver.width) == (48, 64)

        frame = receiver.get_latest(timeout_ms=2000)
        assert frame.image_rgb.shape == (48, 64, 3)
        assert frame.image_rgb.dtype == np.uint8
        mean = frame.image_rgb.reshape(-1, 3).mean(axis=0)
        assert mean[0] > mean[1] > mean[2]  # RGB order preserved
        assert set(frame.pose_values) >= {"left_ee.x", "right_ee.y", "left_ee.gripper"}
        assert frame.pose_values["left_ee.gripper"] == 0.0
        assert frame.seq is not None
    finally:
        receiver.disconnect()
        assert not receiver.is_connected


def test_get_latest_raises_timeout_when_no_publisher():
    receiver = VRReceiver(VRReceiverConfig(address="127.0.0.1", port=5562, warmup_s=0.5))
    with pytest.raises(ConnectionError):
        receiver.connect()  # no publisher -> warmup yields no frame
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/vr/test_vr_receiver.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'lerobot.vr.vr_receiver'`.

- [ ] **Step 3: Implement the receiver**

Create `src/lerobot/vr/vr_receiver.py`:

```python
# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""ZMQ SUB receiver for the combined VR stream (head image + both controller poses)."""

import json
import logging
import time
from dataclasses import dataclass
from threading import Event, Lock, Thread
from typing import TYPE_CHECKING

from lerobot.utils.errors import DeviceNotConnectedError
from lerobot.utils.import_utils import _zmq_available, require_package
from lerobot.vr.vr_messages import VRFrame, decode_message

if TYPE_CHECKING or _zmq_available:
    import zmq
else:
    zmq = None

logger = logging.getLogger(__name__)


@dataclass
class VRReceiverConfig:
    address: str = "127.0.0.1"
    port: int = 5557
    timeout_ms: int = 1000
    warmup_s: float = 2.0
    # Dataset image resolution. Leave None to auto-detect from the first received frame.
    width: int | None = None
    height: int | None = None
    # Set True only if the VR sender encodes BGR-ordered arrays.
    image_input_is_bgr: bool = False


class VRReceiver:
    """Subscribes to a VR PUB socket and keeps the latest decoded VRFrame available."""

    def __init__(self, config: VRReceiverConfig):
        require_package("pyzmq", extra="pyzmq-dep", import_name="zmq")
        self.config = config
        self.address = config.address
        self.port = config.port
        self.timeout_ms = config.timeout_ms
        self.bgr_to_rgb = config.image_input_is_bgr
        self.width = config.width
        self.height = config.height

        self.context: "zmq.Context | None" = None
        self.socket: "zmq.Socket | None" = None
        self._connected = False

        self.thread: Thread | None = None
        self.stop_event: Event | None = None
        self.frame_lock = Lock()
        self.latest_frame: VRFrame | None = None
        self.new_frame_event = Event()

    def __str__(self) -> str:
        return f"VRReceiver({self.address}:{self.port})"

    @property
    def is_connected(self) -> bool:
        return self._connected and self.socket is not None

    def connect(self) -> None:
        if self._connected:
            raise RuntimeError(f"{self} is already connected")
        try:
            self.context = zmq.Context()
            self.socket = self.context.socket(zmq.SUB)
            self.socket.setsockopt_string(zmq.SUBSCRIBE, "")
            self.socket.setsockopt(zmq.RCVTIMEO, self.timeout_ms)
            self.socket.setsockopt(zmq.CONFLATE, True)
            self.socket.connect(f"tcp://{self.address}:{self.port}")
            self._connected = True

            first = self._recv_decode_blocking(self.config.warmup_s)
            if first is None:
                raise ConnectionError(f"{self} received no frame during warmup ({self.config.warmup_s}s)")
            with self.frame_lock:
                self.latest_frame = first
            if self.width is None or self.height is None:
                self.height, self.width = first.image_rgb.shape[:2]
                logger.info(f"{self} resolution detected: {self.width}x{self.height}")

            self._start_read_thread()
            logger.info(f"{self} connected.")
        except Exception:
            self._cleanup()
            raise

    def _recv_decode_blocking(self, timeout_s: float) -> VRFrame | None:
        deadline = time.perf_counter() + timeout_s
        while time.perf_counter() < deadline:
            try:
                message = self.socket.recv_string()
            except zmq.Again:
                continue
            try:
                return decode_message(json.loads(message), bgr_to_rgb=self.bgr_to_rgb)
            except Exception as e:
                logger.warning(f"{self} failed to decode warmup message: {e}")
                continue
        return None

    def _read_loop(self) -> None:
        stop_event = self.stop_event
        assert stop_event is not None
        failures = 0
        while not stop_event.is_set():
            try:
                message = self.socket.recv_string()
            except zmq.Again:
                continue
            except Exception as e:
                failures += 1
                logger.warning(f"{self} recv error: {e}")
                if failures > 10:
                    logger.error(f"{self} exceeded max consecutive recv failures; stopping read loop.")
                    break
                continue
            try:
                frame = decode_message(json.loads(message), bgr_to_rgb=self.bgr_to_rgb)
            except Exception as e:
                logger.warning(f"{self} decode error: {e}")
                continue
            with self.frame_lock:
                self.latest_frame = frame
            self.new_frame_event.set()
            failures = 0

    def _start_read_thread(self) -> None:
        self.stop_event = Event()
        self.thread = Thread(target=self._read_loop, daemon=True, name=f"{self}_read_loop")
        self.thread.start()

    def get_latest(self, timeout_ms: float | None = None) -> VRFrame:
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected")
        timeout_s = (self.timeout_ms if timeout_ms is None else timeout_ms) / 1000.0
        deadline = time.perf_counter() + timeout_s
        while True:
            with self.frame_lock:
                if self.latest_frame is not None:
                    self.new_frame_event.clear()
                    return self.latest_frame
            if time.perf_counter() > deadline:
                raise TimeoutError(f"{self} no frame within {timeout_s * 1000:.0f} ms")
            self.new_frame_event.wait(timeout=0.005)

    def _cleanup(self) -> None:
        self._connected = False
        if self.socket is not None:
            self.socket.close()
            self.socket = None
        if self.context is not None:
            self.context.term()
            self.context = None

    def disconnect(self) -> None:
        if self.stop_event is not None:
            self.stop_event.set()
        if self.thread is not None and self.thread.is_alive():
            self.thread.join(timeout=2.0)
        self.thread = None
        self.stop_event = None
        self._cleanup()
        with self.frame_lock:
            self.latest_frame = None
            self.new_frame_event.clear()
        logger.info(f"{self} disconnected.")
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/vr/test_vr_receiver.py -v`
Expected: PASS (2 tests). If `test_receiver_connects...` is flaky on the ZMQ PUB/SUB slow-joiner, the 3s warmup covers it; rerun once if needed.

- [ ] **Step 5: Commit**

```bash
git add src/lerobot/vr/vr_receiver.py tests/vr/conftest.py tests/vr/test_vr_receiver.py
git commit -m "feat(vr): add ZMQ VRReceiver with mock publisher test fixture"
```

---

### Task 3: Frame shifter + record loop (`lerobot_record_vr.py`, part 1)

The 1-frame action shift and the fps-paced loop, isolated from CLI/dataset-creation so they can be unit-tested with fakes.

**Files:**
- Create: `src/lerobot/scripts/lerobot_record_vr.py` (FrameShifter + vr_record_loop only in this task)
- Test: `tests/vr/test_record_vr.py`

**Interfaces:**
- Consumes: `build_dataset_frame` (`lerobot.utils.feature_utils`), `ACTION`/`OBS_STR` (`lerobot.utils.constants`), `precise_sleep` (`lerobot.utils.robot_utils`), `log_rerun_data` (`lerobot.utils.visualization_utils`), `VRFrame`/`build_vr_features` (Task 1), `VRReceiver` (Task 2).
- Produces (consumed by Task 4):
  - `class FrameShifter(features: dict, task: str, shift_action: bool = True)` with `push(obs_values: dict, pose_values: dict) -> dict | None` and `reset() -> None`.
  - `vr_record_loop(receiver, events, *, fps, control_time_s, task, dataset=None, shift_action=True, display_data=False, display_compressed_images=False, get_timeout_ms=1000) -> None`.

- [ ] **Step 1: Write the failing tests**

Create `tests/vr/test_record_vr.py`:

```python
import numpy as np

from lerobot.vr.vr_messages import VR_STATE_NAMES, build_vr_features
from lerobot.scripts.lerobot_record_vr import FrameShifter, vr_record_loop


FEATURES = build_vr_features(width=8, height=8, use_video=False)


def _pose(x: float) -> dict:
    # All 16 names present; left_ee.x carries the marker value `x`.
    values = {name: 0.0 for name in VR_STATE_NAMES}
    values["left_ee.x"] = x
    return values


def _obs(x: float) -> dict:
    return {"head": np.zeros((8, 8, 3), dtype=np.uint8), **_pose(x)}


def test_frameshifter_pairs_observation_with_next_pose():
    shifter = FrameShifter(FEATURES, task="t", shift_action=True)
    # First push completes no pair.
    assert shifter.push(_obs(0.0), _pose(0.0)) is None
    # Second push emits frame for obs0 with action = pose1.
    frame1 = shifter.push(_obs(1.0), _pose(1.0))
    assert frame1 is not None
    assert frame1["observation.state"][0] == 0.0  # obs0 state
    assert frame1["action"][0] == 1.0             # next pose
    assert frame1["task"] == "t"
    frame2 = shifter.push(_obs(2.0), _pose(2.0))
    assert frame2["observation.state"][0] == 1.0
    assert frame2["action"][0] == 2.0


def test_frameshifter_no_shift_uses_same_tick():
    shifter = FrameShifter(FEATURES, task="t", shift_action=False)
    frame = shifter.push(_obs(5.0), _pose(5.0))
    assert frame is not None
    assert frame["observation.state"][0] == 5.0
    assert frame["action"][0] == 5.0


def test_frameshifter_reset_drops_pending():
    shifter = FrameShifter(FEATURES, task="t", shift_action=True)
    shifter.push(_obs(0.0), _pose(0.0))
    shifter.reset()
    # After reset the next push starts a fresh pair (returns None again).
    assert shifter.push(_obs(9.0), _pose(9.0)) is None


class _FakeReceiver:
    def __init__(self, poses):
        self._frames = [
            type("F", (), {"image_rgb": np.zeros((8, 8, 3), dtype=np.uint8), "pose_values": _pose(x), "seq": i})()
            for i, x in enumerate(poses)
        ]
        self._i = 0

    def get_latest(self, timeout_ms=None):
        frame = self._frames[min(self._i, len(self._frames) - 1)]
        self._i += 1
        return frame


class _FakeDataset:
    def __init__(self, features):
        self.features = features
        self.frames = []

    def add_frame(self, frame):
        self.frames.append(frame)


def test_vr_record_loop_writes_shifted_frames():
    receiver = _FakeReceiver(poses=[0.0, 1.0, 2.0, 3.0])
    dataset = _FakeDataset(FEATURES)
    events = {"exit_early": False, "rerecord_episode": False, "stop_recording": False}
    # Short wall-clock window at high fps; assert the shift relationship on what was written.
    vr_record_loop(
        receiver, events, fps=200, control_time_s=0.05, task="t", dataset=dataset, shift_action=True
    )
    assert len(dataset.frames) >= 2
    for k in range(len(dataset.frames) - 1):
        assert dataset.frames[k]["action"][0] == dataset.frames[k + 1]["observation.state"][0]


def test_vr_record_loop_idle_mode_writes_nothing():
    receiver = _FakeReceiver(poses=[0.0, 1.0])
    events = {"exit_early": False, "rerecord_episode": False, "stop_recording": False}
    # dataset=None -> idle/reset phase: must not raise and must not require a dataset.
    vr_record_loop(receiver, events, fps=200, control_time_s=0.03, task="t", dataset=None)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/vr/test_record_vr.py -v`
Expected: FAIL with `ImportError: cannot import name 'FrameShifter'` (module/file does not exist yet).

- [ ] **Step 3: Implement FrameShifter + vr_record_loop**

Create `src/lerobot/scripts/lerobot_record_vr.py` with this initial content (Task 4 appends the config + entry point):

```python
#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Record a LeRobotDataset from a VR stream (head cam + both controller poses) over ZMQ.

No robot, no IK: controller poses are recorded directly as ``observation.state`` and (with a
1-frame shift) as ``action``; the VR head cam is ``observation.images.head``.
"""

import logging
import time
from typing import Any

from lerobot.utils.constants import ACTION, OBS_STR
from lerobot.utils.feature_utils import build_dataset_frame
from lerobot.utils.robot_utils import precise_sleep
from lerobot.utils.visualization_utils import log_rerun_data


class FrameShifter:
    """Builds dataset frames, optionally shifting the action one step ahead of the observation.

    With ``shift_action=True`` (default), ``push`` returns the frame for the *previous*
    observation paired with the *current* pose as its action (``action[t] = pose[t+1]``),
    and returns ``None`` on the first push (no completed pair yet). The final, un-paired
    observation of an episode is dropped (never emitted).
    """

    def __init__(self, features: dict[str, dict], task: str, shift_action: bool = True):
        self.features = features
        self.task = task
        self.shift_action = shift_action
        self._pending_obs_frame: dict[str, Any] | None = None

    def push(self, obs_values: dict[str, Any], pose_values: dict[str, float]) -> dict[str, Any] | None:
        obs_frame = build_dataset_frame(self.features, obs_values, prefix=OBS_STR)
        action_frame = build_dataset_frame(self.features, pose_values, prefix=ACTION)
        if not self.shift_action:
            return {**obs_frame, **action_frame, "task": self.task}

        completed: dict[str, Any] | None = None
        if self._pending_obs_frame is not None:
            completed = {**self._pending_obs_frame, **action_frame, "task": self.task}
        self._pending_obs_frame = obs_frame
        return completed

    def reset(self) -> None:
        self._pending_obs_frame = None


def vr_record_loop(
    receiver,
    events: dict[str, bool],
    *,
    fps: int,
    control_time_s: float,
    task: str,
    dataset=None,
    shift_action: bool = True,
    display_data: bool = False,
    display_compressed_images: bool = False,
    get_timeout_ms: float = 1000,
) -> None:
    """Run one fps-paced loop. If ``dataset`` is None, runs an idle/reset phase (no frames written)."""
    control_interval = 1.0 / fps
    shifter = FrameShifter(dataset.features, task, shift_action) if dataset is not None else None
    last_seq: int | None = None
    stale_count = 0

    start_t = time.perf_counter()
    timestamp = 0.0
    while timestamp < control_time_s:
        loop_t = time.perf_counter()
        if events["exit_early"]:
            events["exit_early"] = False
            break

        try:
            vr = receiver.get_latest(timeout_ms=get_timeout_ms)
        except TimeoutError:
            logging.warning("No VR frame within timeout; skipping tick.")
            timestamp = time.perf_counter() - start_t
            continue

        if vr.seq is not None and vr.seq == last_seq:
            stale_count += 1
            if stale_count % 30 == 0:
                logging.warning(f"VR stream stale: same frame seq={vr.seq} reused {stale_count} times.")
        else:
            stale_count = 0
        last_seq = vr.seq

        obs_values = {"head": vr.image_rgb, **vr.pose_values}

        if display_data:
            log_rerun_data(
                observation=obs_values,
                action=vr.pose_values,
                compress_images=display_compressed_images,
            )

        if dataset is not None:
            frame = shifter.push(obs_values, vr.pose_values)
            if frame is not None:
                dataset.add_frame(frame)

        dt_s = time.perf_counter() - loop_t
        sleep_time_s = control_interval - dt_s
        if sleep_time_s < 0:
            logging.warning(
                f"VR record loop running slower ({1 / max(dt_s, 1e-9):.1f} Hz) than target FPS ({fps} Hz)."
            )
        precise_sleep(max(sleep_time_s, 0.0))
        timestamp = time.perf_counter() - start_t
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/vr/test_record_vr.py -v`
Expected: PASS (5 tests).

- [ ] **Step 5: Commit**

```bash
git add src/lerobot/scripts/lerobot_record_vr.py tests/vr/test_record_vr.py
git commit -m "feat(vr): add frame shifter and fps-paced VR record loop"
```

---

### Task 4: Orchestration, CLI entry, console script + end-to-end test (`lerobot_record_vr.py`, part 2)

**Files:**
- Modify: `src/lerobot/scripts/lerobot_record_vr.py` (append config + `record_vr` + CLI + `main`)
- Modify: `pyproject.toml` (add `lerobot-record-vr` console script)
- Test: `tests/vr/test_record_vr.py` (append integration test)

**Interfaces:**
- Consumes: `DatasetRecordConfig` (`lerobot.configs.dataset`), `parser` (`lerobot.configs`), `LeRobotDataset`/`VideoEncodingManager` (`lerobot.datasets`), `init_keyboard_listener`/`is_headless` (`lerobot.common.control_utils`), `init_logging`/`log_say` (`lerobot.utils.utils`), `init_rerun` (`lerobot.utils.visualization_utils`), `build_vr_features` (Task 1), `VRReceiver`/`VRReceiverConfig` (Task 2), `FrameShifter`/`vr_record_loop` (Task 3).
- Produces: `@dataclass RecordVRConfig`, `record_vr(cfg: RecordVRConfig) -> LeRobotDataset`, `main()`.

- [ ] **Step 1: Write the failing integration test**

Append to `tests/vr/test_record_vr.py`:

```python
import pytest

pytest.importorskip("zmq")


def test_record_vr_end_to_end(tmp_path, vr_publisher):
    from lerobot.configs.dataset import DatasetRecordConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.vr.vr_receiver import VRReceiverConfig
    from lerobot.scripts.lerobot_record_vr import RecordVRConfig, record_vr

    vr_publisher(port=5563, width=64, height=48)

    cfg = RecordVRConfig(
        dataset=DatasetRecordConfig(
            repo_id="test/vr_dataset",
            single_task="vr test task",
            root=str(tmp_path / "vr_ds"),
            fps=10,
            episode_time_s=1.0,
            reset_time_s=0.0,
            num_episodes=1,
            video=False,           # avoid ffmpeg dependency in tests
            push_to_hub=False,
        ),
        vr=VRReceiverConfig(address="127.0.0.1", port=5563, warmup_s=3.0),
        shift_action=True,
        display_data=False,
        play_sounds=False,
    )

    dataset = record_vr(cfg)

    assert dataset.num_episodes == 1
    assert "action" in dataset.features
    assert dataset.features["observation.state"]["shape"] == (16,)
    assert dataset.features["observation.images.head"]["shape"] == (48, 64, 3)

    # Reload and verify the 1-frame shift + gripper placeholder on stored frames.
    reloaded = LeRobotDataset(cfg.dataset.repo_id, root=cfg.dataset.root)
    assert len(reloaded) >= 2
    s0 = reloaded[0]
    s1 = reloaded[1]
    # action[0] == state[1]  (action is the next observation's pose)
    assert float(s0["action"][0]) == pytest.approx(float(s1["observation.state"][0]))
    # gripper columns (indices 7 and 15) are always 0.0
    assert float(s0["observation.state"][7]) == 0.0
    assert float(s0["action"][15]) == 0.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/vr/test_record_vr.py::test_record_vr_end_to_end -v`
Expected: FAIL with `ImportError: cannot import name 'RecordVRConfig'`.

- [ ] **Step 3: Append config + orchestration + CLI to `lerobot_record_vr.py`**

Add these imports to the existing import block at the top of `src/lerobot/scripts/lerobot_record_vr.py`:

```python
from dataclasses import dataclass, field

from lerobot.common.control_utils import init_keyboard_listener, is_headless
from lerobot.configs import parser
from lerobot.configs.dataset import DatasetRecordConfig
from lerobot.datasets import LeRobotDataset, VideoEncodingManager
from lerobot.utils.utils import init_logging, log_say
from lerobot.utils.visualization_utils import init_rerun
from lerobot.vr.vr_messages import build_vr_features
from lerobot.vr.vr_receiver import VRReceiver, VRReceiverConfig
```

Append to the end of the file:

```python
@dataclass
class RecordVRConfig:
    dataset: DatasetRecordConfig
    vr: VRReceiverConfig = field(default_factory=VRReceiverConfig)
    # Shift action one frame ahead of the observation (action[t] = pose[t+1]).
    shift_action: bool = True
    # Visualize observations + actions live in Rerun.
    display_data: bool = False
    display_ip: str | None = None
    display_port: int | None = None
    display_compressed_images: bool = False
    play_sounds: bool = True
    resume: bool = False


def record_vr(cfg: RecordVRConfig) -> LeRobotDataset:
    init_logging()

    if cfg.display_data:
        init_rerun(session_name="vr_recording", ip=cfg.display_ip, port=cfg.display_port)
    display_compressed_images = (
        True
        if (cfg.display_data and cfg.display_ip is not None and cfg.display_port is not None)
        else cfg.display_compressed_images
    )

    image_writer_threads = cfg.dataset.num_image_writer_threads_per_camera  # one camera: head

    receiver = VRReceiver(cfg.vr)
    dataset: LeRobotDataset | None = None
    listener = None
    try:
        receiver.connect()  # connect first so the feature resolution matches the actual stream
        features = build_vr_features(receiver.width, receiver.height, use_video=cfg.dataset.video)

        if cfg.resume:
            dataset = LeRobotDataset.resume(
                cfg.dataset.repo_id,
                root=cfg.dataset.root,
                batch_encoding_size=cfg.dataset.video_encoding_batch_size,
                camera_encoder=cfg.dataset.camera_encoder,
                encoder_threads=cfg.dataset.encoder_threads,
                streaming_encoding=cfg.dataset.streaming_encoding,
                encoder_queue_maxsize=cfg.dataset.encoder_queue_maxsize,
                image_writer_processes=cfg.dataset.num_image_writer_processes,
                image_writer_threads=image_writer_threads,
            )
        else:
            repo_name = cfg.dataset.repo_id.split("/", 1)[-1]
            if repo_name.startswith("eval_"):
                raise ValueError("Dataset names starting with 'eval_' are reserved for policy evaluation.")
            cfg.dataset.stamp_repo_id()
            dataset = LeRobotDataset.create(
                cfg.dataset.repo_id,
                cfg.dataset.fps,
                root=cfg.dataset.root,
                robot_type="vr",
                features=features,
                use_videos=cfg.dataset.video,
                image_writer_processes=cfg.dataset.num_image_writer_processes,
                image_writer_threads=image_writer_threads,
                batch_encoding_size=cfg.dataset.video_encoding_batch_size,
                camera_encoder=cfg.dataset.camera_encoder,
                encoder_threads=cfg.dataset.encoder_threads,
                streaming_encoding=cfg.dataset.streaming_encoding,
                encoder_queue_maxsize=cfg.dataset.encoder_queue_maxsize,
            )

        listener, events = init_keyboard_listener()

        with VideoEncodingManager(dataset):
            recorded_episodes = 0
            while recorded_episodes < cfg.dataset.num_episodes and not events["stop_recording"]:
                log_say(f"Recording episode {dataset.num_episodes}", cfg.play_sounds)
                vr_record_loop(
                    receiver,
                    events,
                    fps=cfg.dataset.fps,
                    control_time_s=cfg.dataset.episode_time_s,
                    task=cfg.dataset.single_task,
                    dataset=dataset,
                    shift_action=cfg.shift_action,
                    display_data=cfg.display_data,
                    display_compressed_images=display_compressed_images,
                    get_timeout_ms=cfg.vr.timeout_ms,
                )

                if not events["stop_recording"] and (
                    (recorded_episodes < cfg.dataset.num_episodes - 1) or events["rerecord_episode"]
                ):
                    if cfg.dataset.reset_time_s > 0:
                        log_say("Reset the environment", cfg.play_sounds)
                        vr_record_loop(
                            receiver,
                            events,
                            fps=cfg.dataset.fps,
                            control_time_s=cfg.dataset.reset_time_s,
                            task=cfg.dataset.single_task,
                            dataset=None,
                            display_data=cfg.display_data,
                            display_compressed_images=display_compressed_images,
                            get_timeout_ms=cfg.vr.timeout_ms,
                        )

                if events["rerecord_episode"]:
                    log_say("Re-record episode", cfg.play_sounds)
                    events["rerecord_episode"] = False
                    events["exit_early"] = False
                    dataset.clear_episode_buffer()
                    continue

                dataset.save_episode()
                recorded_episodes += 1
    finally:
        log_say("Stop recording", cfg.play_sounds, blocking=True)
        if dataset is not None:
            dataset.finalize()
        if receiver.is_connected:
            receiver.disconnect()
        if not is_headless() and listener is not None:
            listener.stop()
        if cfg.dataset.push_to_hub:
            if dataset is not None and dataset.num_episodes > 0:
                dataset.push_to_hub(tags=cfg.dataset.tags, private=cfg.dataset.private)
            else:
                logging.warning("No episodes saved — skipping push to hub")
        log_say("Exiting", cfg.play_sounds)

    return dataset


@parser.wrap()
def _record_vr_cli(cfg: RecordVRConfig) -> LeRobotDataset:
    return record_vr(cfg)


def main():
    _record_vr_cli()


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Add the console script to `pyproject.toml`**

In the `[project.scripts]` block, add this line right after the existing `lerobot-record=...` line:

```toml
lerobot-record-vr="lerobot.scripts.lerobot_record_vr:main"
```

- [ ] **Step 5: Run the integration test to verify it passes**

Run: `uv run pytest tests/vr/test_record_vr.py::test_record_vr_end_to_end -v`
Expected: PASS. (Needs `pyzmq` + `dataset` extras installed: `uv sync --extra dataset --extra viz --extra pyzmq-dep`.)

- [ ] **Step 6: Run the full VR test suite + lint**

Run: `uv run pytest tests/vr -v`
Expected: PASS (all tests from Tasks 1-4).

Run: `pre-commit run --files src/lerobot/vr/__init__.py src/lerobot/vr/vr_messages.py src/lerobot/vr/vr_receiver.py src/lerobot/scripts/lerobot_record_vr.py tests/vr/conftest.py tests/vr/test_vr_messages.py tests/vr/test_vr_receiver.py tests/vr/test_record_vr.py pyproject.toml`
Expected: PASS (ruff/format/etc.). Fix any reported issues and re-run.

- [ ] **Step 7: Commit**

```bash
git add src/lerobot/scripts/lerobot_record_vr.py pyproject.toml tests/vr/test_record_vr.py
git commit -m "feat(vr): add record_vr orchestration, CLI entry, and end-to-end test"
```

---

## How to run (after implementation)

The VR operator publishes the agreed JSON message on a ZMQ PUB socket (see `src/lerobot/vr/DESIGN.md` §6 for the wire spec). Then on the lerobot machine:

```bash
lerobot-record-vr \
  --dataset.repo_id=${HF_USER}/vr_pickplace \
  --dataset.single_task="Pick the cube and place it in the box" \
  --dataset.fps=30 \
  --dataset.num_episodes=20 \
  --dataset.episode_time_s=30 \
  --vr.address=192.168.0.42 \
  --vr.port=5557 \
  --display_data=true
```

Arrow keys control episodes (→ end episode early, ← re-record, Esc stop), exactly like `lerobot-record`.

## Notes / deviations from the design doc

- **Rerun pairing:** the loop logs the *live* per-tick `(observation, pose)` each frame (named scalar plots + head image), rather than the shifted recorded pairing. This keeps the operator's view real-time and the plots named; the dataset still stores the shifted action. A 1-frame difference between display and stored action is negligible for monitoring.
- **Resolution:** `VRReceiver` connects before dataset creation and auto-detects `width`/`height` from the first frame, so the dataset image feature always matches the actual stream (override via `--vr.width/--vr.height`).
- **`valid` flag:** the message schema includes `left.valid`/`right.valid`, but v1 records poses as-is and does not warn on `valid:false`. Add a warning/handling pass when tracking-loss robustness is needed (design doc §9).
