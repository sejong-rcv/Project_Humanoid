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
from vr_lerobot_recorder.vr_messages import VRFrame, decode_message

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
    # Low recv high-water mark: drop old frames under congestion to keep the latest.
    # CONFLATE is intentionally not used — it does not support multipart messages.
    rcvhwm: int = 4


class VRReceiver:
    """Subscribes to a VR PUB socket and keeps the latest decoded VRFrame available."""

    def __init__(self, config: VRReceiverConfig):
        require_package("pyzmq", extra="pyzmq-dep", import_name="zmq")
        self.config = config
        self.address = config.address
        self.port = config.port
        self.timeout_ms = config.timeout_ms
        # Resolution auto-detected only when the publisher includes an image.
        self.width: int | None = None
        self.height: int | None = None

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
            # CONFLATE was dropped because it does not support multipart messages.
            # Low RCVHWM + the draining read-loop give latest-frame-under-congestion.
            self.socket.setsockopt(zmq.RCVHWM, self.config.rcvhwm)
            self.socket.connect(f"tcp://{self.address}:{self.port}")
            self._connected = True

            first = self._recv_decode_blocking(self.config.warmup_s)
            if first is None:
                raise ConnectionError(f"{self} received no frame during warmup ({self.config.warmup_s}s)")
            with self.frame_lock:
                self.latest_frame = first
            if first.image_rgb is not None:
                self.height, self.width = first.image_rgb.shape[:2]
                logger.info(f"{self} resolution detected: {self.width}x{self.height}")
            else:
                logger.info(f"{self} connected to pose-only stream.")

            self._start_read_thread()
            logger.info(f"{self} connected.")
        except Exception:
            self._cleanup()
            raise

    def _recv_decode_blocking(self, timeout_s: float) -> VRFrame | None:
        deadline = time.perf_counter() + timeout_s
        while time.perf_counter() < deadline:
            try:
                parts = self.socket.recv_multipart()
            except zmq.Again:
                continue
            if len(parts) not in (1, 2):
                logger.warning(f"{self} expected 1- or 2-part message, got {len(parts)}; skipping")
                continue
            try:
                return decode_message(json.loads(parts[0]), parts[1] if len(parts) == 2 else None)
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
                parts = self.socket.recv_multipart()
            except zmq.Again:
                continue
            except Exception as e:
                failures += 1
                logger.warning(f"{self} recv error: {e}")
                if failures > 10:
                    logger.error(f"{self} exceeded max consecutive recv failures; stopping read loop.")
                    break
                continue
            if len(parts) not in (1, 2):
                logger.warning(f"{self} expected 1- or 2-part message, got {len(parts)}; skipping")
                continue
            try:
                frame = decode_message(json.loads(parts[0]), parts[1] if len(parts) == 2 else None)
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
