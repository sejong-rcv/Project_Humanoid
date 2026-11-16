"""USB video, GoPro webcam and serial tactile inputs (independent of ROS)."""

from __future__ import annotations

import json
from collections import deque
import logging
from pathlib import Path
import subprocess
import threading
import time
from urllib.parse import urlencode
from urllib.request import ProxyHandler, build_opener

import cv2
import numpy as np
import serial
from sensor_sync_core import TimingStats

try:
    import av
except ImportError:
    av = None

LOG = logging.getLogger(__name__)


class MatrixParser:
    """AA55 + rows*(cols ADC readings + all-HIGH sum), little-endian uint16.

    Validate the following header as well as ADC ranges. This prevents silently
    cropping a 12-row firmware frame when configured for an 8-row board. In a
    continuous stream this only waits for the next two header bytes.
    """

    HEADER = b"\xaa\x55"
    ADC_FULL = 1023
    OVERSAMPLE = 16

    def __init__(self, rows=12, cols=32):
        self.rows, self.cols = rows, cols
        self.pending = bytearray()
        self.frame_bytes = rows * (cols + 1) * 2
        self.max_pending = max(4096, self.frame_bytes * 2 + 4)
        self.valid_frames = 0
        self.rejected_frames = 0
        self.last_frame_rows = 0
        self.last_error = None

    def feed(self, chunk: bytes):
        self.pending.extend(chunk)
        frames = []
        while True:
            start = self.pending.find(self.HEADER)
            if start < 0:
                # Preserve a split header, discard noise / a partial frame.
                self.pending[:] = b"\xaa" if self.pending.endswith(b"\xaa") else b""
                break
            del self.pending[:start]
            end = self.pending.find(self.HEADER, 2)
            if end < 0:
                if len(self.pending) > self.max_pending:
                    self.pending[:] = b"\xaa" if self.pending.endswith(b"\xaa") else b""
                    self.rejected_frames += 1
                    self.last_error = "AA55 frame too long or next header missing"
                break
            payload = bytes(self.pending[2:end])
            del self.pending[:end]  # Keep the next header for the next frame.
            row_bytes = (self.cols + 1) * 2
            self.last_frame_rows = len(payload) // row_bytes if len(payload) % row_bytes == 0 else 0
            if len(payload) != self.frame_bytes:
                self.rejected_frames += 1
                self.last_error = (f"AA55 payload={len(payload)} bytes, expected={self.frame_bytes}; "
                                   f"check firmware rows/cols ({self.rows}x{self.cols})")
                continue
            data = np.frombuffer(payload, dtype="<u2").reshape(self.rows, self.cols + 1)
            if (np.any(data[:, :self.cols] > self.ADC_FULL)
                    or np.any(data[:, self.cols] > self.ADC_FULL * self.OVERSAMPLE)):
                self.rejected_frames += 1
                self.last_error = "ADC values outside 10-bit / 16-sample all-HIGH range"
                continue
            self.valid_frames += 1
            self.last_error = None
            frames.append((data[:, :self.cols].astype(np.float64),
                           data[:, self.cols].astype(np.float64) / self.OVERSAMPLE))
        return frames


class TactileProcessor:
    """Match the supplied RCV tactile.py all-HIGH compensation and delta-g maps.

    Reference: from_rcv_tactile_20261015_212221/lerobot/src/lerobot/robots/
    igris_c/tactile.py. Pressure is unsmoothed; EMA is display-only.
    """

    def __init__(self, calibration_frames=30, denom_min=2.0, denom_alpha=0.3,
                 threshold_g=0.05, g_scale=3.0, heatmap_alpha=0.2):
        self.count = calibration_frames
        self.denom_min = denom_min
        self.denom_alpha = denom_alpha
        self.threshold_g = threshold_g
        self.g_scale = g_scale
        self.heatmap_alpha = heatmap_alpha
        self.calibration = []
        self.baseline = None
        self.denom = None
        self.visual = None

    def process(self, raw, raw_all):
        denom = np.maximum(MatrixParser.ADC_FULL - raw_all, self.denom_min)
        self.denom = (denom if self.denom is None else
                      self.denom_alpha * denom + (1 - self.denom_alpha) * self.denom)
        g = raw / self.denom[:, None]
        if self.baseline is None:
            self.calibration.append(g)
            if len(self.calibration) == self.count:
                self.baseline = np.median(np.stack(self.calibration), axis=0)
                self.calibration.clear()
                self.visual = np.zeros_like(self.baseline)
            return None
        normalized = np.clip((g - self.baseline - self.threshold_g) / self.g_scale, 0, 1)
        self.visual = self.heatmap_alpha * normalized + (1 - self.heatmap_alpha) * self.visual
        return normalized.astype(np.float32), self.visual.astype(np.float32)


def gopro_ip(serial_number: str) -> str:
    """GoPro's USB subnet is derived from the serial's last three digits."""
    tail = serial_number[-3:]
    if len(tail) != 3 or not tail.isascii() or not tail.isdigit():
        raise ValueError("GoPro serial must end in three decimal digits")
    return f"172.2{tail[0]}.1{tail[1:]}.51"


class GoProClient:
    def __init__(self, config):
        self.host = config.get("host") or gopro_ip(str(config["serial"]))
        self.port = config.get("udp_port", 8554)
        self.resolution = config.get("resolution", 720)
        self.fov = config.get("fov", 0)
        self.timeout = config.get("http_timeout", 3.0)
        self.base_url = f"http://{self.host}:8080/gopro/"
        # A USB camera is reached directly, never through an HTTP proxy.
        self.opener = build_opener(ProxyHandler({}))
        self.start_attempted = False

    def request(self, endpoint, **params):
        url = self.base_url + endpoint
        if params:
            url += "?" + urlencode(params)
        with self.opener.open(url, timeout=self.timeout) as response:
            result = json.load(response)
        if not isinstance(result, dict):
            raise RuntimeError(f"GoPro {endpoint}: invalid response {result!r}")
        if result.get("error", 0) != 0:
            raise RuntimeError(f"GoPro {endpoint}: {result}")
        if endpoint.startswith("webcam/") and "error" not in result:
            raise RuntimeError(f"GoPro {endpoint}: missing error status: {result}")
        return result

    def start(self):
        # Webcam mode needs wired camera-control mode disabled (GoPro demo).
        self.request("camera/control/wired_usb", p=0)
        self.start_attempted = True
        self.request(
            "webcam/start", port=self.port, protocol="TS",
            res={720: 7, 1080: 12}[self.resolution], fov=self.fov,
        )

    @property
    def stream_url(self):
        return (f"udp://0.0.0.0:{self.port}"
                "?overrun_nonfatal=1&fifo_size=8192&timeout=10000000")

    def close(self):
        if self.start_attempted:
            try:
                self.request("webcam/exit")
            finally:
                self.start_attempted = False


class VideoSource:
    def __init__(self, config):
        self.config = config
        self.capture = None
        self.decoder = self.frames = None
        self.gopro = GoProClient(config) if config["kind"] == "gopro" else None
        self.decoder_reopens = 0
        self.received_frame = False

    def _open_gopro_decoder(self):
        self.decoder = av.open(
            self.gopro.stream_url, format="mpegts",
            timeout=(self.config.get("open_timeout_ms", 10000) / 1000,
                     self.config.get("read_timeout_ms", 3000) / 1000),
            options={"analyzeduration": "1000000", "probesize": "1048576"},
        )
        try:
            stream = self.decoder.streams.video[0]
            # OpenCV 4.6's 16 frame-decoding threads added 500 ms in a paced H264 test.
            stream.codec_context.thread_count = 1
            stream.codec_context.thread_type = "SLICE"
            self.frames = self.decoder.decode(stream)
        except Exception:
            self.decoder.close()
            self.decoder = None
            raise

    def open(self):
        if self.gopro:
            if av is None:
                raise RuntimeError("GoPro needs PyAV; install requirements-sensors.txt into .sensor-deps")
            LOG.info("GoPro webcam at %s", self.gopro.base_url)
            self.gopro.start()
            self._open_gopro_decoder()
            LOG.info("%s decoder opened: PyAV, one SLICE thread; waiting for decoded frame",
                     self.config["name"])
            return
        else:
            device = self.config["device"]
            if not Path(device).exists():
                raise FileNotFoundError(f"Video device missing: {device}")
            self.capture = cv2.VideoCapture(device, cv2.CAP_V4L2)
            if self.capture.isOpened():
                self.capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.get("width", 640))
                self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.get("height", 480))
                self.capture.set(cv2.CAP_PROP_FPS, self.config.get("fps", 30))
                # MJPEG decoding holds one buffer; the driver needs a second for the next frame.
                if (not self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 2)
                        or self.capture.get(cv2.CAP_PROP_BUFFERSIZE) != 2):
                    raise RuntimeError(f"{self.config['name']}: cannot allocate two USB capture buffers")
        if not self.capture.isOpened():
            raise RuntimeError(f"Cannot open video input: {self.config['name']}")
        if not self.gopro:
            requested = (self.config.get("width", 640), self.config.get("height", 480))
            actual = (int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                      int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            if actual != requested:
                raise RuntimeError(f"{self.config['name']}: camera negotiated {actual}, "
                                   f"requested {requested}; refusing wrong-size frames")
            control = subprocess.run(
                ["v4l2-ctl", "--device", self.config["device"],
                 "--set-ctrl=exposure_dynamic_framerate=0",
                 "--get-ctrl=exposure_dynamic_framerate"],
                check=True, capture_output=True, text=True, timeout=3,
            )
            if control.stdout.strip() != "exposure_dynamic_framerate: 0":
                raise RuntimeError(f"{self.config['name']}: USB dynamic frame rate remains enabled")
            LOG.info("%s USB capture: driver buffers=2, dynamic frame rate=off",
                     self.config["name"])
        LOG.info("%s input opened: %.0fx%.0f @ %.1f fps; waiting for decoded frame", self.config["name"],
                 self.capture.get(cv2.CAP_PROP_FRAME_WIDTH),
                 self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT),
                 self.capture.get(cv2.CAP_PROP_FPS))

    def read(self):
        if self.gopro:
            try:
                frame = next(self.frames).to_ndarray(format="bgr24")
                ok = True
            except (StopIteration, av.FFmpegError) as exc:
                LOG.warning("%s decoder read failed: %s", self.config["name"], exc)
                ok, frame = False, None
        else:
            ok, frame = self.capture.read()
        read_stamp_ns, read_monotonic = time.time_ns(), time.monotonic()
        if not ok or frame is None or frame.size == 0:
            if self.gopro and self.decoder_reopens < self.config.get("decoder_retries", 2):
                self.decoder_reopens += 1
                LOG.warning("%s: no decoded frame; reopening UDP decoder (%d/%d), "
                            "keeping GoPro webcam running", self.config["name"],
                            self.decoder_reopens, self.config.get("decoder_retries", 2))
                self.decoder.close()
                self.decoder = self.frames = None
                self._open_gopro_decoder()
                return None
            raise OSError("Video frame read failed or timed out")
        if not self.gopro:
            expected = (self.config.get("height", 480), self.config.get("width", 640))
            if frame.shape[:2] != expected:
                raise OSError(f"USB frame size {frame.shape[:2]} does not match {expected}")
        self.decoder_reopens = 0
        self.frame_stamp_ns, self.frame_monotonic = read_stamp_ns, read_monotonic
        if not self.received_frame:
            LOG.info("%s: first decoded frame %dx%d", self.config["name"],
                     frame.shape[1], frame.shape[0])
            self.received_frame = True
        return frame, None

    def waiting_status(self):
        if self.gopro:
            return f"waiting for decoded GoPro frame; decoder reopens={self.decoder_reopens}"
        return "waiting for USB video frame"

    def close(self):
        if self.capture is not None:
            self.capture.release()
            self.capture = None
        try:
            if self.decoder is not None:
                self.decoder.close()
                self.decoder = self.frames = None
        finally:
            if self.gopro:
                self.gopro.close()


class TactileSource:
    def __init__(self, config):
        self.config = config
        self.device = None
        self.parser = MatrixParser(config.get("firmware_rows", config.get("rows", 12)), config.get("cols", 32))
        self.processor = TactileProcessor(
            calibration_frames=config.get("calibration_frames", 30),
            **{key: config[key] for key in ("denom_min", "denom_alpha", "threshold_g",
                                           "g_scale", "heatmap_alpha") if key in config},
        )
        self.bytes_received = 0
        self.last_valid_frame_at = None
        self.last_progress_log = time.monotonic()

    def open(self):
        self.device = serial.Serial(
            self.config["device"], self.config.get("baud", 2_000_000),
            timeout=0.1, exclusive=True,
        )
        self.device.reset_input_buffer()
        LOG.info("%s: AA55 uint16 LE %dx%d (%d bytes/frame), baud=%d; "
                 "collecting %d untouched calibration frames", self.config["name"],
                 self.parser.rows, self.parser.cols, self.parser.frame_bytes + 2,
                 self.config.get("baud", 2_000_000), self.processor.count)

    def read(self):
        # pyserial.read_until() calls read(1) for every byte. With two 2-Mbaud
        # sources that creates unnecessary Python/GIL contention and data loss.
        # Read available bytes in a bounded batch, preserving incomplete frames.
        chunk = self.device.read(max(1, min(self.device.in_waiting, 16384)))
        read_stamp_ns, read_monotonic = time.time_ns(), time.monotonic()
        self.bytes_received += len(chunk)
        maps = None
        for raw, raw_all in self.parser.feed(chunk):
            if self.last_valid_frame_at is None:
                LOG.info("%s: first valid AA55 frame %dx%d", self.config["name"],
                         self.parser.cols, self.parser.rows)
            self.last_valid_frame_at = time.monotonic()
            was_calibrating = self.processor.baseline is None
            maps = self.processor.process(raw, raw_all)
            if was_calibrating and self.processor.baseline is not None:
                LOG.info("%s: calibration complete (%d frames)",
                         self.config["name"], self.processor.count)
        now = time.monotonic()
        if self.processor.baseline is None and now - self.last_progress_log >= 2:
            LOG.info("%s: %s", self.config["name"], self.waiting_status())
            self.last_progress_log = now
        if maps is None:
            return None
        # Stamp before calibration/color conversion; a bulk read publishes only
        # its newest complete matrix, never inventing per-frame acquisition times.
        self.frame_stamp_ns, self.frame_monotonic = read_stamp_ns, read_monotonic
        pressure, visual = maps
        # Match the receiver's existing bottom-row selection after full-frame validation/calibration.
        rows = self.config.get("rows", 12)
        pressure, visual = pressure[-rows:, :], visual[-rows:, :]
        if not self.config.get("render_heatmap", True):
            return None, pressure
        intensity = np.clip(visual * 255, 0, 255).astype(np.uint8)
        return cv2.applyColorMap(intensity, cv2.COLORMAP_VIRIDIS), pressure

    def waiting_status(self):
        phase = (f"calibrating {len(self.processor.calibration)}/{self.processor.count}"
                 if self.processor.baseline is None else "waiting for tactile frame")
        return (f"{phase}; protocol=AA55; rx_bytes={self.bytes_received}; "
                f"valid_frames={self.parser.valid_frames}; rejected_frames={self.parser.rejected_frames}; "
                f"last_rows={self.parser.last_frame_rows}/{self.parser.rows}; "
                f"cols={self.parser.cols}" +
                (f"; {self.parser.last_error}" if self.parser.last_error else ""))

    def close(self):
        if self.device is not None:
            self.device.close()
            self.device = None


class CaptureWorker(threading.Thread):
    """One capture per sensor, a single latest frame, reconnect on failure."""

    def __init__(self, config, stop_event, source_factory=None):
        super().__init__(name=config["name"], daemon=True)
        self.config = config
        self.stop_event = stop_event
        self.source_factory = source_factory or (
            TactileSource if config["kind"] == "tactile" else VideoSource)
        self.lock = threading.Lock()
        self.latest = None
        self.last_frame_at = None
        self.error = "waiting for first frame"
        self.capture_stats = TimingStats()
        self.overwritten = self.reconnects = 0
        self.read_ms = deque(maxlen=300)

    def take_latest(self):
        with self.lock:
            result, self.latest = self.latest, None
        return result

    def status(self):
        with self.lock:
            return self.last_frame_at, self.error

    def diagnostics(self, now):
        with self.lock:
            data = self.capture_stats.snapshot(now)
            data.update(error=self.error, overwritten_before_publish=self.overwritten,
                        reconnects=self.reconnects,
                        read_p95_ms=float(np.percentile(self.read_ms, 95)) if self.read_ms else None,
                        read_max_ms=max(self.read_ms) if self.read_ms else None)
            return data

    def run(self):
        while not self.stop_event.is_set():
            source = None
            try:
                source = self.source_factory(self.config)
                source.open()
                last_result = time.monotonic()
                while not self.stop_event.is_set():
                    read_start = time.monotonic()
                    result = source.read()
                    now = time.monotonic()
                    if result is None:
                        # Complete raw matrices count as progress even while
                        # collecting the median baseline; don't reset healthy
                        # slow calibration merely because no image exists yet.
                        raw_progress = getattr(source, "last_valid_frame_at", None)
                        if raw_progress is not None:
                            last_result = max(last_result, raw_progress)
                        describe = getattr(source, "waiting_status", lambda: "waiting for valid frame")
                        if now - last_result > self.config.get("frame_timeout", 15):
                            raise TimeoutError(f"No valid frame for {now - last_result:.1f}s; {describe()}")
                        with self.lock:
                            if self.last_frame_at is None or self.error is not None:
                                self.error = describe()
                        continue
                    last_result = now
                    frame, pressure = result
                    stamp_ns = getattr(source, "frame_stamp_ns", None)
                    if stamp_ns is None:
                        stamp_ns = time.time_ns()
                    captured_at = getattr(source, "frame_monotonic", now)
                    with self.lock:
                        self.capture_stats.add(stamp_ns, captured_at)
                        self.read_ms.append((now - read_start) * 1000)
                        if self.latest is not None:
                            self.overwritten += 1
                        self.latest = (stamp_ns, frame, pressure, captured_at)
                        self.last_frame_at = captured_at
                        self.error = None
            except Exception as exc:
                with self.lock:
                    self.reconnects += 1
                    self.error = str(exc)
                    self.latest = None
                LOG.warning("%s: %s; reconnecting", self.name, exc)
            finally:
                if source is not None:
                    try:
                        source.close()
                    except Exception as exc:
                        LOG.warning("%s: cleanup: %s", self.name, exc)
            self.stop_event.wait(self.config.get("retry_seconds", 2.0))
