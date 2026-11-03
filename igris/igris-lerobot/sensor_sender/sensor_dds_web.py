#!/usr/bin/env python3
"""Read-only ROS 2 browser monitor; render tactile heatmaps locally from pressure."""

from __future__ import annotations

import argparse
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import math
from pathlib import Path
import threading
import time
from urllib.parse import parse_qs, unquote, urlsplit
import uuid

import cv2
import numpy as np
import yaml

from sensor_dds import DEFAULT_CONFIG, domain_for, has_image, load_config, sensor_qos, topic_for

LOG = logging.getLogger(__name__)
WEB_DIR = Path(__file__).with_name("sensor_web")


class StreamStats:
    def __init__(self):
        self.frames = 0
        self.invalid = 0
        self.duplicates = 0
        self.stamp = None
        self.first_at = None
        self.last_at = None
        self.times = deque(maxlen=2000)
        self.error = None

    def accept(self, stamp, now):
        if stamp == self.stamp:
            self.duplicates += 1
            return False  # A repeated sample cannot keep a dead sensor "live".
        self.stamp = stamp
        self.frames += 1
        self.first_at = now if self.first_at is None else self.first_at
        self.last_at = now
        self.times.append(now)
        self.error = None
        return True

    def snapshot(self, now, stale_after):
        while self.times and self.times[0] < now - 5:
            self.times.popleft()
        age = None if self.last_at is None else max(0, now - self.last_at)
        if age is None:
            state = "invalid" if self.error else "waiting"
        elif age >= stale_after:
            state = "stale"
        else:
            state = "invalid" if self.error else "live"
        window = max(1.0, min(5.0, now - self.first_at)) if self.first_at is not None else 1
        return {
            "state": state, "frames": self.frames, "invalid": self.invalid,
            "duplicates": self.duplicates, "age_ms": None if age is None else round(age * 1000),
            "fps": round(len(self.times) / window, 1) if state == "live" else 0.0,
            "stamp_ns": str(self.stamp) if self.stamp is not None else None,
            "error": self.error,
        }


def message_stamp(message, name):
    if message.header.frame_id != name:
        raise ValueError(f"frame_id mismatch: {message.header.frame_id!r}")
    stamp = message.header.stamp.sec * 10**9 + message.header.stamp.nanosec
    if stamp <= 0 or not 0 <= message.header.stamp.nanosec < 10**9:
        raise ValueError("Invalid source timestamp")
    return stamp


class MonitorStore:
    """Only DDS callbacks write frames; HTTP requests never access sensor hardware."""

    def __init__(self, config, domain, stale_after=2.0, clock=time.monotonic):
        self.config, self.domain, self.stale_after = config, domain, stale_after
        self.clock = clock
        self.started = clock()
        self.session = uuid.uuid4().hex
        self.lock = threading.Lock()
        self.receiver_running = False
        self.receiver_error = None
        self.sync_report = None
        self.sync_received_at = None
        self.streams = {}
        for sensor in config["sensors"]:
            self.streams[sensor["name"]] = {
                "sensor": sensor, "stats": StreamStats(), "jpeg": None,
                "width": None, "height": None,
                "pressure": StreamStats() if sensor["kind"] == "tactile" else None,
                "pressure_values": None,
                "visual": None,
            }

    def set_receiver(self, running, error=None):
        with self.lock:
            self.receiver_running, self.receiver_error = running, error

    def receive_sync_status(self, message):
        try:
            if len(message.data) > 100000:
                return
            data = json.loads(message.data)
            bundle = data["topics"][self.config.get("namespace", "/sensors") + "/bundle"]
            matching = data["matching"]
            summary = dict(target_hz=data["options"]["target_hz"], bundle_hz=bundle.get("received_hz", bundle["source_hz"]),
                           bundles=bundle["frames"], skew_p95_ms=matching["skew_p95_ms"],
                           skew_max_ms=matching["skew_max_ms"], unmatched=matching["unmatched_anchors"])
            if any(summary[key] is None for key in ("target_hz", "bundle_hz", "bundles", "unmatched")):
                return
            if any(value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                                         or not math.isfinite(value) or value < 0) for value in summary.values()):
                return
            summary["healthy"] = data["healthy"] is True
        except (ValueError, KeyError, TypeError):
            return
        with self.lock:
            self.sync_report, self.sync_received_at = summary, self.clock()

    def reject(self, name, error, pressure=False):
        with self.lock:
            stats = self.streams[name]["pressure" if pressure else "stats"]
            stats.invalid += 1
            stats.error = str(error)

    def receive_image(self, name, message):
        stream = self.streams[name]
        sensor = stream["sensor"]
        try:
            stamp = message_stamp(message, name)
            if "jpeg" not in message.format.lower():
                raise ValueError("Expected JPEG CompressedImage")
            data = bytes(message.data)
            if not data or len(data) > 16 * 1024 * 1024:
                raise ValueError("Empty or oversized JPEG")
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("JPEG decode failed")
            height, width = image.shape[:2]
            if sensor["kind"] == "usb":
                expected = (sensor.get("height", 480), sensor.get("width", 640))
            elif sensor["kind"] == "tactile":
                expected = (sensor.get("rows", 12), sensor.get("cols", 32))
            else:
                resolution = sensor.get("resolution", 720)
                expected = (resolution, 1280 if resolution == 720 else 1920)
            if (height, width) != expected:
                raise ValueError(f"Image size {width}x{height}, expected {expected[1]}x{expected[0]}")
        except (ValueError, cv2.error) as exc:
            self.reject(name, exc)
            return
        with self.lock:
            if stream["stats"].accept(stamp, self.clock()):
                stream.update(jpeg=data, width=width, height=height)

    def receive_pressure(self, name, message):
        stream = self.streams[name]
        sensor = stream["sensor"]
        try:
            stamp = message_stamp(message, name)
            rows, cols = sensor.get("rows", 12), sensor.get("cols", 32)
            if message.encoding != "32FC1" or (message.height, message.width) != (rows, cols):
                raise ValueError("Pressure must be a 32FC1 matrix of the configured size")
            if message.step < cols * 4 or len(message.data) != rows * message.step:
                raise ValueError("Invalid pressure stride or byte length")
            values = np.ndarray(
                (rows, cols), dtype=">f4" if message.is_bigendian else "<f4",
                buffer=bytes(message.data), strides=(message.step, 4),
            )
            if not np.isfinite(values).all() or np.any(values < 0) or np.any(values > 1):
                raise ValueError("Pressure must contain finite values in [0, 1]")
            summary = {"maximum": float(values.max()), "mean": float(values.mean())}
        except ValueError as exc:
            self.reject(name, exc, pressure=True)
            if not has_image(self.config, sensor):
                self.reject(name, exc)
            return
        with self.lock:
            if stream["pressure"].accept(stamp, self.clock()):
                stream["pressure_values"] = summary
                if not has_image(self.config, sensor):
                    if stream['visual'] is None:
                        stream['visual'] = np.zeros((rows, cols), np.float32)
                    alpha = sensor.get('heatmap_alpha', .2)
                    stream['visual'] = alpha * values + (1-alpha) * stream['visual']
                    pixels = np.clip(stream['visual'] * 255, 0, 255).astype(np.uint8)
                    ok, jpeg = cv2.imencode('.jpg', cv2.applyColorMap(pixels, cv2.COLORMAP_VIRIDIS))
                    if ok and stream['stats'].accept(stamp, self.clock()):
                        stream.update(jpeg=jpeg.tobytes(), width=cols, height=rows)

    def snapshot(self):
        with self.lock:
            now = self.clock()
            sensors = []
            for name, stream in self.streams.items():
                sensor = stream["sensor"]
                info = stream["stats"].snapshot(now, self.stale_after)
                info.update(name=name, kind=sensor["kind"], topic=topic_for(self.config, sensor,
                            'image_raw/compressed' if has_image(self.config, sensor) else 'pressure'),
                            width=stream["width"], height=stream["height"],
                            expected_fps=sensor.get("publish_hz", 30))
                if stream["pressure"] is not None:
                    pressure = stream["pressure"].snapshot(now, self.stale_after)
                    pressure.update(stream["pressure_values"] or {})
                    info["pressure"] = pressure
                sensors.append(info)
            live = sum(sensor["state"] == "live" for sensor in sensors)
            sync = dict(self.sync_report) if self.sync_report else None
            if sync is not None:
                sync["status_age_ms"] = max(0, now - self.sync_received_at) * 1000
                sync["stale"] = not self.receiver_running or sync["status_age_ms"] > 7500
                sync["healthy"] = sync["healthy"] and not sync["stale"]
            return {
                "session": self.session, "domain_id": self.domain,
                "namespace": self.config.get("namespace", "/sensors"),
                "receiver_running": self.receiver_running, "receiver_error": self.receiver_error,
                "all_live": self.receiver_running and live == len(sensors),
                "live_count": live, "total": len(sensors), "sensors": sensors,
                "uptime_seconds": round(now - self.started, 1),
                "stale_after_seconds": self.stale_after,
                "sync": sync,
            }

    def frame(self, name, after=None):
        with self.lock:
            stream = self.streams.get(name)
            if stream is None:
                return 404, b"Unknown sensor", {}
            stats = stream["stats"]
            state = stats.snapshot(self.clock(), self.stale_after)["state"]
            if not self.receiver_running or state != "live":
                return 503, b"No fresh valid DDS image", {}
            headers = {"X-Frame-Sequence": str(stats.frames), "X-Source-Stamp-Ns": str(stats.stamp)}
            if after == stats.frames:
                return 204, b"", headers
            return 200, stream["jpeg"], headers


def make_node(store):
    from rclpy.node import Node
    from sensor_msgs.msg import CompressedImage, Image
    from std_msgs.msg import String
    node = Node("five_sensor_web_monitor")
    try:
        node.create_subscription(String, store.config.get("namespace", "/sensors") + "/sync_status",
                                 store.receive_sync_status, 1)
        for sensor in store.config["sensors"]:
            name = sensor["name"]
            if has_image(store.config, sensor):
                node.create_subscription(
                    CompressedImage, topic_for(store.config, sensor),
                    lambda message, n=name: store.receive_image(n, message), sensor_qos())
            if sensor["kind"] == "tactile":
                node.create_subscription(
                    Image, topic_for(store.config, sensor, "pressure"),
                    lambda message, n=name: store.receive_pressure(n, message), sensor_qos())
    except Exception:
        node.destroy_node()
        raise
    return node


class WebApplication:
    def __init__(self, store):
        self.store = store
        self.assets = {
            "/": ("text/html; charset=utf-8", (WEB_DIR / "index.html").read_bytes()),
            "/app.js": ("text/javascript; charset=utf-8", (WEB_DIR / "app.js").read_bytes()),
            "/style.css": ("text/css; charset=utf-8", (WEB_DIR / "style.css").read_bytes()),
        }

    def response(self, target):
        url = urlsplit(target)
        path = unquote(url.path)
        if path in self.assets:
            content_type, body = self.assets[path]
            return 200, content_type, body, {}
        if path in ("/api/status", "/api/health"):
            data = self.store.snapshot()
            status = 503 if path == "/api/health" and not data["all_live"] else 200
            return status, "application/json", json.dumps(data, allow_nan=False).encode(), {}
        if path.startswith("/api/frame/") and path.endswith(".jpg"):
            name = path[len("/api/frame/"):-4]
            after = parse_qs(url.query).get("after", [None])[0]
            try:
                after = int(after) if after is not None else None
                if after is not None and after < 0:
                    raise ValueError()
            except ValueError:
                return 400, "text/plain", b"Invalid after sequence", {}
            status, body, headers = self.store.frame(name, after)
            return status, "image/jpeg" if status == 200 else "text/plain", body, headers
        return 404, "text/plain", b"Not found", {}


def make_handler(app):
    class Handler(BaseHTTPRequestHandler):
        server_version = "SensorMonitor"
        sys_version = ""

        def setup(self):
            super().setup()
            self.connection.settimeout(5)

        def send_response_body(self, head=False):
            status, content_type, body, headers = app.response(self.path)
            try:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' blob:; frame-ancestors 'none'")
                for key, value in headers.items():
                    self.send_header(key, value)
                self.end_headers()
                if not head:
                    self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                pass

        def do_GET(self):
            self.send_response_body()

        def do_HEAD(self):
            self.send_response_body(head=True)

        def log_message(self, fmt, *args):
            LOG.debug(fmt, *args)

    return Handler


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--domain-id", type=int)
    parser.add_argument("--host", default="0.0.0.0", help="HTTP bind address (default: LAN accessible)")
    parser.add_argument("--port", type=int, default=8088)
    parser.add_argument("--stale-after", type=float, default=2, help="Seconds without a new valid image before stale")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        domain = domain_for(config, args.domain_id)
        if not 1 <= args.port <= 65535:
            raise ValueError("port must be in [1, 65535]")
        if not math.isfinite(args.stale_after) or args.stale_after <= 0:
            raise ValueError("stale-after must be positive and finite")
    except (ValueError, OSError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    store = MonitorStore(config, domain, args.stale_after)
    server = node = server_thread = None
    import rclpy
    from rclpy.executors import ExternalShutdownException
    try:
        server = ThreadingHTTPServer((args.host, args.port), make_handler(WebApplication(store)))
        rclpy.init(args=[], domain_id=domain)
        node = make_node(store)
        store.set_receiver(True)
        server_thread = threading.Thread(target=server.serve_forever, daemon=True)
        server_thread.start()
        display_host = "localhost" if args.host == "0.0.0.0" else args.host
        LOG.info("Web monitor: http://%s:%d | DDS domain %d", display_host, args.port, domain)
        if args.host == "0.0.0.0":
            LOG.info("LAN browser: http://<this-computer-IP>:%d", args.port)
        while rclpy.ok() and server_thread.is_alive():
            rclpy.spin_once(node, timeout_sec=0.1)
        return 0
    except (KeyboardInterrupt, ExternalShutdownException):
        return 0
    except Exception as exc:
        store.set_receiver(False, str(exc))
        LOG.error("Web monitor failed: %s", exc)
        return 1
    finally:
        store.set_receiver(False)
        if server_thread is not None:
            server.shutdown()
            server_thread.join(3)
        if server is not None:
            server.server_close()
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
