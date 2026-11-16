#!/usr/bin/env python3
"""Publish two USB cameras, two tactile matrices and a GoPro through ROS 2 DDS."""

from __future__ import annotations

import argparse
from collections import deque
import json
import logging
import math
import os
from pathlib import Path
import re
import threading
import time

import cv2
import numpy as np
import yaml

from sensor_sources import CaptureWorker, gopro_ip
from sensor_sync_core import PeriodicGate, TimingStats, write_report

DEFAULT_CONFIG = Path(__file__).with_name("sensors.yaml")
LOG = logging.getLogger(__name__)


def load_config(path):
    with open(path, encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError("Config must be a mapping")
    sensors = config.get("sensors")
    if not isinstance(sensors, list) or len(sensors) not in (5, 6):
        raise ValueError("Configure five sensors, optionally with one igris_dds camera")
    kinds, names, devices = [], set(), set()

    def positive(value, label):
        if isinstance(value, bool) or not isinstance(value, (float, int)):
            raise ValueError(f"{label} must be a positive number")
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{label} must be a positive finite number")

    def integer(value, label, lower, upper):
        if type(value) is not int or not lower <= value <= upper:
            raise ValueError(f"{label} must be an integer in [{lower}, {upper}]")

    for sensor in sensors:
        if not isinstance(sensor, dict):
            raise ValueError("Each sensor must be a mapping")
        name = sensor.get("name", "")
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name):
            raise ValueError(f"Invalid sensor name: {name!r}")
        if name in names:
            raise ValueError(f"Duplicate sensor name: {name}")
        names.add(name)
        kind = sensor.get("kind")
        kinds.append(kind)
        positive(sensor.get("publish_hz", 30), f"{name}.publish_hz")
        positive(sensor.get("retry_seconds", 2), f"{name}.retry_seconds")
        positive(sensor.get("frame_timeout", 15), f"{name}.frame_timeout")
        if kind in ("usb", "tactile"):
            device = sensor.get("device")
            if not isinstance(device, str) or not device.startswith("/dev/"):
                raise ValueError(f"{name}.device must be an absolute /dev/ path")
            resolved = str(Path(device).resolve())
            if resolved in devices:
                raise ValueError(f"Two sensors refer to the same device: {device}")
            devices.add(resolved)
        if kind == "usb":
            integer(sensor.get("width", 640), f"{name}.width", 1, 8192)
            integer(sensor.get("height", 480), f"{name}.height", 1, 8192)
            positive(sensor.get("fps", 30), f"{name}.fps")
        elif kind == "tactile":
            if sensor.get("protocol", "aa55") != "aa55":
                raise ValueError(f"{name}.protocol must be aa55 for the binary tactile firmware")
            if "threshold" in sensor or "noise_scale" in sensor:
                raise ValueError(f"{name}: obsolete ASCII settings threshold/noise_scale; "
                                 "use threshold_g/g_scale for AA55 firmware")
            for key, default, upper in (("rows", 12, 1024), ("cols", 32, 256),
                                        ("calibration_frames", 30, 10000),
                                        ("baud", 2000000, 4000000)):
                integer(sensor.get(key, default), f"{name}.{key}", 1, upper)
            integer(sensor.get("firmware_rows", sensor.get("rows", 12)),
                    f"{name}.firmware_rows", sensor.get("rows", 12), 1024)
            for key, default in (("denom_min", 2.0), ("g_scale", 3.0),
                                 ("denom_alpha", 0.3), ("heatmap_alpha", 0.2)):
                positive(sensor.get(key, default), f"{name}.{key}")
                if key.endswith("alpha") and sensor.get(key, default) > 1:
                    raise ValueError(f"{name}.{key} must be in (0, 1]")
            threshold = sensor.get("threshold_g", 0.05)
            if (isinstance(threshold, bool) or not isinstance(threshold, (int, float))
                    or not math.isfinite(threshold) or threshold < 0):
                raise ValueError(f"{name}.threshold_g must be finite and nonnegative")
        elif kind == "igris_dds":
            if sensor.get("name") != "realsense" or sensor.get("topic") != "igris_c_IG17/sensor/d435_color":
                raise ValueError("IGRIS camera must be realsense from igris_c_IG17/sensor/d435_color")
            integer(sensor.get("domain_id", 0), "camera domain_id", 0, 232)
            if not re.fullmatch(r"[A-Za-z0-9_.:-]+", sensor.get("interface", "")):
                raise ValueError("IGRIS camera requires a DDS network interface")
        elif kind == "gopro":
            host = sensor.get("host")
            if host:
                import ipaddress
                ipaddress.IPv4Address(host)
            else:
                gopro_ip(str(sensor.get("serial", "")))
            if sensor.get("resolution", 720) not in (720, 1080):
                raise ValueError("GoPro resolution must be 720 or 1080")
            if sensor.get("fov", 0) not in (0, 2, 3, 4):
                raise ValueError("GoPro fov must be 0, 2, 3 or 4")
            integer(sensor.get("udp_port", 8554), "udp_port", 1024, 65535)
            positive(sensor.get("http_timeout", 3), "http_timeout")
            integer(sensor.get("open_timeout_ms", 10000), "open_timeout_ms", 1000, 30000)
            integer(sensor.get("read_timeout_ms", 3000), "read_timeout_ms", 100, 10000)
            integer(sensor.get("decoder_retries", 2), "decoder_retries", 0, 5)
    expected = ["gopro", "tactile", "tactile", "usb", "usb"]
    if len(sensors) == 6:
        expected = sorted([*expected, "igris_dds"])
        if config.get("publish_tactile_images", True):
            raise ValueError("Six-sensor bundles require numeric-only tactile")
        if config.get("bundle_topic") != "/sensors/bundle6":
            raise ValueError("Six-sensor bundles use /sensors/bundle6 to preserve five-sensor readers")
    if sorted(str(k) for k in kinds) != expected:
        raise ValueError("Expected two usb, two tactile and one gopro sensor")
    namespace = config.get("namespace", "/sensors")
    if not isinstance(namespace, str) or not re.fullmatch(
            r"(?:/[A-Za-z][A-Za-z0-9_]*)+", namespace):
        raise ValueError("namespace must be an absolute ROS namespace, e.g. /sensors")
    integer(config.get("domain_id", 0), "domain_id", 0, 232)
    integer(config.get("jpeg_quality", 85), "jpeg_quality", 1, 100)
    positive(config.get("max_frame_age", 1), "max_frame_age")
    for key, default in (("publish_raw", False), ("publish_tactile_images", True)):
        if type(config.get(key, default)) is not bool:
            raise ValueError(f"{key} must be true or false")
    if "sync" in config:
        from sensor_sync_core import sync_options
        sync_options(config)
    return config


def topic_for(config, sensor, suffix="image_raw/compressed"):
    return f"{config.get('namespace', '/sensors')}/{sensor['name']}/{suffix}"


def has_image(config, sensor):
    return sensor['kind'] != 'tactile' or config.get('publish_tactile_images', True)


def bundle_topic_for(config):
    return config.get("bundle_topic", config.get("namespace", "/sensors") + "/bundle")


def bundle_type_name(config):
    if len(config["sensors"]) == 6:
        return "five_sensor_msgs/msg/CameraTactileBundle6"
    return ('five_sensor_msgs/msg/SensorBundle' if config.get('publish_tactile_images', True)
            else 'five_sensor_msgs/msg/CameraTactileBundle')


def domain_for(config, override=None):
    domain = override if override is not None else int(os.environ.get(
        "ROS_DOMAIN_ID", config.get("domain_id", 0)))
    if not 0 <= domain <= 232:
        raise ValueError("DDS domain must be in [0, 232]")
    return domain


def set_header(message, stamp_ns, frame_id):
    message.header.stamp.sec, message.header.stamp.nanosec = divmod(stamp_ns, 10**9)
    message.header.frame_id = frame_id


def compressed_message(frame, stamp_ns, frame_id, quality=85):
    from sensor_msgs.msg import CompressedImage
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("JPEG encoding failed")
    message = CompressedImage()
    set_header(message, stamp_ns, frame_id)
    message.format = "bgr8; jpeg compressed bgr8"
    message.data = encoded.tobytes()
    return message


def image_message(frame, stamp_ns, frame_id, encoding="bgr8"):
    from sensor_msgs.msg import Image
    array = np.ascontiguousarray(frame, dtype="<f4" if encoding == "32FC1" else np.uint8)
    message = Image()
    set_header(message, stamp_ns, frame_id)
    message.height, message.width = array.shape[:2]
    message.encoding = encoding
    message.is_bigendian = False
    message.step = array.strides[0]
    message.data = array.tobytes()
    return message


def sensor_qos():
    from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
    return QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT,
                      durability=DurabilityPolicy.VOLATILE)


def make_node(config, report_path=None):
    if any(s["kind"] == "igris_dds" for s in config["sensors"]):
        raise ValueError("Use run_six_sensor_sync.sh; existing capture owns the five physical sensors")
    from rclpy.node import Node
    from sensor_msgs.msg import Image, CompressedImage
    from std_msgs.msg import String

    class SensorPublisher(Node):
        def __init__(self):
            super().__init__("five_sensor_publisher")
            self.stop_event = threading.Event()
            self.workers = []
            self.outputs = []
            self.counts = [0] * len(config["sensors"])
            self.last_publish = [0.0] * len(config["sensors"])
            self.gates = [PeriodicGate(s.get("publish_hz", 30)) for s in config["sensors"]]
            self.publish_stats = [TimingStats() for s in config["sensors"]]
            self.publish_cost_ms = [deque(maxlen=300) for s in config["sensors"]]
            self.stale_drops = [0] * len(config["sensors"])
            self.publish_errors = [0] * len(config["sensors"])
            self.status_publisher = self.create_publisher(
                String, config.get("namespace", "/sensors") + "/capture_status", 1)
            self.report_time = time.monotonic()
            for sensor in config["sensors"]:
                outputs = {}
                if has_image(config, sensor):
                    outputs["compressed"] = self.create_publisher(
                        CompressedImage, topic_for(config, sensor), sensor_qos())
                if config.get("publish_raw", False) and has_image(config, sensor):
                    outputs["raw"] = self.create_publisher(
                        Image, topic_for(config, sensor, "image_raw"), sensor_qos())
                if sensor["kind"] == "tactile":
                    outputs["pressure"] = self.create_publisher(
                        Image, topic_for(config, sensor, "pressure"), sensor_qos())
                self.outputs.append(outputs)
                worker_config = dict(sensor, render_heatmap=has_image(config, sensor))
                self.workers.append(CaptureWorker(worker_config, self.stop_event))
                self.get_logger().info(topic_for(config, sensor,
                    "image_raw/compressed" if has_image(config, sensor) else "pressure"))
            self.create_timer(0.005, self.publish_latest)
            self.create_timer(5.0, self.report)
            # Start only after all publishers are successfully constructed.
            for worker in self.workers:
                worker.start()

        def publish_latest(self):
            for index, (sensor, worker, outputs) in enumerate(zip(
                    config["sensors"], self.workers, self.outputs)):
                now = time.monotonic()
                if not self.gates[index].due(now):
                    continue
                sample = worker.take_latest()
                if sample is None:
                    continue
                stamp, frame, pressure, captured_at = sample
                if now - captured_at > config.get("max_frame_age", 1):
                    self.stale_drops[index] += 1
                    continue
                frame_id = sensor["name"]
                try:
                    if "compressed" in outputs:
                        outputs["compressed"].publish(compressed_message(
                            frame, stamp, frame_id, config.get("jpeg_quality", 85)))
                    if "raw" in outputs:
                        outputs["raw"].publish(image_message(frame, stamp, frame_id))
                    if pressure is not None:
                        outputs["pressure"].publish(image_message(
                            pressure, stamp, frame_id, "32FC1"))
                    self.counts[index] += 1
                    self.last_publish[index] = now
                    self.gates[index].advance(now)
                    finished = time.monotonic()
                    self.publish_stats[index].add(stamp, finished)
                    self.publish_cost_ms[index].append((finished - now) * 1000)
                except Exception as exc:
                    self.publish_errors[index] += 1
                    self.get_logger().error(f"{frame_id}: publish failed: {exc}")

        def report(self):
            now = time.monotonic()
            elapsed = now - self.report_time
            summaries = []
            data = dict(generated_at_unix_ns=time.time_ns(), sensors={})
            for index, (worker, count) in enumerate(zip(self.workers, self.counts)):
                last_frame, error = worker.status()
                age = "never" if last_frame is None else f"{now - last_frame:.1f}s"
                state = f" ({error})" if error else ""
                capture = worker.diagnostics(now)
                cost = self.publish_cost_ms[index]
                data["sensors"][worker.name] = dict(
                    capture=capture, publish=self.publish_stats[index].snapshot(now),
                    encode_publish_p95_ms=float(np.percentile(cost, 95)) if cost else None,
                    stale_before_publish=self.stale_drops[index], publish_errors=self.publish_errors[index])
                summaries.append(f"{worker.name}: capture={capture['received_hz']:.1f}Hz "
                                 f"publish={count / elapsed:.1f}Hz age={age} "
                                 f"overwritten={capture['overwritten_before_publish']}{state}")
            self.get_logger().info(" | ".join(summaries))
            self.status_publisher.publish(String(data=json.dumps(data, allow_nan=False)))
            write_report(report_path, data)
            self.counts = [0] * len(self.workers)
            self.report_time = now

        def stop(self):
            self.stop_event.set()
            deadline = time.monotonic() + 20
            for worker in self.workers:
                worker.join(max(0, deadline - time.monotonic()))
                if worker.is_alive():
                    LOG.warning("%s: device driver still blocked during shutdown", worker.name)

    return SensorPublisher()


def list_devices():
    """Read sysfs/udev even when this process cannot access the device nodes."""
    for entry in sorted(Path("/sys/class/video4linux").glob("video*")):
        if (entry / "index").read_text().strip() != "0":
            continue
        print(f"/dev/{entry.name}: {(entry / 'name').read_text().strip()}")
        udev = Path("/run/udev/data/c" + (entry / "dev").read_text().strip())
        if udev.exists():
            for line in udev.read_text().splitlines():
                if line.startswith("S:v4l/by-path/"):
                    print("  /dev/" + line[2:])
    for entry in sorted(Path("/sys/bus/usb/devices").glob("*")):
        vendor = entry / "idVendor"
        if not vendor.exists() or vendor.read_text().strip() not in ("2672", "0403"):
            continue
        number = entry / "serial"
        serial_number = number.read_text().strip() if number.exists() else "unknown"
        print(f"USB {entry.name}: {(entry / 'product').read_text().strip()} serial={serial_number}")
        if vendor.read_text().strip() == "2672":
            print(f"  GoPro API: http://{gopro_ip(serial_number)}:8080/gopro/")


def check_config(config):
    ok = True
    for sensor in config["sensors"]:
        print(f"{sensor['name']}: {topic_for(config, sensor)}")
        if sensor["kind"] == "gopro":
            host = sensor.get("host") or gopro_ip(str(sensor["serial"]))
            print(f"  GoPro webcam API: http://{host}:8080/gopro/ (connectivity not tested)")
        else:
            device = sensor["device"]
            accessible = Path(device).exists() and os.access(device, os.R_OK | os.W_OK)
            print(f"  {'OK' if accessible else 'MISSING/INACCESSIBLE'}: {device}")
            ok = ok and accessible
    return 0 if ok else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--domain-id", type=int)
    parser.add_argument("--duration", type=float, help="Stop after this many seconds")
    parser.add_argument("--report", type=Path, default=Path(__file__).with_name("sensor_capture.json"))
    parser.add_argument("--check", action="store_true", help="Validate config/device paths without opening sensors")
    parser.add_argument("--list-devices", action="store_true", help="List USB devices from sysfs/udev")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.list_devices:
        list_devices()
        return 0
    try:
        config = load_config(args.config)
        domain = domain_for(config, args.domain_id)
        if args.duration is not None and (not math.isfinite(args.duration) or args.duration <= 0):
            raise ValueError("duration must be positive and finite")
    except (ValueError, OSError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    if args.check:
        return check_config(config)
    import rclpy
    from rclpy.executors import ExternalShutdownException
    node = None
    try:
        from sensor_transport import configure_sender_transport
        configure_sender_transport()
        rclpy.init(args=[], domain_id=domain)
        LOG.info("DDS domain=%d; RMW=%s", domain, rclpy.get_rmw_implementation_identifier())
        node = make_node(config, args.report)
        deadline = time.monotonic() + args.duration if args.duration else float("inf")
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
        return 0
    except (KeyboardInterrupt, ExternalShutdownException):
        return 0
    except Exception:
        LOG.exception("Sensor publisher failed")
        return 1
    finally:
        if node is not None:
            node.stop()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
