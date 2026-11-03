#!/usr/bin/env python3
"""Audit received bundles or a recorded MCAP: cadence, skew, gaps and frame reuse."""

import argparse
import json
import math
import sys
from pathlib import Path
import time

import cv2
import numpy as np
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

from sensor_dds import DEFAULT_CONFIG, bundle_type_name, domain_for, has_image, load_config
from sensor_sync_core import TimingStats, stamp_ns, sync_options


class BundleAudit:
    def __init__(self, config, decode_images=True):
        self.config, self.options = config, sync_options(config)
        self.decode_images = decode_images
        self.sensors = {s["name"]: s for s in config["sensors"]}
        self.stats = TimingStats()
        self.sensor_stats = {name: TimingStats() for name in self.sensors}
        self.last_sequence = None
        self.sequence_gaps = self.invalid = 0
        self.errors = []
        self.spans = []
        self.raw_spans = []

    def receive(self, message, now):
        try:
            images = {m.header.frame_id: m for m in message.images}
            pressures = {m.header.frame_id: m for m in message.pressures}
            image_names = {s['name'] for s in self.sensors.values() if has_image(self.config, s)}
            if len(message.images) != len(image_names) or set(images) != image_names:
                raise ValueError("Bundle must contain exactly the configured camera/optional tactile images")
            tactile_names = {s["name"] for s in self.sensors.values() if s["kind"] == "tactile"}
            if len(message.pressures) != 2 or set(pressures) != tactile_names:
                raise ValueError("Bundle must contain the two tactile pressure matrices")
            stamps = {name: stamp_ns(image) for name, image in images.items()}
            for name, pressure in pressures.items():
                if name in stamps and stamp_ns(pressure) != stamps[name]:
                    raise ValueError(f"Pressure/image timestamp mismatch: {name}")
                stamps[name] = stamp_ns(pressure)
            span = max(stamps.values()) - min(stamps.values())
            aligned = [stamp + round(self.options["time_offsets_ms"].get(name, 0) * 1e6)
                       for name, stamp in stamps.items()]
            aligned_span = max(aligned) - min(aligned)
            if span != message.span_ns or aligned_span > round(self.options["max_skew_ms"] * 1e6):
                raise ValueError("Bundle exceeds skew limit or span metadata is wrong")
            anchor = stamp_ns(message)
            if (message.reference_sensor != self.options["reference"]
                    or anchor != stamps[message.reference_sensor] or message.header.frame_id != "sensor_bundle"):
                raise ValueError("Bundle reference stamp/name mismatch")
            if self.last_sequence is not None and message.sequence <= self.last_sequence:
                raise ValueError("Repeated or reversed bundle sequence")
            for name, sensor in self.sensors.items():
                image = images.get(name)
                previous = self.sensor_stats[name].last_stamp
                if previous is not None and stamps[name] <= previous:
                    raise ValueError(f"Reused/out-of-order frame: {name}")
                expected = ((sensor.get("height", 480), sensor.get("width", 640)) if sensor["kind"] == "usb"
                            else (sensor.get("rows", 12), sensor.get("cols", 32)) if sensor["kind"] == "tactile"
                            else (sensor.get("resolution", 720), 1280 if sensor.get("resolution", 720) == 720 else 1920))
                if image is not None and ("jpeg" not in image.format.lower() or len(image.data) < 4
                        or bytes(image.data[:2]) != b"\xff\xd8"):
                    raise ValueError(f"Invalid JPEG or dimensions: {name}")
                if self.decode_images and image is not None:
                    decoded = cv2.imdecode(np.asarray(image.data, np.uint8), cv2.IMREAD_COLOR)
                    if decoded is None or decoded.shape[:2] != expected:
                        raise ValueError(f"Invalid JPEG or dimensions: {name}")
                if name in pressures:
                    pressure = pressures[name]
                    rows, cols = expected
                    if (stamp_ns(pressure) != stamps[name] or pressure.encoding != "32FC1"
                            or (pressure.height, pressure.width) != expected or pressure.step < cols * 4
                            or len(pressure.data) != rows * pressure.step):
                        raise ValueError(f"Pressure/image timestamp or layout mismatch: {name}")
                    values = np.ndarray((rows, cols), dtype=">f4" if pressure.is_bigendian else "<f4",
                                        buffer=bytes(pressure.data), strides=(pressure.step, 4))
                    if not np.isfinite(values).all() or values.min() < 0 or values.max() > 1:
                        raise ValueError(f"Invalid normalized pressure: {name}")
            if self.last_sequence is not None:
                self.sequence_gaps += message.sequence - self.last_sequence - 1
            self.last_sequence = message.sequence
            self.stats.add(anchor, now)
            for name, stamp in stamps.items():
                self.sensor_stats[name].add(stamp, now)
            self.spans.append(aligned_span / 1e6)
            self.raw_spans.append(span / 1e6)
        except (ValueError, cv2.error) as exc:
            self.invalid += 1
            if len(self.errors) < 20:
                self.errors.append(str(exc))

    def snapshot(self, now, check_age=True):
        timing = self.stats.snapshot(now)
        rate_ok = abs(timing["source_hz"] / self.options["target_hz"] - 1) <= 0.1
        received_rate_ok = abs(timing["received_hz"] / self.options["target_hz"] - 1) <= 0.1
        gap_ok = timing["period_max_ms"] is not None and timing["period_max_ms"] <= 2500 / self.options["target_hz"]
        arrival_gap_ok = (timing["arrival_period_max_ms"] is not None
                          and timing["arrival_period_max_ms"] <= 1500 / self.options["target_hz"])
        fresh = not check_age or (timing["age_ms"] is not None and timing["age_ms"] < self.options["stale_ms"])
        return dict(passed=timing["frames"] >= 30 and not self.invalid and not self.sequence_gaps
                    and rate_ok and received_rate_ok and gap_ok and arrival_gap_ok and fresh, timing=timing,
                    image_decoding_checked=self.decode_images,
                    skew_p95_ms=float(np.percentile(self.spans, 95)) if self.spans else None,
                    skew_max_ms=max(self.spans) if self.spans else None,
                    raw_header_span_p95_ms=float(np.percentile(self.raw_spans, 95)) if self.raw_spans else None,
                    time_offsets_ms=self.options["time_offsets_ms"],
                    invalid=self.invalid, errors=self.errors, sequence_gaps=self.sequence_gaps,
                    rate_within_10_percent=rate_ok, receive_rate_within_10_percent=received_rate_ok,
                    no_long_bundle_gaps=gap_ok, no_long_arrival_gaps=arrival_gap_ok,
                    sensors={name: stats.snapshot(now) for name, stats in self.sensor_stats.items()})


def audit_bag(path, config):
    import rosbag2_py
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(path), storage_id="mcap"),
                rosbag2_py.ConverterOptions("cdr", "cdr"))
    audit = BundleAudit(config)
    topic = config.get("namespace", "/sensors") + "/bundle"
    last_time = 0
    try:
        while reader.has_next():
            name, data, stamp = reader.read_next()
            if name == topic:
                last_time = stamp / 1e9
                audit.receive(deserialize_message(data, get_message(bundle_type_name(config))), last_time)
    finally:
        reader.close()
    return audit.snapshot(last_time, check_age=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Defaults to the bag's saved config, otherwise sensors.yaml")
    parser.add_argument("--bag", type=Path)
    parser.add_argument("--domain-id", type=int)
    parser.add_argument("--duration", type=float, default=30)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--metadata-only", action="store_true", help="Skip JPEG decoding when measuring live DDS cadence")
    args = parser.parse_args(argv)
    if not math.isfinite(args.duration) or args.duration <= 0:
        parser.error("duration must be positive")
    config_path = args.config or (args.bag / "sensors.yaml" if args.bag and
                                 (args.bag / "sensors.yaml").exists() else DEFAULT_CONFIG)
    config = load_config(config_path)
    if args.bag:
        result = audit_bag(args.bag, config)
    else:
        import rclpy
        from rclpy.node import Node
        from rclpy.executors import ExternalShutdownException
        audit = BundleAudit(config, decode_images=not args.metadata_only)
        node = None
        try:
            rclpy.init(args=[], domain_id=domain_for(config, args.domain_id))
            node = Node("sensor_bundle_receiver_check")
            node.create_subscription(get_message(bundle_type_name(config)), config.get("namespace", "/sensors") + "/bundle",
                                     lambda message: audit.receive(message, time.monotonic()), 1)
            end = time.monotonic() + args.duration
            next_report = time.monotonic() + 5
            while rclpy.ok() and time.monotonic() < end:
                rclpy.spin_once(node, timeout_sec=0.1)
                if time.monotonic() >= next_report:
                    data = audit.snapshot(time.monotonic())
                    t = data["timing"]
                    print(f"received={t['received_hz']:.2f}Hz/10s source={t['source_hz']:.2f}Hz "
                          f"arrival_gap_max={t['arrival_period_max_ms']}ms "
                          f"age={t['age_ms']}ms sequence_gaps={data['sequence_gaps']}", file=sys.stderr)
                    next_report = time.monotonic() + 5
        except (KeyboardInterrupt, ExternalShutdownException):
            pass
        finally:
            result = audit.snapshot(time.monotonic())
            if node:
                node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
    output = json.dumps(result, indent=2, allow_nan=False)
    print(output)
    if args.report:
        args.report.write_text(output + "\n")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
