#!/usr/bin/env python3
"""Match camera/pressure DDS streams, publish 15 Hz bundles, optionally record MCAP."""

import argparse
from collections import deque
import json
import logging
import math
from pathlib import Path
import time

import numpy as np
from rclpy.serialization import serialize_message
from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import String
from five_sensor_msgs.msg import SensorBundle, CameraTactileBundle, CameraTactileBundle6

from sensor_bag import BagWriter
from sensor_dds import DEFAULT_CONFIG, bundle_topic_for, bundle_type_name, domain_for, has_image, load_config, set_header, topic_for
from sensor_sync_core import TimingStats, stamp_ns, sync_options, write_report
from sensor_message_filters import MessageFilterMatcher

LOG = logging.getLogger(__name__)


def topics_for(config, bundle_only=False):
    topics = {}
    for sensor in config["sensors"]:
        if has_image(config, sensor):
            topics[topic_for(config, sensor)] = "sensor_msgs/msg/CompressedImage"
        if sensor["kind"] == "tactile":
            topics[topic_for(config, sensor, "pressure")] = "sensor_msgs/msg/Image"
    namespace = config.get("namespace", "/sensors")
    topics[bundle_topic_for(config)] = bundle_type_name(config)
    topics[bundle_topic_for(config) + "/status" if len(config["sensors"]) == 6 else namespace + "/sync_status"] = "std_msgs/msg/String"
    topics[namespace + "/capture_status"] = "std_msgs/msg/String"
    if bundle_only:
        topics = {name: kind for name, kind in topics.items()
                  if name.rsplit("/", 1)[-1] in ("bundle", "bundle6", "status", "sync_status", "capture_status")}
    return topics


def make_bundle(anchor_stamp, samples, sequence, reference):
    images = [s.image for s in samples if s.image is not None]
    message = {3: CameraTactileBundle, 4: CameraTactileBundle6, 5: SensorBundle}[len(images)]()
    set_header(message, anchor_stamp, "sensor_bundle")
    message.sequence = sequence
    message.reference_sensor = reference
    message.span_ns = max(s.stamp for s in samples) - min(s.stamp for s in samples)
    message.images = images
    message.pressures = [s.pressure for s in samples if s.pressure is not None]
    return message


class SyncReceiver:
    """Transport-independent callbacks, so real CDR/bag paths can be tested offline."""

    def __init__(self, config, publish, recorder=None, clock=time.monotonic, wall_clock=time.time_ns):
        self.config, self.publish, self.recorder, self.clock = config, publish, recorder, clock
        self.wall_clock = wall_clock
        self.options = sync_options(config)
        self.names = [s["name"] for s in config["sensors"]]
        self.sensors = {s["name"]: s for s in config["sensors"]}
        self.matcher = MessageFilterMatcher(config["sensors"], self.options, clock, wall_clock,
                                            tactile_images=config.get('publish_tactile_images', True))
        self.stats = {topic: TimingStats() for topic in topics_for(config) if not topic.endswith(("_status", "/status"))}
        self.delivery_ages_ms = {topic: deque(maxlen=300) for topic in self.stats}
        self.publish_cost_ms = deque(maxlen=300)
        self.invalid = {name: 0 for name in self.names}
        self.last_errors = {}
        self.stale_source = {name: 0 for name in self.names}
        self.capture_status = None
        self.capture_status_arrived = None
        self.bundle_topic = bundle_topic_for(config)

    def receive(self, name, message, pressure=False):
        sensor = self.sensors[name]
        if not pressure and not has_image(self.config, sensor):
            return  # Old optional heatmap publishers cannot affect numeric-only matching.
        now = self.clock()
        try:
            stamp = stamp_ns(message)
            if message.header.frame_id != name:
                raise ValueError("Unexpected frame_id")
            if pressure:
                rows, cols = sensor.get("rows", 12), sensor.get("cols", 32)
                if (sensor["kind"] != "tactile" or message.encoding != "32FC1"
                        or (message.height, message.width) != (rows, cols)
                        or message.step < cols * 4 or len(message.data) != rows * message.step):
                    raise ValueError("Invalid pressure dimensions/encoding/stride")
                values = np.ndarray((rows, cols), dtype=">f4" if message.is_bigendian else "<f4",
                                    buffer=bytes(message.data), strides=(message.step, 4))
                if not np.isfinite(values).all() or values.min() < 0 or values.max() > 1:
                    raise ValueError("Pressure must be finite and normalized to [0, 1]")
            elif ("jpeg" not in message.format.lower() or not 4 <= len(message.data) <= 16 * 1024 * 1024
                  or bytes(message.data[:2]) != b"\xff\xd8"):
                raise ValueError("Invalid compressed JPEG")
        except ValueError as exc:
            self.invalid[name] += 1
            self.last_errors[name] = str(exc)
            return
        topic = topic_for(self.config, sensor, "pressure" if pressure else "image_raw/compressed")
        age_ms = (self.wall_clock() - stamp) / 1e6
        if not -50 <= age_ms <= self.options["max_bundle_age_ms"]:
            self.stale_source[name] += 1
            self.last_errors[name] = f"Source age {age_ms:.1f}ms outside freshness bounds"
            return
        if not self.stats[topic].add(stamp, now):
            return
        self.delivery_ages_ms[topic].append(age_ms)
        self.last_errors.pop(name, None)
        if self.recorder and self.recorder.accepts(topic):
            self.recorder.submit(topic, serialize_message(message), stamp)
        self.matcher.add(name, message, now, pressure)

    def receive_capture_status(self, message):
        self.capture_status = json.loads(message.data)
        self.capture_status_arrived = self.clock()
        topic = self.config.get("namespace", "/sensors") + "/capture_status"
        if self.recorder and self.recorder.accepts(topic):
            self.recorder.submit(topic, serialize_message(message), self.wall_clock())

    def tick(self):
        now = self.clock()
        if self.recorder:
            self.recorder.check()
        for stamp, samples in self.matcher.poll(now):
            sequence = self.stats[self.bundle_topic].count + 1
            message = make_bundle(stamp, samples, sequence, self.options["reference"])
            started = self.clock()
            self.publish(message)
            finished = self.clock()
            self.publish_cost_ms.append((finished - started) * 1000)
            # MCAP record time is publication time; original capture stamps stay
            # inside the bundle. Playback/audit can therefore see pacing gaps.
            if self.recorder:
                self.recorder.submit(self.bundle_topic, serialize_message(message), self.wall_clock())
            self.stats[self.bundle_topic].add(stamp, finished)

    def snapshot(self):
        now = self.clock()
        topics = {topic: stats.snapshot(now) for topic, stats in self.stats.items()}
        for topic, ages in self.delivery_ages_ms.items():
            if topic != self.bundle_topic:
                topics[topic]["source_age_at_receive_p95_ms"] = float(np.percentile(ages, 95)) if ages else None
        bundle = topics[self.bundle_topic]
        healthy = (bundle["frames"] >= 10 and bundle["age_ms"] is not None
                   and bundle["age_ms"] < self.options["max_bundle_age_ms"]
                   and bundle["received_hz"] >= self.options["target_hz"] * 0.9
                   and bundle["arrival_period_max_ms"] is not None
                   and bundle["arrival_period_max_ms"] <= 1500 / self.options["target_hz"])
        missing_topics = [topic for topic, data in topics.items() if topic != self.bundle_topic
                          and (data["age_ms"] is None or data["age_ms"] > self.options["max_bundle_age_ms"])]
        missing = [name for name, sensor in self.sensors.items()
                   if any(topic_for(self.config, sensor, suffix) in missing_topics
                          for suffix in ("image_raw/compressed", "pressure"))]
        return dict(generated_at_unix_ns=self.wall_clock(),
                    timestamp_basis="host_read_complete_not_hardware_exposure", options=self.options,
                    healthy=healthy, topics=topics, matching=self.matcher.snapshot(),
                    invalid=self.invalid.copy(), errors=self.last_errors.copy(),
                    stale_source=self.stale_source.copy(), missing_fresh_sources=missing,
                    missing_fresh_topics=missing_topics,
                    bundle_publish_p95_ms=float(np.percentile(self.publish_cost_ms, 95))
                    if self.publish_cost_ms else None,
                    capture=self.capture_status,
                    capture_status_age_ms=(now - self.capture_status_arrived) * 1000
                    if self.capture_status_arrived is not None else None,
                    unpaired_evicted=self.matcher.unpaired_evicted,
                    bag_messages_written=self.recorder.written if self.recorder else None)


def make_node(config, recorder=None, report_path=None):
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
    from message_filters import Subscriber
    node = Node("six_sensor_synchronizer" if len(config["sensors"]) == 6 else "five_sensor_synchronizer")
    options = sync_options(config)
    namespace = config.get("namespace", "/sensors")
    # Source publishers are BEST_EFFORT. Preserve history while matching.
    incoming = QoSProfile(depth=options["queue_size"], reliability=ReliabilityPolicy.BEST_EFFORT,
                          durability=DurabilityPolicy.VOLATILE)
    bundle_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                            durability=DurabilityPolicy.VOLATILE)
    message_type = {"SensorBundle": SensorBundle, "CameraTactileBundle": CameraTactileBundle,
                    "CameraTactileBundle6": CameraTactileBundle6}[bundle_type_name(config).rsplit("/", 1)[-1]]
    publisher = node.create_publisher(message_type, bundle_topic_for(config), bundle_qos)
    status_topic = bundle_topic_for(config) + "/status" if len(config["sensors"]) == 6 else namespace + "/sync_status"
    status_publisher = node.create_publisher(String, status_topic, 1)
    receiver = SyncReceiver(config, publisher.publish, recorder)
    node.receiver = receiver
    node.filters = []
    node.igris_inputs = []
    for sensor in config["sensors"]:
        name = sensor["name"]
        if sensor["kind"] == "igris_dds":
            from sensor_igris_camera import IgrisCameraInput
            source = IgrisCameraInput(sensor, lambda m, n=name: receiver.receive(n, m))
            node.igris_inputs.append(source)
            node.create_timer(0.002, source.poll)
            continue
        if has_image(config, sensor):
            sub = Subscriber(node, CompressedImage, topic_for(config, sensor), qos_profile=incoming)
            sub.registerCallback(lambda m, n=name: receiver.receive(n, m))
            node.filters.append(sub)
        if sensor["kind"] == "tactile":
            sub = Subscriber(node, Image, topic_for(config, sensor, "pressure"), qos_profile=incoming)
            sub.registerCallback(lambda m, n=name: receiver.receive(n, m, True))
            node.filters.append(sub)
    node.create_subscription(String, namespace + "/capture_status", receiver.receive_capture_status, 1)
    node.create_timer(0.002, receiver.tick)

    def report():
        data = receiver.snapshot()
        stats = data["topics"][receiver.bundle_topic]
        status = String(data=json.dumps(data, allow_nan=False))
        status_publisher.publish(status)
        if recorder:
            recorder.submit(status_topic, serialize_message(status), time.time_ns())
        write_report(report_path, data)
        LOG.info("bundle=%.2fHz/10s target=%.1fHz gap_max=%sms skew_p95=%sms empty_ticks=%d missing=%s healthy=%s | %s",
                 stats["received_hz"], options["target_hz"], stats["arrival_period_max_ms"],
                 data["matching"]["skew_p95_ms"], data["matching"]["empty_publish_ticks"],
                 data["missing_fresh_sources"], data["healthy"],
                 " | ".join(f"{s['name']}={data['topics'][topic_for(config, s, 'image_raw/compressed' if has_image(config, s) else 'pressure')]['received_hz']:.2f}Hz"
                            for s in config["sensors"]))
    node.create_timer(5.0, report)
    return node


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--domain-id", type=int)
    parser.add_argument("--record", type=Path, help="New MCAP bag; records bundles + timing/capture status")
    parser.add_argument("--record-all", action="store_true", help="Also record all enabled individual sensor topics")
    parser.add_argument("--duration", type=float)
    parser.add_argument("--report", type=Path, default=Path(__file__).with_name("sensor_timing.json"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = load_config(args.config)
    options = sync_options(config)
    if args.duration is not None and (not math.isfinite(args.duration) or args.duration <= 0):
        parser.error("duration must be positive")
    if args.record_all and not args.record:
        parser.error("--record-all requires --record")
    import rclpy
    from rclpy.executors import ExternalShutdownException
    node = recorder = None
    result = 0
    try:
        from sensor_transport import configure_sender_transport
        configure_sender_transport()
        rclpy.init(args=[], domain_id=domain_for(config, args.domain_id))
        if args.record:
            recorder = BagWriter(args.record, topics_for(config, bundle_only=not args.record_all))
            (args.record / "sensors.yaml").write_bytes(args.config.read_bytes())
        node = make_node(config, recorder, args.report)
        LOG.info("message_filters + paced %.1fHz, reference=%s, max span=%.1fms, bag=%s",
                 options["target_hz"], options["reference"], options["max_skew_ms"], args.record)
        deadline = time.monotonic() + args.duration if args.duration else float("inf")
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.05)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception:
        LOG.exception("Synchronizer failed")
        result = 1
    finally:
        # Measure freshness before flushing disk; a slow close is not sensor loss.
        data = node.receiver.snapshot() if node else None
        if recorder:
            try:
                recorder.close()
            except Exception:
                LOG.exception("Bag finalization failed")
                result = 1
        if node:
            data["recording_complete"] = result == 0
            data["bag_messages_written"] = recorder.written if recorder else None
            write_report(args.report, data)
            if args.record:
                write_report(args.record / "timing.json", data)
            if not data["healthy"]:
                LOG.warning("No sustained healthy bundle stream; see %s", args.report)
                result = 1
            for source in node.igris_inputs:
                source.close()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return result


if __name__ == "__main__":
    raise SystemExit(main())
