#!/usr/bin/env python3
"""Standalone receiver probe: ROS callbacks, gaps and freshness without image decoding.

Copy this single file to the receiver. Source ROS and, for /sensors/bundle,
the five_sensor_msgs overlay. No project config, OpenCV or NumPy is needed.
"""

import argparse
from collections import deque
import json
import math
import os
from pathlib import Path
import time


def percentile(values, p):
    if not values:
        return None
    values = sorted(values)
    x = (len(values) - 1) * p / 100
    lo, hi = math.floor(x), math.ceil(x)
    return values[lo] + (values[hi] - values[lo]) * (x - lo)


class ReceiveProbe:
    def __init__(self, window=10.0, max_age_s=0.5):
        self.window = window
        self.max_age_s = max_age_s
        self.events = deque(maxlen=10000)
        self.callbacks = self.sequence_gaps = self.sequence_repeats = 0
        self.header_repeats = self.header_reversals = self.sender_restarts = 0
        self.last_sequence = self.last_stamp = self.last_arrival = None
        self.arrival_gap_max_ms_total = None

    def receive(self, message, arrived, wall_ns):
        stamp = message.header.stamp.sec * 1_000_000_000 + message.header.stamp.nanosec
        sequence = getattr(message, "sequence", None)
        if self.last_arrival is not None:
            gap_ms = (arrived - self.last_arrival) * 1000
            self.arrival_gap_max_ms_total = max(self.arrival_gap_max_ms_total or 0, gap_ms)
        if self.last_stamp is not None:
            self.header_repeats += int(stamp == self.last_stamp)
            self.header_reversals += int(stamp < self.last_stamp)
        if sequence is not None and self.last_sequence is not None:
            if sequence < self.last_sequence and stamp > self.last_stamp:
                self.sender_restarts += 1
            elif sequence <= self.last_sequence:
                self.sequence_repeats += 1
            else:
                self.sequence_gaps += sequence - self.last_sequence - 1
        self.callbacks += 1
        # Do not keep image payloads or decode/convert them in the ROS callback.
        self.events.append((arrived, stamp, (wall_ns - stamp) / 1e6))
        self.last_sequence, self.last_stamp, self.last_arrival = sequence, stamp, arrived

    def snapshot(self, now):
        rows = [row for row in self.events if now - row[0] <= self.window]
        gaps = [(b[0] - a[0]) * 1000 for a, b in zip(rows, rows[1:])]
        source_gaps = [(b[1] - a[1]) / 1e6 for a, b in zip(rows, rows[1:])]
        span = now - rows[0][0] if rows else 0
        source_span = (rows[-1][1] - rows[0][1]) / 1e9 if len(rows) > 1 else 0
        age = now - self.last_arrival if self.last_arrival is not None else None
        return dict(callbacks=self.callbacks, window_s=self.window,
                    callback_state=("waiting" if age is None else
                                    "stale" if age > self.max_age_s else "live"),
                    max_age_s=self.max_age_s,
                    arrival_hz=(len(rows) - 1) / span if len(rows) > 1 and span > 0 else 0,
                    header_hz=(len(rows) - 1) / source_span if source_span > 0 else 0,
                    last_callback_age_ms=(now - self.last_arrival) * 1000
                    if self.last_arrival is not None else None,
                    arrival_gap_p95_ms=percentile(gaps, 95),
                    arrival_gap_max_ms=max(gaps) if gaps else None,
                    arrival_gap_max_ms_total=self.arrival_gap_max_ms_total,
                    header_gap_max_ms=max(source_gaps) if source_gaps else None,
                    apparent_header_age_p95_ms=percentile([row[2] for row in rows], 95),
                    header_age_note="Includes host clock offset; not used to accept/reject callbacks",
                    last_sequence=self.last_sequence, sequence_gaps=self.sequence_gaps,
                    sequence_repeats=self.sequence_repeats, header_repeats=self.header_repeats,
                    header_reversals=self.header_reversals, sender_restarts=self.sender_restarts)


def inferred_type(topic):
    if topic.endswith("/bundle"):
        return "five_sensor_msgs/msg/CameraTactileBundle"
    if topic.endswith("/compressed"):
        return "sensor_msgs/msg/CompressedImage"
    return "sensor_msgs/msg/Image"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--topic", help="Default: /sensors/bundle")
    selection.add_argument("--all-sensors", action="store_true",
                           help="Observe three camera images and two tactile pressure topics; no bundle subscription")
    parser.add_argument('--include-tactile-images', action='store_true',
                        help='With --all-sensors, also observe legacy tactile JPEG topics')
    parser.add_argument("--type", dest="message_type")
    parser.add_argument("--domain-id", type=int, default=int(os.environ.get("ROS_DOMAIN_ID", "0")))
    parser.add_argument("--reliability", choices=["best_effort", "reliable"], default="best_effort")
    parser.add_argument("--duration", type=float, default=60)
    parser.add_argument("--window", type=float, default=10)
    parser.add_argument("--max-age", type=float, default=.5, help="Mark callback age over this limit stale; never discard a callback")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--jsonl", type=Path, help="Save every one-second report, including transient stalls")
    args = parser.parse_args(argv)
    if not 0 <= args.domain_id <= 232:
        parser.error("domain-id must be in [0, 232]")
    if any(not math.isfinite(v) or v <= 0 for v in (args.duration, args.window, args.max_age)):
        parser.error("duration, window and max-age must be positive finite numbers")
    if args.all_sensors and args.message_type:
        parser.error("--type is only supported with a single --topic")
    if args.include_tactile_images and not args.all_sensors:
        parser.error('--include-tactile-images requires --all-sensors')
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
    from rosidl_runtime_py.utilities import get_message
    from std_msgs.msg import String

    names = ['usb_camera_0', 'usb_camera_1', 'gopro']
    if args.include_tactile_images:
        names += ['tactile_0', 'tactile_1']
    topics = ([f"/sensors/{name}/image_raw/compressed" for name in names]
              + [f"/sensors/tactile_{i}/pressure" for i in range(2)]
              if args.all_sensors else [args.topic or "/sensors/bundle"])
    message_types = {topic: get_message(args.message_type or inferred_type(topic)) for topic in topics}
    probes = {topic: ReceiveProbe(args.window, args.max_age) for topic in topics}
    sender = {}
    rclpy.init(args=[], domain_id=args.domain_id)
    node = Node("sensor_receive_probe")
    reliability = (ReliabilityPolicy.BEST_EFFORT if args.reliability == "best_effort"
                   else ReliabilityPolicy.RELIABLE)
    for topic, probe in probes.items():
        node.create_subscription(message_types[topic], topic,
                                 lambda m, p=probe: p.receive(m, time.monotonic(), time.time_ns()),
                                 QoSProfile(depth=1, reliability=reliability, durability=DurabilityPolicy.VOLATILE))

    def receive_status(message):
        try:
            data = json.loads(message.data)
            if isinstance(data, dict):
                sender.update(report=data, arrived=time.monotonic())
        except (ValueError, TypeError):
            pass

    node.create_subscription(String, "/sensors/sync_status", receive_status, 1)

    def snapshot_topic(topic, probe, now, graph):
        data = probe.snapshot(now)
        data.update(observed_at_unix_ns=time.time_ns(),
                    topic=topic, domain_id=args.domain_id, reliability=args.reliability,
                    publishers=[dict(node=x.node_name, type=x.topic_type,
                                     reliability=x.qos_profile.reliability.name,
                                     durability=x.qos_profile.durability.name)
                                for x in node.get_publishers_info_by_topic(topic)] if graph else [])
        if sender:
            report = sender["report"]
            data["sender_status_age_ms"] = (now - sender["arrived"]) * 1000
            data["sender_topic"] = report.get("topics", {}).get(topic)
            data["sender_healthy"] = report.get("healthy")
            data["sender_missing_sources"] = report.get("missing_fresh_sources")
        return data

    def snapshot(graph=True):
        now = time.monotonic()
        rows = {topic: snapshot_topic(topic, probe, now, graph) for topic, probe in probes.items()}
        return next(iter(rows.values())) if len(rows) == 1 else dict(topics=rows)

    def show_topic(data):
        def number(value):
            return "never" if value is None else f"{value:.1f}"
        pub = data.get("sender_topic") or {}
        print(f"{data['topic']} {data['callback_state']} "
              f"callbacks={data['callbacks']} arrival={data['arrival_hz']:.2f}Hz "
              f"header={data['header_hz']:.2f}Hz sender={number(pub.get('received_hz'))}Hz "
              f"last_callback_age={number(data['last_callback_age_ms'])}ms "
              f"gap_max={number(data['arrival_gap_max_ms'])}ms seq_gaps={data['sequence_gaps']} "
              f"publishers={len(data['publishers'])}", flush=True)

    def show(data):
        for row in data.get("topics", {"single": data}).values():
            show_topic(row)

    history = None
    try:
        if args.jsonl:
            args.jsonl.parent.mkdir(parents=True, exist_ok=True)
            history = args.jsonl.open("w")
        deadline = time.monotonic() + args.duration
        next_report = time.monotonic() + 1
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=.05)
            if time.monotonic() >= next_report:
                data = snapshot()
                show(data)
                if history:
                    history.write(json.dumps(data, allow_nan=False) + "\n")
                    history.flush()
                next_report = time.monotonic() + 1
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if history:
            history.close()
        # Signal handlers can shut down the ROS context before the final snapshot.
        data = snapshot(graph=rclpy.ok())
        print(json.dumps(data, indent=2, allow_nan=False))
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0 if all(probe.callbacks for probe in probes.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
