#!/usr/bin/env python3
"""Validate fresh camera JPEGs and calibrated tactile arrays from all five sensors."""

import argparse
import math
from pathlib import Path
import time

import cv2
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage, Image

from sensor_dds import DEFAULT_CONFIG, domain_for, has_image, load_config, sensor_qos, topic_for


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--domain-id", type=int)
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--min-frames", type=int, default=10)
    args = parser.parse_args(argv)
    if not math.isfinite(args.timeout) or args.timeout <= 0 or args.min_frames < 1:
        parser.error("timeout and min-frames must be positive")
    config = load_config(args.config)
    counts = {sensor["name"]: 0 for sensor in config["sensors"]}
    stamps = {}
    invalid = {name: 0 for name in counts}
    node = None

    def callback(sensor, message):
        name = sensor["name"]
        stamp = message.header.stamp.sec * 10**9 + message.header.stamp.nanosec
        valid = message.header.frame_id == name and stamp > 0
        if not has_image(config, sensor):
            rows, cols = sensor.get('rows', 12), sensor.get('cols', 32)
            valid = valid and (message.encoding == '32FC1' and (message.height, message.width) == (rows, cols)
                              and message.step >= cols * 4 and len(message.data) == rows * message.step)
            if valid:
                values = np.ndarray((rows, cols), dtype='>f4' if message.is_bigendian else '<f4',
                                    buffer=bytes(message.data), strides=(message.step, 4))
                valid = np.isfinite(values).all() and values.min() >= 0 and values.max() <= 1
        else:
            frame = cv2.imdecode(np.asarray(message.data, dtype=np.uint8), cv2.IMREAD_COLOR) if message.data else None
            expected = ((sensor.get('height',480),sensor.get('width',640)) if sensor['kind']=='usb'
                        else (sensor.get('rows',12),sensor.get('cols',32)) if sensor['kind']=='tactile'
                        else (sensor.get('resolution',720),1280 if sensor.get('resolution',720)==720 else 1920))
            valid = valid and frame is not None and frame.shape[:2] == expected
        if not valid:
            invalid[name] += 1
            return
        if stamp > stamps.get(name, 0):
            counts[name] += 1
            stamps[name] = stamp

    try:
        rclpy.init(args=[], domain_id=domain_for(config, args.domain_id))
        node = Node("five_sensor_receiver_check")
        for sensor in config["sensors"]:
            node.create_subscription(
                CompressedImage if has_image(config, sensor) else Image,
                topic_for(config, sensor, 'image_raw/compressed' if has_image(config, sensor) else 'pressure'),
                lambda message, s=sensor: callback(s, message), sensor_qos())
        deadline = time.monotonic() + args.timeout
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
            if all(count >= args.min_frames for count in counts.values()):
                break
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    for name in counts:
        print(f"{name}: {counts[name]} distinct frames, {invalid[name]} invalid")
    return 0 if all(n >= args.min_frames for n in counts.values()) and not any(invalid.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
