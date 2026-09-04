#!/usr/bin/env python3
"""Inspect a VR ZMQ pose stream without a robot: which side each JSON hand is on, how the
frames are oriented, and how fast it runs. Use it to decide between a publisher fix and
``--hand-mapping swap`` before teleoperating.

    python tools/zmq_probe.py --address 192.168.99.29 --port 5557 --seconds 5 --save probe.jsonl

Robot convention (pelvis frame): x forward, y LEFT, z up. A relaxed left hand hangs at about
(-0.05, +0.18, -0.18) m, a relaxed right hand at (-0.05, -0.18, -0.18). Quaternions are xyzw.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import zmq


def rotation(xyzw):
    x, y, z, w = xyzw
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--address", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--save", help="append every raw frame to this JSONL file")
    args = parser.parse_args()

    ctx = zmq.Context()
    sock = ctx.socket(zmq.SUB)
    sock.setsockopt(zmq.SUBSCRIBE, b"")
    sock.setsockopt(zmq.RCVTIMEO, 2000)
    sock.connect(f"tcp://{args.address}:{args.port}")
    print(f"listening on tcp://{args.address}:{args.port} for {args.seconds:.0f} s ...")
    frames, bad = [], 0
    t0 = time.time()
    out = open(args.save, "a") if args.save else None
    while time.time() - t0 < args.seconds:
        try:
            raw = sock.recv()
        except zmq.Again:
            print("  (no frame for 2 s)")
            continue
        if out:
            out.write(raw.decode("utf-8", "replace").rstrip("\n") + "\n")
        try:
            frames.append(json.loads(raw))
        except ValueError:
            bad += 1
    if out:
        out.close()
    if not frames:
        print("no frames received -- is the publisher bound and on this network?")
        return 1

    elapsed = time.time() - t0
    last = frames[-1]
    print(f"frames {len(frames)} ({len(frames) / elapsed:.1f} Hz), malformed {bad}, keys {sorted(last.keys())}, "
          f"ee_frame={last.get('ee_frame')!r}, seq {frames[0].get('seq')} -> {last.get('seq')}")
    for key in ("left", "right", "head", "hmd"):
        if key not in last:
            continue
        pos = np.array([f[key]["pos"] for f in frames if key in f], dtype=float)
        quat = np.array(last[key]["quat"], dtype=float)
        rot = rotation(quat)
        print(f"{key:5s} pos mean {np.round(pos.mean(0), 3)}  std {np.round(pos.std(0), 3)}  |quat| {np.linalg.norm(quat):.3f}")
        print(f"      frame axes expressed in robot_base:  x->{np.round(rot[:, 0], 2)}  y->{np.round(rot[:, 1], 2)}  z->{np.round(rot[:, 2], 2)}")
    if "left" in last and "right" in last:
        left = np.array(last["left"]["pos"], dtype=float)
        right = np.array(last["right"]["pos"], dtype=float)
        side = "LEFT (+y) -> labels match the robot" if left[1] > right[1] else "RIGHT (-y) -> labels are CROSSED (use --hand-mapping swap or fix the publisher)"
        print(f"hand distance {np.linalg.norm(left - right):.3f} m | JSON 'left' is on the robot's {side}")
        if abs(left[1] - right[1]) < 0.05:
            print("warning: hands are less than 5 cm apart in y -- hold them at your sides for a clear verdict")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
