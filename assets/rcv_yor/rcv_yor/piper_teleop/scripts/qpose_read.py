#!/usr/bin/env python3
"""Read Piper motor encoder q in real time from raw SocketCAN feedback.

This is intentionally read-only: it does not enable torque and does not send
motion commands. It decodes Piper high-speed motor feedback frames:

  0x251..0x256: joint 1..6 velocity/current/position

Run:
  python script/qpose_read.py --can can_left
  python script/qpose_read.py --can can_right --hz 20
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np


PIPER_HIGH_SPEED_BASE_ID = 0x251
PIPER_JOINTS = 6


def _i16_be(data: bytes, offset: int) -> int:
    return int.from_bytes(data[offset : offset + 2], byteorder="big", signed=True)


def _u16_be(data: bytes, offset: int) -> int:
    return int.from_bytes(data[offset : offset + 2], byteorder="big", signed=False)


def _i32_be(data: bytes, offset: int) -> int:
    return int.from_bytes(data[offset : offset + 4], byteorder="big", signed=True)


def validate_can_interface(channel: str) -> None:
    path = Path("/sys/class/net") / channel
    if not path.exists():
        available = sorted(
            p.name
            for p in Path("/sys/class/net").iterdir()
            if p.name.startswith(("can", "slcan", "vcan"))
        )
        raise RuntimeError(
            f"CAN interface {channel!r} does not exist. "
            f"Available CAN interfaces: {available or 'none'}"
        )

    state = (path / "operstate").read_text().strip()
    if state != "up":
        raise RuntimeError(f"CAN interface {channel!r} is {state!r}, not 'up'.")


def format_float_list(values: list[float | None], ndigits: int) -> list[float | None]:
    out: list[float | None] = []
    for value in values:
        out.append(None if value is None else round(value, ndigits))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--can", default="can_left", help="SocketCAN channel")
    parser.add_argument("--hz", type=float, default=10.0, help="print rate")
    parser.add_argument(
        "--stale-ms",
        type=float,
        default=500.0,
        help="mark a joint stale if its last frame is older than this",
    )
    args = parser.parse_args()

    if args.hz <= 0:
        raise ValueError("--hz must be positive")

    try:
        import can
    except ImportError as exc:
        raise SystemExit(
            "python-can is not installed in this environment. "
            "Run this from the rcv_yor environment or install python-can."
        ) from exc

    validate_can_interface(args.can)

    q: list[float | None] = [None] * PIPER_JOINTS
    dq: list[float | None] = [None] * PIPER_JOINTS
    current: list[float | None] = [None] * PIPER_JOINTS
    last_rx: list[float | None] = [None] * PIPER_JOINTS
    next_print = 0.0
    print_period = 1.0 / args.hz
    stale_s = args.stale_ms / 1000.0

    print(f"[qpose_read] channel={args.can} source=raw CAN 0x251..0x256")
    print("[qpose_read] read-only; move the arm by hand and watch q(rad/deg)")

    bus = can.Bus(interface="socketcan", channel=args.can, receive_own_messages=False)
    try:
        while True:
            msg = bus.recv(timeout=0.05)
            now = time.monotonic()

            if msg is not None:
                joint = msg.arbitration_id - PIPER_HIGH_SPEED_BASE_ID
                if 0 <= joint < PIPER_JOINTS and len(msg.data) >= 8:
                    data = bytes(msg.data)
                    dq[joint] = _i16_be(data, 0) / 1000.0
                    current[joint] = _u16_be(data, 2) / 1000.0
                    q[joint] = _i32_be(data, 4) / 1000.0
                    last_rx[joint] = now

            if now < next_print:
                continue
            next_print = now + print_period

            q_deg = [
                None if value is None else math.degrees(value)
                for value in q
            ]
            ages_ms = [
                None if stamp is None else round((now - stamp) * 1000.0, 1)
                for stamp in last_rx
            ]
            stale = [
                i + 1
                for i, stamp in enumerate(last_rx)
                if stamp is None or (now - stamp) > stale_s
            ]

            print(
                "q(rad)="
                f"{format_float_list(q, 4)}  "
                "q(deg)="
                f"{format_float_list(q_deg, 2)}  "
                "dq(rad/s)="
                f"{format_float_list(dq, 3)}  "
                "age(ms)="
                f"{ages_ms}"
                + (f"  STALE joints={stale}" if stale else ""),
                flush=True,
            )
    except KeyboardInterrupt:
        print("\n[qpose_read] stopped")
        return 0
    finally:
        bus.shutdown()


if __name__ == "__main__":
    sys.exit(main())



# left_init pose
# q(rad)=[0.045, 2.292, -2.906, 0.155, -0.231, 0.028]  q(deg)=[2.58, 131.32, -166.5, 8.88, -13.24, 1.6]

# right_init pose
# q(rad)=[-0.039, 2.239, -2.82, 1.019, 0.007, -1.624]  q(deg)=[-2.23, 128.29, -161.57, 58.38, 0.4, -93.05]
