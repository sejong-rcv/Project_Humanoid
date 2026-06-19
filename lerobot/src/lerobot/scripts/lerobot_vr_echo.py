#!/usr/bin/env python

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

"""Quick ZMQ VR-stream check — `ros2 topic echo` style, terminal logs only.

Subscribes to the VR PUB server (head image + both controller poses) over ZMQ and
prints one line per *newly arrived* frame, so you can confirm the stream is alive and
flowing. No dataset, no robot, no recording.

Usage:
    uv run python -m lerobot.scripts.lerobot_vr_echo
    uv run python -m lerobot.scripts.lerobot_vr_echo --address 127.0.0.1 --port 5557
    uv run python -m lerobot.scripts.lerobot_vr_echo --n 100   # stop after 100 frames
"""

import argparse
import time

from lerobot.vr.vr_receiver import VRReceiver, VRReceiverConfig


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--address", default="127.0.0.1", help="VR publisher address (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=5557, help="VR publisher port (default: 5557)")
    ap.add_argument("--timeout-ms", type=int, default=1000, help="per-frame recv timeout (default: 1000)")
    ap.add_argument("--n", type=int, default=0, help="stop after N frames (0 = run until Ctrl-C)")
    args = ap.parse_args()

    cfg = VRReceiverConfig(address=args.address, port=args.port, timeout_ms=args.timeout_ms)
    receiver = VRReceiver(cfg)

    print(f"[vr-echo] connecting to tcp://{args.address}:{args.port} ...")
    try:
        receiver.connect()  # warms up: raises if no frame arrives within warmup_s
    except Exception as e:
        print(f"[vr-echo] NO DATA: {e}")
        print("[vr-echo] -> publisher not running, wrong address/port, or firewall blocking.")
        return

    print(f"[vr-echo] CONNECTED. resolution = {receiver.width}x{receiver.height}. Ctrl-C to stop.\n")

    timeout_s = args.timeout_ms / 1000.0
    count = 0
    drops = 0
    prev_seq: int | None = None
    t0 = time.perf_counter()
    try:
        while True:
            # Only wake when the read thread signals a fresh frame; get_latest() alone
            # would return the same cached frame at full CPU speed.
            if not receiver.new_frame_event.wait(timeout=timeout_s):
                print(f"[vr-echo] no new frame within {args.timeout_ms} ms (stream stalled?)")
                continue

            vr = receiver.get_latest()  # clears the event, returns the latest VRFrame
            count += 1

            gap = ""
            if prev_seq is not None and vr.seq is not None and vr.seq > prev_seq + 1:
                missed = vr.seq - prev_seq - 1
                drops += missed
                gap = f"  (!! missed {missed}, total drops={drops})"
            prev_seq = vr.seq

            rate = count / max(time.perf_counter() - t0, 1e-9)
            p = vr.pose_values
            print(
                f"#{count:>6}  seq={vr.seq}  ep={vr.ep!r}  t_cap={vr.t_capture:.3f}  "
                f"img={tuple(vr.image_rgb.shape)} {vr.image_rgb.dtype}  ~{rate:.1f} Hz{gap}"
            )
            print(
                f"         L pos=({p['left_ee.x']:+.3f}, {p['left_ee.y']:+.3f}, {p['left_ee.z']:+.3f})"
                f"   R pos=({p['right_ee.x']:+.3f}, {p['right_ee.y']:+.3f}, {p['right_ee.z']:+.3f})"
            )

            if args.n and count >= args.n:
                break
    except KeyboardInterrupt:
        print("\n[vr-echo] stopped by user.")
    finally:
        if receiver.is_connected:
            receiver.disconnect()
        print(f"[vr-echo] done: received {count} frames, {drops} dropped (by seq gap).")


if __name__ == "__main__":
    main()
