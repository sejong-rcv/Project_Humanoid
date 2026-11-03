#!/usr/bin/env python3
"""
192.168.99.18
ZeroMQ SUB -> tactile frame -> temporal filtering -> OpenCV visualization

Install:
    pip install pyzmq numpy opencv-python scipy
"""

import json
import time

import cv2
import numpy as np
import zmq


ZMQ_SERVER = "tcp://192.168.99.17:5555"

WINDOW_NAME = "Contact Data_left"
ROWS = 12
COLS = 32

TEMPORAL_ALPHA = 0.2


def temporal_filter(new_frame, prev_frame, alpha=0.2):
    return alpha * new_frame + (1.0 - alpha) * prev_frame


def main():
    context = zmq.Context()
    socket = context.socket(zmq.SUB)

    # Keep the receive queue short so stale frames do not build up.
    # Do not use ZMQ_CONFLATE here because the message is multipart
    # (metadata + ndarray payload).
    socket.setsockopt(zmq.RCVHWM, 2)

    socket.setsockopt(zmq.SUBSCRIBE, b"")
    socket.connect(ZMQ_SERVER)

    print(f"[zmq] SUB connect: {ZMQ_SERVER}")

    window_width = COLS * 30
    window_height = ROWS * 30
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, window_width, window_height)

    prev_frame = np.zeros((ROWS, COLS), dtype=np.float32)

    last_seq = None
    last_report = time.monotonic()
    received_since_report = 0

    try:
        while True:
            metadata_raw, payload = socket.recv_multipart()

            metadata = json.loads(metadata_raw.decode("utf-8"))
            shape = tuple(metadata["shape"])
            dtype = np.dtype(metadata["dtype"])

            frame = np.frombuffer(payload, dtype=dtype).reshape(shape)

            if frame.shape != (ROWS, COLS):
                print(f"[warn] unexpected shape: {frame.shape}")
                continue

            filtered = temporal_filter(frame, prev_frame, TEMPORAL_ALPHA)
            prev_frame = filtered.copy()

            scaled = np.clip(filtered * 255.0, 0, 255).astype(np.uint8)
            colormap = cv2.applyColorMap(scaled, cv2.COLORMAP_VIRIDIS)

            cv2.imshow(WINDOW_NAME, colormap)
            if cv2.waitKey(1) & 0xFF == 27:  # ESC
                break

            seq = int(metadata["seq"])
            if last_seq is not None and seq != last_seq + 1:
                # PUB/SUB is intentionally lossy for real-time streaming.
                # This is informational only.
                pass
            last_seq = seq

            received_since_report += 1
            now = time.monotonic()
            if now - last_report >= 1.0:
                hz = received_since_report / (now - last_report)
                age_ms = (time.time() - float(metadata["timestamp"])) * 1000.0
                print(f"[recv] {hz:6.1f} Hz | seq={seq} | age={age_ms:6.1f} ms")

                received_since_report = 0
                last_report = now

    except KeyboardInterrupt:
        print("\n[main] stopped")
    finally:
        cv2.destroyAllWindows()
        socket.close(0)
        context.term()


if __name__ == "__main__":
    main()
