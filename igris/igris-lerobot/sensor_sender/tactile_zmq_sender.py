#!/usr/bin/env python3
"""
192.168.99.17
Arduino tactile sensor -> preprocessing -> ZeroMQ PUB

Install:
    pip install pyserial pyzmq numpy
"""

import json
import time
import threading

import numpy as np
import serial
import zmq


# Stable Linux device path from /dev/serial/by-id/
SERIAL_PORT = "/dev/serial/by-id/usb-FTDI_FT232R_USB_UART_A50285BI-if00-port0"
BAUD = 2_000_000

ZMQ_BIND = "tcp://0.0.0.0:5555"

ROWS = 12
COLS = 32
THRESHOLD = 21
NOISE_SCALE = 60.0

contact_data_norm = np.zeros((ROWS, COLS), dtype=np.float32)
data_lock = threading.Lock()
initialized = threading.Event()


def read_matrix(ser_dev, current):
    """
    Parse the Arduino text protocol used by the original script.

    A short/blank line terminates one frame.
    Each valid frame must contain 12 rows.
    """
    try:
        line = ser_dev.readline().decode("utf-8", errors="ignore").strip()
    except Exception:
        return current, None

    if len(line) < 10:
        frame = None
        if current is not None and len(current) == ROWS:
            try:
                candidate = np.asarray(current, dtype=np.float32)
                if candidate.shape == (ROWS, COLS):
                    frame = candidate
            except ValueError:
                pass
        return [], frame

    if current is not None:
        try:
            values = [int(v) for v in line.split()]
        except ValueError:
            return current, None

        if len(values) == COLS:
            current.append(values)

    return current, None


def serial_reader(ser_dev):
    global contact_data_norm

    # -------- initial median calibration --------
    calibration_frames = []
    current = []

    print("[serial] collecting 31 calibration frames...")

    while len(calibration_frames) < 31:
        if ser_dev.in_waiting <= 0:
            time.sleep(0.0005)
            continue

        current, frame = read_matrix(ser_dev, current)
        if frame is not None:
            calibration_frames.append(frame)

    median = np.median(np.stack(calibration_frames, axis=0), axis=0)
    initialized.set()
    print("[serial] calibration complete")

    # -------- continuous tactile stream --------
    current = []

    while True:
        if ser_dev.in_waiting <= 0:
            time.sleep(0.0005)
            continue

        current, frame = read_matrix(ser_dev, current)
        if frame is None:
            continue

        contact_data = frame - median - THRESHOLD
        contact_data = np.clip(contact_data, 0, 100)

        max_value = float(np.max(contact_data))
        if max_value < THRESHOLD:
            normalized = contact_data / NOISE_SCALE
        elif max_value > 0:
            normalized = contact_data / max_value
        else:
            normalized = np.zeros_like(contact_data)

        normalized = normalized.astype(np.float32, copy=False)

        with data_lock:
            contact_data_norm = normalized


def main():
    print(f"[serial] open {SERIAL_PORT} @ {BAUD}")
    ser_dev = serial.Serial(SERIAL_PORT, BAUD, timeout=0.1)
    ser_dev.reset_input_buffer()

    thread = threading.Thread(target=serial_reader, args=(ser_dev,), daemon=True)
    thread.start()

    print("[main] waiting for calibration...")
    initialized.wait()

    context = zmq.Context()
    socket = context.socket(zmq.PUB)
    socket.setsockopt(zmq.SNDHWM, 2)
    socket.bind(ZMQ_BIND)

    print(f"[zmq] PUB bind: {ZMQ_BIND}")
    print("[zmq] receiver should connect to tcp://192.168.99.17:5555")

    seq = 0
    try:
        while True:
            with data_lock:
                frame = contact_data_norm.copy()

            metadata = {
                "seq": seq,
                "timestamp": time.time(),
                "shape": list(frame.shape),
                "dtype": str(frame.dtype),
            }

            socket.send_multipart(
                [
                    json.dumps(metadata).encode("utf-8"),
                    frame.tobytes(order="C"),
                ],
                copy=False,
            )

            seq += 1

            # ~100 Hz transmission.
            # Increase/decrease depending on the tactile sensor update rate.
            time.sleep(0.01)

    except KeyboardInterrupt:
        print("\n[main] stopped")
    finally:
        socket.close(0)
        context.term()
        ser_dev.close()


if __name__ == "__main__":
    main()
