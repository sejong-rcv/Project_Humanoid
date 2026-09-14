"""Local controller inputs plus a real DDS LowCmd publisher for development."""
from __future__ import annotations

import argparse
import heapq
import json
import math
import socket
import threading
import time

from .sdk_bridge import lowstate_from_sdk

SOCKET_PATH = "/tmp/tow3-mock-input.sock"
# Simulator PD gains in SDK joint order; PJS for all five groups.
KP = (50, 25, 25, 500, 200, 50, 500, 50, 50, 500, 200, 50, 500, 50, 50,
      50, 50, 30, 30, 15, 15, 15, 50, 50, 30, 30, 15, 15, 15, 2, 5)
KD = (.8, .8, .8, 3, .5, .5, 3, 3, 3, 3, .5, .5, 3, 3, 3,
      .5, .5, .15, .15, .1, .1, .1, .5, .5, .15, .15, .1, .1, .1, .05, .1)


class ControllerInput:
    def __init__(self, double_click_seconds=.35):
        self.sides = [dict(id=i, online=True, fault=0, sw1=0, sw2=0, sw3=0,
                           sel=0, trigger=0., x=0., y=0.) for i in range(2)]
        self.pending = []
        self.double_gap = min(.12, double_click_seconds / 2)
        self.busy_until = 0.

    def command(self, text, now):
        if text in ("a", "aa", "b", "c"):
            if now < self.busy_until:
                raise ValueError("button gesture still in progress; retry shortly")
            key = {"a": "sw3", "aa": "sw3", "b": "sw2", "c": "sw1"}[text]
            width = self.double_gap / 3
            pulses = (0., self.double_gap) if text == "aa" else (0.,)
            for offset in pulses:
                heapq.heappush(self.pending, (now + offset, key, 1))
                heapq.heappush(self.pending, (now + offset + width, key, 0))
            self.busy_until = now + pulses[-1] + width
        elif text in ("left", "right", "center"):
            self.sides[1]["x"] = {"left": -1., "right": 1., "center": 0.}[text]
        elif text not in ("status", "quit"):
            raise ValueError("use a, aa, b, c, left, right, center, status, quit")

    def frame(self, now):
        while self.pending and self.pending[0][0] <= now:
            _, key, value = heapq.heappop(self.pending)
            self.sides[1][key] = value
        # No robot.valid or publishState is synthesized.
        return {"controllerProc": {"sides": [side.copy() for side in self.sides]}}


class MockTow3:
    def __init__(self, runtime):
        self.runtime = runtime
        self.inputs = ControllerInput(runtime.config.pyroki.double_click_seconds)
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.seed = None
        self.last_state_at = None
        self.sent = 0
        self.thread = None
        self.publisher = self.subscriber = self.server = None

    def receive(self, msg):
        state = lowstate_from_sdk(msg)
        with self.lock:
            if self.seed is None:
                self.seed = tuple(state.joint_q)
            self.last_state_at = state.received_at

    def start(self):
        sdk = self.runtime.bridge.sdk
        factory = self.runtime.bridge.upstream
        self.publisher = sdk.LowCmdPublisher(factory, "rt/lowcmd", sdk.QosProfile.SensorData())
        self.subscriber = sdk.LowStateSubscriber(factory, "rt/lowstate", sdk.QosProfile.SensorData())
        if not self.publisher.init() or not self.subscriber.init(self.receive):
            raise RuntimeError("mock DDS endpoints failed to initialize")
        self.server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.server.bind(SOCKET_PATH)
        self.server.listen(4)
        self.server.setblocking(False)
        self.runtime.on_telemetry(self.inputs.frame(time.monotonic()))
        self.thread = threading.Thread(target=self.run, name="mock-tow3", daemon=True)
        self.thread.start()

    def status(self):
        now = time.monotonic()
        with self.lock:
            age = None if self.last_state_at is None else round(now - self.last_state_at, 3)
        return dict(mock=True, published=self.sent, reverse_lowstate_age=age,
                    mode=self.runtime.palm.mode.value, joystick=self.inputs.sides[1]["x"],
                    requested_mode=(self.runtime.palm.requested_mode.value
                                    if self.runtime.palm.requested_mode else None),
                    approach_cm=round(self.runtime.palm.approach_gap_m * 100, 2),
                    twist_rad=round(self.runtime.palm.twist_angle_rad, 3),
                    twist_requested_deg=round(math.degrees(self.runtime.palm.requested_twist_angle_rad), 2),
                    twist_applied_deg=round(math.degrees(self.runtime.palm.applied_twist_angle_rad), 2),
                    twist_limit_reason=self.runtime.palm.twist_limit_reason,
                    waist_target_rad=self.runtime.waist.yaw_target,
                    waist_measured_rad=(self.runtime.latest_target_state.joint_q[0]
                                        if self.runtime.latest_target_state else None),
                    stopped=self.runtime.stop_reason)

    def run(self):
        sdk = self.runtime.bridge.sdk
        msg = sdk.LowCmd()
        msg.kinematic_modes([sdk.KinematicMode.PJS] * 5)
        try:
            while not self.stop.is_set() and not self.runtime.is_stopped:
                now = time.monotonic()
                try:
                    connection, _ = self.server.accept()
                except BlockingIOError:
                    connection = None
                if connection is not None:
                    with connection:
                        connection.settimeout(.1)
                        try:
                            command = connection.recv(128).decode().strip().lower()
                            self.inputs.command(command, now)
                            if command == "quit":
                                self.runtime.request_stop("operator signal")
                            reply = self.status()
                        except (ValueError, OSError) as exc:
                            reply = {"error": str(exc)}
                        try:
                            connection.sendall(json.dumps(reply).encode())
                        except OSError:
                            pass
                self.runtime.on_telemetry(self.inputs.frame(now), now)
                with self.lock:
                    seed, received = self.seed, self.last_state_at
                if seed is not None and now - received <= self.runtime.config.safety.lowstate_max_age:
                    for i, motor in enumerate(msg.motors()):
                        motor.id(i)
                        motor.q(seed[i])
                        motor.dq(0.)
                        motor.tau(0.)
                        motor.kp(KP[i])
                        motor.kd(KD[i])
                    wall = time.time_ns()
                    msg.header().seq(self.sent)
                    msg.header().sec(wall // 1_000_000_000)
                    msg.header().nanosec(wall % 1_000_000_000)
                    self.publisher.write(msg)
                    self.sent += 1
                self.stop.wait(max(0., .01 - (time.monotonic() - now)))
        except Exception:
            self.runtime.request_stop("mock input failed")
            raise

    def close(self):
        self.stop.set()
        if self.thread:
            self.thread.join(2.)
        if self.server:
            self.server.close()
            from pathlib import Path
            Path(SOCKET_PATH).unlink(missing_ok=True)
        if self.subscriber:
            self.subscriber.stop()
        if self.publisher:
            self.publisher.stop()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--send", required=True)
    args = parser.parse_args()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(2.)
        client.connect(SOCKET_PATH)
        client.sendall(args.send.encode())
        print(client.recv(4096).decode())


if __name__ == "__main__":
    main()
