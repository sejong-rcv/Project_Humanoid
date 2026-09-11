"""Official native IGRIS SDK <-> ZMQ, arms only in WALK_LOW; no robot service calls.

Run in the vendor Ubuntu 24 / Python 3.12 environment with igris_c_sdk and pyzmq.
Unlike the legacy ROS bridge, this uses the same native SDK/XTypes as masterarm.
PJS wrist roll/pitch goes through the controller's JointManager and safe sets.
Hands are externally fixed: this process never constructs a HandCmd publisher.
"""
from __future__ import annotations

import argparse
import json
import threading
import time

from dds_zmq_bridge import decimate, validate_command

WALK_MODE = "ROBOT_STATE_WALK_LOW"
ARM = range(15, 29)
FIXED = tuple(range(15)) + (29, 30)


def validate_arm_command(cmd, previous=None):
    validate_command(cmd, previous)
    if any(v != 1 or isinstance(v, bool) for v in cmd["kinematic_modes"]):
        raise ValueError("IK output must be PJS joint angles, never MS motor angles")
    if any(cmd[name][i] != 0 for name in ("kp", "kd") for i in FIXED):
        raise ValueError("masterarm profile requires zero gains on non-arm axes")
    if any(v != 0 for v in cmd["dq"]):
        raise ValueError("arm position profile requires zero dq")
    return cmd


def to_lowcmd(cmd, sdk):
    validate_arm_command(cmd)
    msg = sdk.LowCmd()
    msg.kinematic_modes([sdk.KinematicMode.PJS] * 5)
    for i, motor in enumerate(msg.motors()):
        motor.id(i)
        motor.q(float(cmd["q"][i]) if i in ARM else 0.)
        motor.dq(0.)
        motor.tau(0.)
        motor.kp(float(cmd["kp"][i]))
        motor.kd(float(cmd["kd"][i]))
    return msg


def from_lowstate(msg, namespace, now, mode):
    joints, imu, header = msg.joint_state(), msg.imu_state(), msg.header()
    return dict(seq=int(header.seq()), t_wall=now,
                t_robot=float(header.sec()) + float(header.nanosec()) * 1e-9,
                ns=namespace, q=[j.q() for j in joints], dq=[j.dq() for j in joints],
                tau=[j.tau_est() for j in joints], mode=mode,
                imu_quat=list(imu.quaternion()), imu_gyro=list(imu.gyroscope()),
                imu_acc=list(imu.accelerometer()))


class CommandGate:
    """Keep last arm hold only while robot state remains fresh and in WALK_LOW.

    Mode/state loss discards the hold. First/reconnected commands must match measured
    arms within 0.1 rad; continuous commands additionally use the shared step gate.
    """
    def __init__(self):
        self.state = self.latest = None
        self.state_at = self.command_at = float("-inf")

    def observe(self, state, *, now):
        # Check the *previous* state age before refreshing it: a returning state stream
        # must not revive an old command if the main loop stalled through the whole gap.
        self.command(now=now)
        self.state, self.state_at = state, now
        if state["mode"] != WALK_MODE:
            self.latest = None

    def command(self, *, now):
        if self.state is None or self.state["mode"] != WALK_MODE or now - self.state_at > .3:
            self.latest = None
        return self.latest

    def accept(self, cmd, *, now):
        previous = self.command(now=now)
        if self.state is None or self.state["mode"] != WALK_MODE or now - self.state_at > .3:
            raise ValueError("fresh WALK_LOW state required")
        continuous = previous is not None and now - self.command_at <= .3
        validate_arm_command(cmd, previous if continuous else None)
        if not continuous and max(abs(cmd["q"][i] - self.state["q"][i]) for i in ARM) > .1:
            raise ValueError("first command must be near measured arms; re-arm")
        self.latest, self.command_at = cmd, now


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--namespace", required=True)
    parser.add_argument("--domain-id", type=int, default=0)
    parser.add_argument("--bind-host", default="127.0.0.1")
    parser.add_argument("--state-port", type=int, default=5560)
    parser.add_argument("--cmd-port", type=int, default=5561)
    args = parser.parse_args(argv)
    if args.domain_id < 0 or any(not 0 < port < 65536 for port in (args.state_port, args.cmd_port)):
        parser.error("invalid domain or port")

    import igris_c_sdk as sdk
    import zmq

    if not hasattr(sdk, "ChannelFactory"):
        raise RuntimeError("Native igris_c_sdk is required; clear ROS PYTHONPATH with env -u PYTHONPATH")

    lock = threading.Lock()
    latest = dict(state=None, state_at=float("-inf"), mode=None, mode_at=float("-inf"))

    def on_state(msg):
        with lock:
            latest["state"] = from_lowstate(msg, args.namespace, time.time(), latest["mode"])
            latest["state_at"] = time.monotonic()

    def on_mode(msg):
        with lock:
            latest["mode"] = msg.state().name
            latest["mode_at"] = time.monotonic()

    channel = sdk.ChannelFactory.Instance()
    channel.Init(args.domain_id, args.namespace)
    publisher = sdk.LowCmdPublisher("rt/lowcmd", sdk.QosProfile.SensorData())
    state_sub = sdk.LowStateSubscriber("rt/lowstate", sdk.QosProfile.SensorData())
    mode_sub = sdk.RobotStateSubscriber("rt/robotstate")
    context = zmq.Context()
    state_pub, command_sub = context.socket(zmq.PUB), context.socket(zmq.SUB)
    gate = CommandGate()
    last_pub = last_cmd = None
    errors, status_at = 0, time.monotonic()
    try:
        if not publisher.init() or not state_sub.init(on_state) or not mode_sub.init(on_mode):
            raise RuntimeError("native SDK channel initialization failed")
        state_pub.setsockopt(zmq.LINGER, 0)
        command_sub.setsockopt(zmq.LINGER, 0)
        command_sub.setsockopt(zmq.CONFLATE, 1)
        command_sub.setsockopt(zmq.SUBSCRIBE, b"")
        state_pub.bind(f"tcp://{args.bind_host}:{args.state_port}")
        command_sub.bind(f"tcp://{args.bind_host}:{args.cmd_port}")
        print(f"native SDK {sdk.__version__}, namespace={args.namespace}, domain={args.domain_id};"
              " PJS arms only, state=100Hz command=50Hz; waiting for WALK_LOW", flush=True)
        while True:
            now = time.monotonic()
            with lock:
                state = None if latest["state"] is None else dict(latest["state"])
                state_at, mode_at, mode = latest["state_at"], latest["mode_at"], latest["mode"]
            if state is not None:
                # A live LowState does not prove the separately published RobotState is live.
                state["mode"] = mode if now - mode_at <= .3 else None
                gate.observe(state, now=state_at)
                if now - state_at > .3 or now - mode_at > .3:
                    gate.latest = None
                mark = decimate(last_pub, now, 100.)
                if mark is not None and now - state_at <= .3:
                    last_pub = mark
                    state_pub.send_json(state)
            try:
                cmd = command_sub.recv_json(zmq.NOBLOCK)
                gate.accept(cmd, now=now)
            except zmq.Again:
                pass
            except (ValueError, TypeError, KeyError, OverflowError) as exc:
                errors += 1
                if errors <= 3:
                    print(f"command rejected: {exc}", flush=True)
            mark = decimate(last_cmd, now, 50.)
            cmd = gate.command(now=now)
            if mark is not None and cmd is not None:
                last_cmd = mark
                publisher.write(to_lowcmd(cmd, sdk))
            if now >= status_at:
                print(f"mode={None if state is None else state['mode']}"
                      f" publishing={cmd is not None} rejected={errors}", flush=True)
                status_at = now + 2.
            time.sleep(.001)
    except KeyboardInterrupt:
        pass
    finally:
        state_sub.stop()
        mode_sub.stop()
        publisher.stop()
        channel.Release()
        state_pub.close(0)
        command_sub.close(0)
        context.term()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
