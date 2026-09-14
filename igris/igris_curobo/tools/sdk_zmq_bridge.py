"""Official native IGRIS SDK <-> ZMQ in WALK_LOW; no robot service calls.

Run in the vendor Ubuntu 24 / Python 3.12 environment with igris_core, igris_c_sdk and pyzmq.
Unlike the legacy ROS bridge, this uses the same native SDK/XTypes as masterarm.
PJS wrist roll/pitch goes through the controller's JointManager and safe sets.
Hands are externally fixed: this process never constructs a HandCmd publisher.
The default owns arms only; --command-waist also owns the three PJS waist axes.
"""
from __future__ import annotations

import argparse
import threading
import time

from dds_zmq_bridge import decimate
from igris_core import ARM_INDICES, UPPER_BODY_INDICES, SdkBackend
from igris_core.streaming import (WALK_MODE, WalkLowCommandGate as CommandGate,
                                  validate_upper_body_command as validate_arm_command)


def to_lowcmd(cmd, sdk, *, command_waist=False, encoder=None):
    validate_arm_command(cmd, command_waist=command_waist)
    axes = UPPER_BODY_INDICES if command_waist else ARM_INDICES
    command = dict(q=[float(cmd['q'][i]) if i in axes else 0. for i in range(31)],
                   dq=[0.] * 31, tau=[0.] * 31,
                   kp=[float(v) for v in cmd['kp']], kd=[float(v) for v in cmd['kd']],
                   kinematic_modes=[1] * 5)
    # Encoder construction is I/O-free. The persistent instance in main gives
    # each native message a core-owned sequence and publisher frame identity.
    return (encoder or SdkBackend(sdk=sdk)).make_lowcmd(command, active_indices=axes)


def from_lowstate(msg, namespace, now, mode):
    joints, imu, header = msg.joint_state(), msg.imu_state(), msg.header()
    return dict(seq=int(header.seq()), t_wall=now,
                t_robot=float(header.sec()) + float(header.nanosec()) * 1e-9,
                ns=namespace, q=[j.q() for j in joints], dq=[j.dq() for j in joints],
                tau=[j.tau_est() for j in joints], mode=mode,
                imu_quat=list(imu.quaternion()), imu_gyro=list(imu.gyroscope()),
                imu_acc=list(imu.accelerometer()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--namespace", required=True)
    parser.add_argument("--domain-id", type=int, default=0)
    parser.add_argument("--command-waist", action="store_true", help="own PJS waist + arms; required by current VR/action chunks")
    parser.add_argument("--bind-host", default="127.0.0.1")
    parser.add_argument("--state-port", type=int, default=5560)
    parser.add_argument("--cmd-port", type=int, default=5561)
    parser.add_argument("--command-hz", type=int, choices=(50,100), default=50,
                        help="100 relays Motion samples on arrival; 50 retains legacy timer publishing")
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
    gate = CommandGate(command_waist=args.command_waist)
    encoder = SdkBackend(sdk=sdk)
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
              " igris_core WALK_LOW command gate/encoder;"
              f" PJS {'waist + arms' if args.command_waist else 'arms only'},"
              f" state=100Hz command={args.command_hz}Hz; waiting for WALK_LOW", flush=True)
        while True:
            now = time.monotonic()
            with lock:
                state = None if latest["state"] is None else dict(latest["state"])
                state_at, mode_at, mode = latest["state_at"], latest["mode_at"], latest["mode"]
            if state is not None:
                # A live LowState does not prove the separately published RobotState is live.
                state["mode"] = mode if now - mode_at <= .3 else None
                state['command_hz'] = args.command_hz
                state['command_timing'] = 'arrival' if args.command_hz == 100 else 'timer'
                gate.observe(state, now=state_at)
                if now - state_at > .3 or now - mode_at > .3:
                    gate.latest = None
                mark = decimate(last_pub, now, 100.)
                if mark is not None and now - state_at <= .3:
                    last_pub = mark
                    state_pub.send_json(state)
            accepted = False
            try:
                cmd = command_sub.recv_json(zmq.NOBLOCK)
                gate.accept(cmd, now=now, wall_now=time.time())
                accepted = True
            except zmq.Again:
                pass
            except (ValueError, TypeError, KeyError, OverflowError) as exc:
                errors += 1
                if errors <= 3:
                    print(f"command rejected: {exc}", flush=True)
            mark = decimate(last_cmd, now, float(args.command_hz))
            cmd = gate.command(now=now)
            # Motion already interpolates at 100 Hz. Relay each new sample once;
            # a second 100 Hz timer would repeat/drop samples due to phase drift.
            # Resume periodic hold after 30 ms without a new stream sample.
            due = (mark is not None if args.command_hz == 50 else
                   accepted or (now-gate.command_at >= .03 and mark is not None))
            if due and cmd is not None:
                last_cmd = now
                publisher.write(to_lowcmd(cmd, sdk, command_waist=args.command_waist, encoder=encoder))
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
