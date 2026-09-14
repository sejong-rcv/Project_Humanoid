"""DDS <-> ZMQ bridge: IGRIS-C LowState -> JSON PUB, JSON SUB -> LowCmd.

Runs where DDS works and ``igris_ik`` does not exist -- inside the sim container
(``sim_local/start_dds_bridge.sh``) or the robot venv -- so it is a dependency-free script
that re-implements the JSON contract of :mod:`igris_ik.realtime.robot_io` by hand;
``tests/test_dds_bridge_logic.py`` round-trips the two implementations against each other.
DDS/ZMQ are imported inside :func:`main` only, so the logic stays importable (and testable)
in the cuRobo venv.

    # container (sim), from the host:
    igris/sim_local/start_dds_bridge.sh
    # robot:
    uv run --no-sync python tools/dds_zmq_bridge.py --ns igris_c_IG17 \
        --igris-root /home/rcv/workspace/Project_Humanoid/igris

State PUB (``tcp://*:5560``, decimated to ``--state-hz``)::

    {"seq", "t_wall", "t_robot"|null, "ns", "q":[31], "dq":[31], "tau":[31], "mode": str|null,
     "imu_quat":[4], "imu_gyro":[3], "imu_acc":[3]}

``imu_quat`` is ``LowState.imu_state.quaternion`` verbatim: wxyz, the world pose of the IMU
site, which is mounted on base_link (the pelvis) turned +90 deg about y -- see
:mod:`igris_ik.realtime.gravity` for the base/gravity math that reads it back.

Command SUB bind (``tcp://*:5561``) -> LowCmd at ``--cmd-hz``::

    {"seq", "t_wall", "q":[31], "dq":[31], "kp":[31], "kd":[31], "kinematic_modes":[5]}

Watchdog: a command older than ``--watchdog-ms`` is *still* republished at ``--cmd-hz`` (a
gap would trip the controller's JOINT_HOLD); nothing is published until the first command
arrives.

Threat model: a trusted lab LAN with **exactly one publisher -- the monitor -- connected at a
time**. The command bind is not authenticated and ZMQ SUB merges every publisher's frames, so
two monitors would interleave two different intents into one PD loop. What :func:`validate_command`
adds is not access control but a floor under an *accidental* bad frame from that one publisher:
a non-finite target, a gain above the vendor ceiling, a per-joint jump larger than
``--max-step-rad`` (measured against the live stream only -- a gap longer than the watchdog
window exempts the next frame, so a re-``Arm`` is not wedged out by a stale baseline).
Restrict the port at the network layer (or ``--bind-host``) if the LAN is not trusted.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import struct
import sys
import time

JOINT_COUNT = 31
KINEMATIC_MODE_COUNT = 5
FRAME_ID = ["\x00"] * 256  # native Header.frame_id is char[256], see sonic/lowcmd_pub.py
_VECTORS = ("q", "dq", "kp", "kd")

# Vendor hold gains, copied from igris/sim_local/params_sonic_vendor.yaml (31-entry SDK motor
# order) -- the same arrays igris_ik.realtime.robot_control publishes as VENDOR_HOLD_KP/KD.
_VENDOR_KP = [
    121.51457, 660.634418, 230.579719, 118.435253, 122.136354, 121.51457, 118.435253,
    93.373568, 77.634366, 118.435253, 122.136354, 121.51457, 118.435253, 93.373568,
    77.634366, 121.51457, 121.51457, 121.51457, 121.51457, 30.0, 30.0, 30.0,
    121.51457, 121.51457, 121.51457, 121.51457, 30.0, 30.0, 30.0, 0.0, 0.0,
]
_VENDOR_KD = [
    6.077864, 34.67, 12.1, 15.079645, 10.367256, 6.077864, 15.079645, 14.863025,
    12.355893, 15.079645, 10.367256, 6.077864, 15.079645, 14.863025, 12.355893,
    6.077864, 6.077864, 6.077864, 6.077864, 3.0, 3.0, 3.0, 6.077864, 6.077864,
    6.077864, 6.077864, 3.0, 3.0, 3.0, 0.0, 0.0,
]
# 1.5x vendor, matching the monitor's own slider ceiling; the two zero-gain neck axes get the
# wrist ceiling instead of a hard 0 so a deliberate neck hold is still expressible.
GAIN_CEIL_KP = [1.5 * value if value else 45.0 for value in _VENDOR_KP]
GAIN_CEIL_KD = [1.5 * value if value else 4.5 for value in _VENDOR_KD]
MAX_STEP_RAD = 0.3


def decimate(last_pub_t: float | None, now: float, hz: float) -> float | None:
    """The new phase mark when ``now`` is due for the next ``hz`` publication, else ``None``.

    Phase-accumulating (``+= period``) rather than ``= now``: the loop only looks every ~1 ms,
    so restarting the period at the moment it *noticed* costs a millisecond every cycle and
    turns a 100 Hz stream into ~91 Hz. More than one period behind (a stall) resyncs to ``now``
    rather than firing a burst to catch up.
    """
    period = 1.0 / hz
    if last_pub_t is None:
        return now
    if now - last_pub_t < period - 1e-6:
        return None
    due = last_pub_t + period
    return now if now - due >= period else due


def lowstate_to_dict(sample, ns: str, t_wall: float, mode: str | None = None) -> dict:
    """One LowState sample as a state frame of the ZMQ contract (31 axes, SDK order).

    The IMU block is passed through untouched -- ``quaternion`` is wxyz, the world pose of the
    IMU site (mounted on base_link turned +90 deg about y), and the monitor's
    ``igris_ik.realtime.gravity`` is where that becomes a pelvis tilt. ``imu_state.rpy`` is
    garbage in sim, so it is deliberately not forwarded.
    """
    joints = sample.joint_state
    imu = sample.imu_state
    t_robot = sample.header.sec + sample.header.nanosec * 1e-9
    return {
        "seq": int(sample.header.seq),
        "t_wall": float(t_wall),
        "t_robot": t_robot or None,  # sim publishes a zero header clock
        "ns": ns,
        "q": [float(joints[i].q) for i in range(JOINT_COUNT)],
        "dq": [float(joints[i].dq) for i in range(JOINT_COUNT)],
        "tau": [float(joints[i].tau_est) for i in range(JOINT_COUNT)],
        "mode": mode,
        "imu_quat": [float(value) for value in imu.quaternion],
        "imu_gyro": [float(value) for value in imu.gyroscope],
        "imu_acc": [float(value) for value in imu.accelerometer],
    }


def read_joint_offsets(path, now):
    """Last complete read-only simulator offset record, in unchanged SDK order."""
    try:
        with open(path, "rb") as stream:
            count = stream.seek(0, 2) // (32 * 8)
            if not count:
                return None
            stream.seek((count - 1) * 32 * 8)
            row = struct.unpack("=32d", stream.read(32 * 8))
    except (OSError, struct.error):
        return None
    if not all(math.isfinite(v) for v in row) or not 0 <= now - row[0] < .15:
        return None
    return {"joint_offsets_t_wall": row[0], "joint_offsets": list(row[1:])}


def validate_command(command: dict, last_accepted: dict | None = None,
                     max_step_rad: float = MAX_STEP_RAD, *, kp_ceiling=None) -> dict:
    """Return ``command`` if it is a well-formed command frame, else raise ``ValueError``.

    The last gate before the controller's PD loop, under the module's threat model: one trusted
    publisher that may still send a *wrong* frame. Rejected here (and only counted as malformed):
    a non-finite target, a negative gain, a gain above :data:`GAIN_CEIL_KP`/:data:`GAIN_CEIL_KD`,
    a mode flag that is not 0/1, and -- against ``last_accepted`` -- any joint moving more than
    ``max_step_rad`` in one command. That baseline is the last accepted command of the *live*
    stream: the caller passes ``None`` (and the frame is exempt) both for the first command and
    after a silence longer than the watchdog window, where there is no continuity left to
    protect -- see :meth:`WatchdogPolicy.gate_reference`.

    ``kp_ceiling`` is a trusted caller's 31-joint policy, never a command field.
    """
    if kp_ceiling is None:
        kp_ceiling = GAIN_CEIL_KP
    if len(kp_ceiling) != JOINT_COUNT or not all(math.isfinite(v) and v >= 0 for v in kp_ceiling):
        raise ValueError('kp ceiling must contain 31 finite non-negative values')
    try:
        vectors = [command[name] for name in _VECTORS]
        modes = command["kinematic_modes"]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"command is missing a field: {exc}") from exc
    sizes = [len(vector) for vector in vectors] + [len(modes)]
    if sizes != [JOINT_COUNT] * len(_VECTORS) + [KINEMATIC_MODE_COUNT]:
        raise ValueError(f"command has wrong vector lengths: {sizes}")
    numbers = {}
    for name, vector in zip(_VECTORS, vectors):
        try:
            values = numbers[name] = [float(value) for value in vector]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be numbers: {exc}") from exc
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"{name} has a non-finite value")
        if name in ("kp", "kd"):
            if min(values) < 0.0:
                raise ValueError(f"{name} must be non-negative")
            ceiling = kp_ceiling if name == "kp" else GAIN_CEIL_KD
            for index, (value, limit) in enumerate(zip(values, ceiling)):
                if value > limit + 1e-9:  # the monitor's own slider max lands exactly on it
                    raise ValueError(f"{name}[{index}] {value:.3f} is above the ceiling {limit:.3f}")
    if last_accepted is not None:
        steps = [abs(new - float(old)) for new, old in zip(numbers["q"], last_accepted["q"])]
        if max(steps) > max_step_rad:
            raise ValueError(
                f"q jumps {max(steps):.3f} rad on joint {steps.index(max(steps))}"
                f" (limit {max_step_rad:.3f})"
            )
    try:
        flags = [int(flag) for flag in modes]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"kinematic_modes must be integers: {exc}") from exc
    if any(flag not in (0, 1) for flag in flags):
        raise ValueError(f"kinematic_modes must be 0 or 1: {flags}")
    return command


def dict_to_lowcmd(command: dict, LowCmd, MotorCmd, Header, KinematicMode, seq: int):
    """Build one LowCmd of the given type set from a command frame (1 = PJS)."""
    validate_command(command)
    q, dq, kp, kd = (command[name] for name in _VECTORS)
    motors = [
        MotorCmd(id=i, q=float(q[i]), dq=float(dq[i]), tau=0.0, kp=float(kp[i]), kd=float(kd[i]))
        for i in range(JOINT_COUNT)
    ]
    # by name, not by value: the generated enum numbers its members with auto()
    modes = [KinematicMode.PJS if int(flag) else KinematicMode.MS for flag in command["kinematic_modes"]]
    return LowCmd(Header(seq & 0xFFFFFFFF, 0, 0, FRAME_ID), modes, motors)


class WatchdogPolicy:
    """Keeps the last command alive: a silent monitor must not become a command gap."""

    def __init__(self, watchdog_s: float) -> None:
        self.watchdog_s = float(watchdog_s)
        self.stale = False

    def next_cmd(self, now: float, latest_cmd: dict | None, latest_cmd_t: float) -> dict | None:
        """The command to publish now, or ``None`` while no command has ever arrived."""
        if latest_cmd is None:
            return None
        self.stale = (now - latest_cmd_t) > self.watchdog_s
        return latest_cmd

    def gate_reference(self, now: float, latest_cmd: dict | None, latest_cmd_t: float) -> dict | None:
        """The command the jump gate measures against, or ``None`` when there is no live stream.

        The gate protects a *continuous* stream from a discontinuity in itself. Once the stream
        has been silent longer than the watchdog window there is nothing continuous left to
        protect: the monitor's own ``Arm`` seeds its 31-axis hold from the measured pose in one
        unslewed step, so a ``Disarm`` -> operator ``mode home`` -> ``Arm`` cycle legitimately
        differs from the pre-``mode home`` command by the whole home-vs-arm distance. Measuring
        that against the stale command would reject it -- and, since a rejected frame never
        becomes the new reference, every frame after it too, silently, while the watchdog
        republished the pre-``mode home`` pose at 50 Hz forever.
        """
        if latest_cmd is None or (now - latest_cmd_t) > self.watchdog_s:
            return None
        return latest_cmd


def _state_types(igris_root: str):
    """``(LowState, RobotState|None)`` from the IDL-generated module (sim: 400 Hz verified)."""
    sys.path.insert(0, os.path.join(igris_root, "igris-lerobot"))
    from messages.igris_c_msgs import LowState, RobotState

    return LowState, RobotState


def _ros_cmd_writer(ns: str, igris_root: str):
    """``send(command, seq)`` over the SDK ROS route -- the only one the controller accepts.

    Measured 2026-09-02 in sim_local: both native cyclonedds-python LowCmd types (``simlocal``
    and ``generated``) are rejected by the controller's reader with offered-incompatible-QoS
    policy 24 (TYPE_CONSISTENCY_ENFORCEMENT, i.e. DisallowTypeCoercion vs the XTypes type
    object of the 11.x bindings) -- 0 matched readers, ``LowCmd: 0.000000 Hz``. Publishing
    ``igris_c_sdk/msg/LowCmd`` and letting ``igris_c_bridge`` forward ROS -> native gives
    ``LowCmd: 50.000000 Hz``. Needs the SDK ROS workspace sourced (the launcher does it).
    """
    sys.path.insert(0, os.path.join(igris_root, "sim_local", "tools", "sonic"))
    import rclpy
    from lowcmd_pub import KinematicMode, LowCmdPublisherROS

    rclpy.init()
    publisher = LowCmdPublisherROS(rclpy.create_node("dds_zmq_bridge"), topic=f"{ns}/rt/lowcmd")

    def send(command: dict, seq: int) -> None:  # the ROS message carries one mode for all 5
        mode = KinematicMode.PJS if int(command["kinematic_modes"][0]) else KinematicMode.MS
        publisher.send(command["q"], command["dq"], command["kp"], command["kd"], mode)

    return send


def _cmd_types(kind: str, igris_root: str):
    """``(LowCmd, MotorCmd, Header, KinematicMode)`` of the requested type set."""
    if kind == "simlocal":
        sys.path.insert(0, os.path.join(igris_root, "sim_local", "tools", "sonic"))
        from lowcmd_pub import Header, KinematicMode, LowCmd, MotorCmd
    else:
        sys.path.insert(0, os.path.join(igris_root, "igris-lerobot"))
        from messages.igris_c_msgs import Header, KinematicMode, LowCmd, MotorCmd
    return LowCmd, MotorCmd, Header, KinematicMode


def _interrupt(*_) -> None:
    raise KeyboardInterrupt


def _parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ns", default="igris_c_001", help="DDS namespace (robot: igris_c_IG17)")
    parser.add_argument("--bind-host", default="*", help="ZMQ bind host for both sockets ('*' = all)")
    parser.add_argument("--state-port", type=int, default=5560)
    parser.add_argument("--cmd-port", type=int, default=5561)
    parser.add_argument("--state-hz", type=float, default=100.0)
    parser.add_argument("--cmd-hz", type=float, default=50.0)
    parser.add_argument("--cmd-types", choices=("ros", "simlocal", "generated"), default="ros",
                        help="LowCmd route; only 'ros' is accepted by the controller (see _ros_cmd_writer)")
    parser.add_argument("--watchdog-ms", type=float, default=200.0)
    parser.add_argument("--max-step-rad", type=float, default=MAX_STEP_RAD,
                        help="per-joint jump gate against the last accepted command")
    parser.add_argument("--sim-wrist-kp60", action="store_true",
                        help="simulation experiment: allow wrist Kp up to 60; Kd ceiling unchanged")
    parser.add_argument("--sim-arm-kp400", action="store_true",
                        help="simulation experiment: arm Kp ceiling 400, Kd ceiling 5")
    parser.add_argument("--sim-joint-offsets", default=None, help="read-only simulator backlash record; q/commands remain motor angles")
    parser.add_argument("--cyclonedds-uri", default=None, help="sets CYCLONEDDS_URI before the DDS import")
    parser.add_argument("--igris-root", default="/igris", help="repo igris/ root (container: /igris)")
    return parser.parse_args(argv)


def _configure_sim_gains(args) -> None:
    if args.sim_wrist_kp60:
        if args.ns != "igris_c_001":
            raise ValueError("wrist Kp experiment requires the igris_c_001 simulation namespace")
        for index in (19, 20, 21, 26, 27, 28):
            GAIN_CEIL_KP[index] = 60.0
    if args.sim_arm_kp400:
        if args.ns != "igris_c_001":
            raise ValueError("arm Kp experiment requires the igris_c_001 simulation namespace")
        for index in range(15, 29):
            GAIN_CEIL_KP[index] = 400.0
            GAIN_CEIL_KD[index] = 5.0


def main(argv=None) -> int:
    args = _parse_args(argv)
    if args.sim_joint_offsets and args.ns != "igris_c_001":
        raise ValueError("simulator joint offsets require namespace igris_c_001")
    _configure_sim_gains(args)
    if args.cyclonedds_uri:
        os.environ["CYCLONEDDS_URI"] = args.cyclonedds_uri

    import zmq
    from cyclonedds.core import Policy, Qos
    from cyclonedds.domain import DomainParticipant
    from cyclonedds.pub import DataWriter, Publisher
    from cyclonedds.sub import DataReader, Subscriber
    from cyclonedds.topic import Topic

    LowStateT, RobotStateT = _state_types(args.igris_root)

    qos = Qos(Policy.Reliability.BestEffort, Policy.Durability.Volatile, Policy.History.KeepLast(5))
    participant = DomainParticipant(0)
    subscriber = Subscriber(participant)
    state_reader = DataReader(subscriber, Topic(participant, f"{args.ns}/rt/lowstate", LowStateT, qos=qos), qos=qos)
    mode_reader = DataReader(subscriber, Topic(participant, f"{args.ns}/rt/robotstate", RobotStateT, qos=qos), qos=qos)
    if args.cmd_types == "ros":
        send_cmd = _ros_cmd_writer(args.ns, args.igris_root)
    else:
        cmd_types = _cmd_types(args.cmd_types, args.igris_root)
        writer = DataWriter(Publisher(participant), Topic(participant, f"{args.ns}/rt/lowcmd", cmd_types[0], qos=qos), qos=qos)
        send_cmd = lambda command, seq: writer.write(dict_to_lowcmd(command, *cmd_types, seq))

    context = zmq.Context()
    state_pub = context.socket(zmq.PUB)
    cmd_sub = context.socket(zmq.SUB)
    state_pub.setsockopt(zmq.LINGER, 0)
    state_pub.bind(f"tcp://{args.bind_host}:{args.state_port}")
    cmd_sub.setsockopt(zmq.LINGER, 0)
    cmd_sub.setsockopt(zmq.SUBSCRIBE, b"")
    cmd_sub.bind(f"tcp://{args.bind_host}:{args.cmd_port}")
    print(f"[bridge] ns={args.ns} cmd-types={args.cmd_types}"
          f" state=tcp://{args.bind_host}:{args.state_port}"
          f" cmd=tcp://{args.bind_host}:{args.cmd_port} state-hz={args.state_hz}"
          f" cmd-hz={args.cmd_hz} max-step={args.max_step_rad} rad", flush=True)

    # pkill (the launcher's documented stop) must end the process: rclpy installs its own SIGTERM
    # handler that only shuts the ROS context down, leaving a bridge that publishes state forever
    # and fails every lowcmd write. Ours is installed last, so it wins.
    signal.signal(signal.SIGTERM, _interrupt)

    watchdog = WatchdogPolicy(args.watchdog_ms / 1000.0)
    latest_cmd, latest_cmd_t, mode = None, 0.0, None
    last_state_pub = last_cmd_write = None
    seq = malformed = lowstate_n = pub_n = cmd_n = loop_errors = 0
    last_error = None
    summary_at = time.monotonic() + 5.0
    try:
        while True:
            now = time.monotonic()
            # One DDS take, one ZMQ drain or one JSON dump may raise; none of them is worth
            # ending a session the operator is holding the robot with. Count, carry the last
            # message to the 5 s summary, and go round again. KeyboardInterrupt and SystemExit
            # are BaseExceptions, so Ctrl-C / SIGTERM still stop the bridge.
            try:
                sample = None
                for sample in state_reader.take(N=50):
                    lowstate_n += 1
                for state in mode_reader.take(N=5):
                    mode = state.state.name
                mark = None if sample is None else decimate(last_state_pub, now, args.state_hz)
                if mark is not None:
                    last_state_pub = mark
                    frame = lowstate_to_dict(sample, args.ns, time.time(), mode)
                    offsets = None if not args.sim_joint_offsets else read_joint_offsets(args.sim_joint_offsets, frame["t_wall"])
                    if not args.sim_joint_offsets or offsets is not None:
                        if offsets is not None:
                            frame.update(offsets)
                        state_pub.send_string(json.dumps(frame))
                        pub_n += 1

                while True:
                    try:
                        payload = cmd_sub.recv(zmq.NOBLOCK)
                    except zmq.Again:
                        break
                    try:
                        # a rejected frame does not replace the last accepted one, so the jump
                        # gate always measures against a command the robot actually got -- and
                        # only while that command is still the live stream (gate_reference)
                        latest_cmd = validate_command(
                            json.loads(payload),
                            watchdog.gate_reference(now, latest_cmd, latest_cmd_t),
                            args.max_step_rad,
                        )
                        latest_cmd_t = now
                    except (ValueError, TypeError) as exc:
                        malformed += 1
                        last_error = f"cmd rejected: {exc}"

                mark = decimate(last_cmd_write, now, args.cmd_hz)
                if mark is not None:
                    command = watchdog.next_cmd(now, latest_cmd, latest_cmd_t)
                    if command is not None:
                        last_cmd_write = mark
                        seq += 1
                        try:
                            send_cmd(command, seq)
                            cmd_n += 1
                        except Exception as exc:  # a bad frame must not end the session
                            malformed += 1
                            print(f"[bridge] lowcmd write failed: {exc}", flush=True)
            except Exception as exc:
                loop_errors += 1
                last_error = f"{type(exc).__name__}: {exc}"

            if now >= summary_at:
                age = "never" if latest_cmd is None else f"{now - latest_cmd_t:.2f}s"
                print(f"[bridge] lowstate {lowstate_n / 5.0:.0f} Hz  pub {pub_n / 5.0:.0f} Hz"
                      f"  lowcmd {cmd_n / 5.0:.0f} Hz  cmd age {age}"
                      f"{' STALE' if watchdog.stale else ''}  malformed {malformed}"
                      f"  loop_errors {loop_errors}"
                      f"{'' if last_error is None else '  last ' + last_error}"
                      f"  mode {mode}", flush=True)
                lowstate_n = pub_n = cmd_n = 0
                last_error = None
                summary_at = now + 5.0
            time.sleep(0.001)
    except KeyboardInterrupt:
        print("[bridge] stopping", flush=True)
    finally:
        state_pub.close(0)
        cmd_sub.close(0)
        context.term()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
