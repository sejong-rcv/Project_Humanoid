"""A scripted arm/waist sequence published in the HMD's ZMQ pose schema -- VR without a VR.

Keyframes are joint poses, not Cartesian ones: they start at the robot's *measured* pose and
only move joints that :mod:`igris_ik.ik` also solves, so every published target is reachable
by construction (the FK of a legal configuration). What goes on the wire is the same
:func:`~igris_ik.realtime.zmq_fake_publisher._payload` the fake GMR publisher sends, so
``igris-vr-teleop-sim`` cannot tell this from the headset.

With ``--start-file`` the wait is a *hold at the measured pose*: every frame republishes the
FK of whatever the robot is doing right now, and the schedule is built from the pose measured
at the trigger. A fixed q0 frame would go stale the moment the controller moves the arms
itself (the WALK_LOW entry does, by ~1 rad).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time

import numpy as np

from igris_ik.configuration import RobotConfiguration
from igris_ik.constants import URDF_JOINT_NAMES
from igris_ik.ik import UpperBodyIK
from igris_ik.realtime.zmq_fake_publisher import _payload

DEFAULT_ENDPOINT = "tcp://*:5557"
STATE_ENDPOINT = "tcp://172.17.0.2:5560"
# the 2026-09-03 "앞으로 나란히" pose: full extension (-1.5) sits on the 8 mm hand-error edge
SHOULDER_PITCH_FORWARD_RAD = -1.45
ELBOW_PITCH_FORWARD_RAD = -0.10
# Measured with ik.forward: waist_yaw = +0.5 rad puts the torso quaternion at -28.65 deg of
# world yaw, i.e. a *positive* SDK waist_yaw turns the robot to its own RIGHT.
WAIST_YAW_RIGHT_DEG = 60.0
KEYFRAME_LABELS = (
    "K1 arms forward",
    "K2 torso right",
    "K3 arms down",
    "K4 arms forward",
    "K5 home",
)
# "box": turn right, reach forward and close the hands on a box, carry it 80 deg to the left,
# set it down at waist height, return. FK-measured 2026-09-07: shoulder_roll -0.35/+0.35 (l/r)
# brings the forward hands from y = +-0.22 to 0, so +-0.16 leaves a ~0.25 m box between them;
# shoulder_pitch -0.7 / elbow -0.4 puts them 0.34 m ahead at pelvis height.
BOX_LABELS = (
    "K1 torso right 50",
    "K2 reach + grasp",
    "K3 carry left to -30",
    "K4 set down",
    "K5 home",
)
BOX_TURN_RIGHT_DEG = 50.0
BOX_TURN_LEFT_DEG = -30.0
BOX_GRASP_ROLL_RAD = 0.16
SHOULDER_PITCH_LOW_RAD = -0.7
ELBOW_PITCH_LOW_RAD = -0.4
SEQUENCES = {"fwd": KEYFRAME_LABELS, "box": BOX_LABELS}


def _index(name: str) -> int:
    return URDF_JOINT_NAMES.index(name)


def keyframes(q0, *, waist_yaw_deg: float = WAIST_YAW_RIGHT_DEG) -> list[np.ndarray]:
    """The five targets after ``q0``, each a full 31-axis SDK vector."""
    home = RobotConfiguration.from_sdk(q0).q_sdk
    arms = home.copy()
    for side in ("l", "r"):
        arms[_index(f"{side}_shoulder_pitch")] = SHOULDER_PITCH_FORWARD_RAD
        arms[_index(f"{side}_elbow_pitch")] = ELBOW_PITCH_FORWARD_RAD
    turned = arms.copy()
    turned[_index("waist_yaw")] = math.radians(float(waist_yaw_deg))
    down = turned.copy()
    for side in ("l", "r"):
        for joint in (f"{side}_shoulder_pitch", f"{side}_elbow_pitch"):
            down[_index(joint)] = home[_index(joint)]
    return [arms, turned, down, turned.copy(), home.copy()]


def keyframes_box(q0) -> list[np.ndarray]:
    """The five ``BOX_LABELS`` targets after ``q0``."""
    home = RobotConfiguration.from_sdk(q0).q_sdk
    turned = home.copy()
    turned[_index("waist_yaw")] = math.radians(BOX_TURN_RIGHT_DEG)
    grasp = turned.copy()
    for side, sign in (("l", -1.0), ("r", 1.0)):
        grasp[_index(f"{side}_shoulder_pitch")] = SHOULDER_PITCH_FORWARD_RAD
        grasp[_index(f"{side}_elbow_pitch")] = ELBOW_PITCH_FORWARD_RAD
        grasp[_index(f"{side}_shoulder_roll")] = sign * BOX_GRASP_ROLL_RAD
    carry = grasp.copy()
    carry[_index("waist_yaw")] = math.radians(BOX_TURN_LEFT_DEG)
    down = carry.copy()
    for side in ("l", "r"):
        down[_index(f"{side}_shoulder_pitch")] = SHOULDER_PITCH_LOW_RAD
        down[_index(f"{side}_elbow_pitch")] = ELBOW_PITCH_LOW_RAD
    return [turned, grasp, carry, down, home.copy()]


def _keyframes(q0, sequence: str, waist_yaw_deg: float) -> list[np.ndarray]:
    if sequence == "box":
        return keyframes_box(q0)
    return keyframes(q0, waist_yaw_deg=waist_yaw_deg)


def schedule(
    q0,
    *,
    waist_yaw_deg: float = WAIST_YAW_RIGHT_DEG,
    hz: float = 30.0,
    transition_s: float = 3.0,
    hold_s: float = 2.0,
    sequence: str = "fwd",
) -> list[tuple[float, np.ndarray]]:
    """Sample ``q0 -> K1 .. K5`` at ``hz``: smoothstep moves, flat holds. Pure numpy."""
    for value, label in ((hz, "hz"), (transition_s, "transition_s")):
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{label} must be finite and positive")
    if not math.isfinite(hold_s) or hold_s < 0.0:
        raise ValueError("hold_s must be finite and non-negative")
    labels = SEQUENCES[sequence]
    poses = [RobotConfiguration.from_sdk(q0).q_sdk, *_keyframes(q0, sequence, waist_yaw_deg)]
    segment_s = transition_s + hold_s
    total_s = segment_s * len(labels)
    samples = []
    for step in range(int(round(total_s * hz)) + 1):
        t = step / hz
        index = min(int(t / segment_s), len(labels) - 1)
        local = t - index * segment_s
        start, goal = poses[index], poses[index + 1]
        if local >= transition_s:
            samples.append((t, goal.copy()))
            continue
        u = local / transition_s
        samples.append((t, start + (3.0 * u * u - 2.0 * u * u * u) * (goal - start)))
    return samples


def boundaries(
    transition_s: float = 3.0, hold_s: float = 2.0, sequence: str = "fwd"
) -> list[tuple[float, str]]:
    """When each keyframe is reached, for the progress log."""
    return [
        (index * (transition_s + hold_s) + transition_s, label)
        for index, label in enumerate(SEQUENCES[sequence])
    ]


def measured_configuration(state_endpoint: str, *, timeout_s: float = 3.0) -> np.ndarray | None:
    """The robot's current 31-axis q, or ``None`` if nothing arrives in ``timeout_s``."""
    from igris_ik.realtime.robot_io import RobotStateSubscriber

    subscriber = RobotStateSubscriber(state_endpoint, recv_timeout_ms=200)
    try:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if subscriber.receive() is not None:
                return np.array(subscriber.last_state.q, dtype=np.float64)
        return None
    finally:
        subscriber.close()


def publish_test_trajectory(
    *,
    endpoint: str = DEFAULT_ENDPOINT,
    state_endpoint: str = STATE_ENDPOINT,
    hz: float = 30.0,
    transition_s: float = 3.0,
    hold_s: float = 2.0,
    waist_yaw_deg: float = WAIST_YAW_RIGHT_DEG,
    start_file: Path | str | None = None,
    tail_s: float = 3.0,
    ik: UpperBodyIK | None = None,
    sequence_name: str = "fwd",
) -> int:
    """Play the sequence once on a PUB socket and return the message count."""
    import zmq

    from igris_ik.realtime.robot_io import RobotStateSubscriber

    solver = UpperBodyIK() if ik is None else ik
    q0 = measured_configuration(state_endpoint)
    if q0 is None:
        print(
            f"WARNING: no robot state on {state_endpoint} -- 기본 자세에서 시작한다",
            flush=True,
        )
        q0 = solver.default_configuration().q_sdk
    solver.warmup(q0)

    def build(q):
        """The schedule and its precomputed FK frames -- the publish loop never waits on the GPU."""
        samples = schedule(
            q,
            waist_yaw_deg=waist_yaw_deg,
            hz=hz,
            transition_s=transition_s,
            hold_s=hold_s,
            sequence=sequence_name,
        )
        print(f"computing {len(samples)} frames ...", flush=True)
        frames = [solver.forward(RobotConfiguration.from_sdk(pose)) for _, pose in samples]
        reach = solver.forward(
            RobotConfiguration.from_sdk(_keyframes(q, sequence_name, waist_yaw_deg)[0])
        )
        for label, poses in (("q0", frames[0]), ("K1", reach)):
            print(
                f"{label} hands: left {np.round(poses.left.position, 3).tolist()}"
                f" right {np.round(poses.right.position, 3).tolist()}",
                flush=True,
            )
        return samples, frames

    marks = boundaries(transition_s, hold_s, sequence_name)

    context = zmq.Context()
    socket = context.socket(zmq.PUB)
    socket.setsockopt(zmq.LINGER, 0)
    socket.bind(endpoint)
    period_s = 1.0 / hz
    sequence = 0
    next_at = time.monotonic()

    def send(frame) -> None:
        nonlocal sequence, next_at
        sequence += 1
        socket.send_string(json.dumps(_payload(sequence, frame, include_hmd=True)))
        next_at += period_s
        delay = next_at - time.monotonic()
        if delay > 0.0:
            time.sleep(delay)

    try:
        gate = None if start_file is None else Path(start_file).expanduser()
        if gate is None:
            samples, frames = build(q0)
            for _ in range(int(hz)):   # a 1 s lead so the subscriber's SUB filter is up
                send(frames[0])
        else:
            # Hold at the *measured* pose while waiting: the teleop's IK target follows the
            # robot, so the trigger starts from wherever it is instead of a stale q0.
            print(f"waiting for start file {gate} -- 측정 자세를 그대로 홀드한다 ...", flush=True)
            states = RobotStateSubscriber(state_endpoint, recv_timeout_ms=20)
            try:
                while not gate.exists():
                    if states.receive() is not None:
                        q0 = np.array(states.last_state.q, dtype=np.float64)
                    send(solver.forward(RobotConfiguration.from_sdk(q0)))
            finally:
                states.close()
            samples, frames = build(q0)
        next_at = time.monotonic()   # the FK above is seconds of GPU: do not spend it as catch-up
        print(f"playing {len(frames)} frames ({samples[-1][0]:.1f} s)", flush=True)
        for (t, _), frame in zip(samples, frames, strict=True):
            while marks and t >= marks[0][0]:
                print(f"t={marks[0][0]:.1f} s  {marks[0][1]}", flush=True)
                marks.pop(0)
            send(frame)
        for _ in range(int(tail_s * hz)):
            send(frames[-1])
    except KeyboardInterrupt:
        pass
    finally:
        socket.close(0)
        context.term()
    return sequence
