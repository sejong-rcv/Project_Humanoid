"""Replay a GMR recording as the HMD's ZMQ pose stream, for testing without the headset.

Frame FK gives both hand poses (and optionally the head), which are published in exactly the
schema :mod:`igris_ik.realtime.zmq_source` parses, so the whole path can run on one machine.
"""

from __future__ import annotations

import json
import math
import threading
import time

from igris_ik.geometry import Pose, UpperBodyTargets
from igris_ik.gmr import GmrTrajectory
from igris_ik.ik import UpperBodyIK
from igris_ik.realtime.zmq_source import EE_FRAME

DEFAULT_ENDPOINT = "tcp://*:5557"


def _entry(pose: Pose) -> dict:
    w, x, y, z = (float(value) for value in pose.wxyz)
    return {
        "pos": [float(value) for value in pose.position],
        "quat": [x, y, z, w],
    }


def _payload(
    sequence: int, frame: UpperBodyTargets, hand_mapping: str, include_hmd: bool
) -> dict:
    left, right = (
        (frame.left, frame.right) if hand_mapping == "json" else (frame.right, frame.left)
    )
    message = {
        "seq": sequence,
        "t_capture": time.time(),
        "t_capture_monotonic_ns": time.monotonic_ns(),
        "ee_frame": EE_FRAME,
        "left": _entry(left),
        "right": _entry(right),
    }
    if include_hmd:
        message["head"] = _entry(frame.head)
    return message


def publish_gmr_stream(
    trajectory: GmrTrajectory,
    *,
    endpoint: str = DEFAULT_ENDPOINT,
    hz: float = 30.0,
    hand_mapping: str = "json",
    include_hmd: bool = False,
    loop: bool = False,
    frames: int | None = None,
    ik: UpperBodyIK | None = None,
    stop: threading.Event | None = None,
) -> int:
    """Publish the trajectory's FK hand poses at ``hz`` and return the message count.

    ``hand_mapping="swap"`` reproduces the headset's crossed sides: the JSON ``left`` entry
    carries the robot's *right* hand, which a subscriber with ``hand_mapping="swap"`` undoes.
    """
    import zmq

    if not isinstance(trajectory, GmrTrajectory):
        raise ValueError("trajectory must be a GmrTrajectory")
    if hand_mapping not in ("json", "swap"):
        raise ValueError("hand_mapping must be 'json' or 'swap'")
    rate = float(hz)
    if not math.isfinite(rate) or rate <= 0.0:
        raise ValueError("hz must be finite and positive")
    count = trajectory.frame_count if frames is None else min(int(frames), trajectory.frame_count)
    if count <= 0:
        raise ValueError("frames must be a positive integer")
    solver = UpperBodyIK() if ik is None else ik
    # Precomputed so the publish loop never waits on the GPU (or on the solver lock when it
    # shares an UpperBodyIK with a tracker running in the same process).
    poses = [solver.forward(trajectory.configuration(index)) for index in range(count)]
    context = zmq.Context()
    socket = context.socket(zmq.PUB)
    socket.setsockopt(zmq.LINGER, 0)
    socket.bind(endpoint)
    period_s = 1.0 / rate
    sequence = 0
    next_at = time.monotonic()
    running = True
    try:
        while running:
            for frame in poses:
                if stop is not None and stop.is_set():
                    running = False
                    break
                sequence += 1
                socket.send_string(
                    json.dumps(_payload(sequence, frame, hand_mapping, include_hmd))
                )
                next_at += period_s
                delay = next_at - time.monotonic()
                if delay > 0.0:
                    time.sleep(delay)
            if not loop:
                running = False
    except KeyboardInterrupt:
        pass
    finally:
        socket.close(0)
        context.term()
    return sequence
