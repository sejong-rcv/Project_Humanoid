from __future__ import annotations

import json
import math
from pathlib import Path
import socket
import tempfile
import threading
import time
import unittest

import numpy as np

from igris_ik.constants import URDF_JOINT_NAMES
from igris_ik.realtime.zmq_test_trajectory import (
    ELBOW_PITCH_FORWARD_RAD,
    KEYFRAME_LABELS,
    SHOULDER_PITCH_FORWARD_RAD,
    WAIST_YAW_RIGHT_DEG,
    keyframes,
    schedule,
)
from tests.cuda import CUDA_AVAILABLE

HZ = 30.0
TRANSITION_S = 3.0
HOLD_S = 2.0
SHOULDERS = [URDF_JOINT_NAMES.index(f"{side}_shoulder_pitch") for side in "lr"]
ELBOWS = [URDF_JOINT_NAMES.index(f"{side}_elbow_pitch") for side in "lr"]
WAIST_YAW = URDF_JOINT_NAMES.index("waist_yaw")


def _q0() -> np.ndarray:
    # a q0 that is nowhere near the keyframes, so "everything else = q0" is testable
    return np.linspace(0.05, 0.35, 31)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def _yaw_deg(wxyz) -> float:
    w, x, y, z = wxyz
    return math.degrees(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


class KeyframeTest(unittest.TestCase):
    def test_only_the_named_joints_move(self):
        q0 = _q0()
        arms, turned, down, again, home = keyframes(q0)
        moved = set(SHOULDERS) | set(ELBOWS)
        for index in range(31):
            if index not in moved:
                self.assertEqual(arms[index], q0[index])
        for index in SHOULDERS:
            self.assertAlmostEqual(arms[index], SHOULDER_PITCH_FORWARD_RAD)
        for index in ELBOWS:
            self.assertAlmostEqual(arms[index], ELBOW_PITCH_FORWARD_RAD)
        self.assertAlmostEqual(turned[WAIST_YAW], math.radians(WAIST_YAW_RIGHT_DEG))
        # K3 keeps the turn and puts the arms back where q0 had them
        self.assertAlmostEqual(down[WAIST_YAW], turned[WAIST_YAW])
        for index in SHOULDERS + ELBOWS:
            self.assertAlmostEqual(down[index], q0[index])
        np.testing.assert_allclose(again, turned)
        np.testing.assert_allclose(home, q0)


class ScheduleTest(unittest.TestCase):
    def setUp(self):
        self.q0 = _q0()
        self.samples = schedule(self.q0, hz=HZ, transition_s=TRANSITION_S, hold_s=HOLD_S)
        self.targets = keyframes(self.q0)

    def test_transitions_end_on_the_keyframes(self):
        for index, target in enumerate(self.targets):
            step = int(round((index * (TRANSITION_S + HOLD_S) + TRANSITION_S) * HZ))
            t, q = self.samples[step]
            self.assertAlmostEqual(t, index * (TRANSITION_S + HOLD_S) + TRANSITION_S)
            np.testing.assert_allclose(q, target, atol=1e-12)

    def test_holds_are_flat(self):
        segment = int(round((TRANSITION_S + HOLD_S) * HZ))
        for index, target in enumerate(self.targets):
            first = index * segment + int(round(TRANSITION_S * HZ))
            for _, q in self.samples[first : index * segment + segment + 1]:
                np.testing.assert_allclose(q, target, atol=1e-12)

    def test_starts_and_ends_at_q0(self):
        np.testing.assert_allclose(self.samples[0][1], self.q0)
        np.testing.assert_allclose(self.samples[-1][1], self.q0, atol=1e-12)
        self.assertAlmostEqual(
            self.samples[-1][0], len(KEYFRAME_LABELS) * (TRANSITION_S + HOLD_S)
        )

    def test_smoothstep_is_monotone_within_a_transition(self):
        # shoulder pitch falls q0 -> -1.45 over the first move and never backtracks
        column = [q[SHOULDERS[0]] for _, q in self.samples[: int(TRANSITION_S * HZ) + 1]]
        self.assertTrue(all(b <= a for a, b in zip(column, column[1:])))
        self.assertGreater(column[0] - column[-1], 1.0)


@unittest.skipUnless(CUDA_AVAILABLE, "cuRobo IK needs CUDA")
class ForwardKinematicsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from igris_ik.ik import UpperBodyIK

        cls.ik = UpperBodyIK()
        cls.q0 = cls.ik.default_configuration().q_sdk

    def forward(self, q):
        from igris_ik.configuration import RobotConfiguration

        return self.ik.forward(RobotConfiguration.from_sdk(q))

    def test_k1_puts_the_hands_out_front_and_up(self):
        home = self.forward(self.q0)
        k1 = self.forward(keyframes(self.q0)[0])
        for reached, rest in ((k1.left, home.left), (k1.right, home.right)):
            self.assertGreater(reached.position[0], 0.25)
            self.assertGreater(reached.position[2], rest.position[2])

    def test_k2_turns_the_torso_to_the_robots_right(self):
        # robot-right is a *negative* world yaw about z; the SDK waist_yaw sign is inverted
        yaw = _yaw_deg(self.forward(keyframes(self.q0)[1]).torso.wxyz)
        self.assertAlmostEqual(yaw, -WAIST_YAW_RIGHT_DEG, delta=3.0)
        left = self.forward(keyframes(self.q0)[1]).left.position
        right = self.forward(keyframes(self.q0)[1]).right.position
        # turning right swings the left hand forward of the right one
        self.assertGreater(left[0], right[0])


@unittest.skipUnless(CUDA_AVAILABLE, "cuRobo IK needs CUDA")
class StartFileWaitTest(unittest.TestCase):
    """The wait must hold at the *measured* pose, not at the q0 read when it started."""

    def test_the_wait_follows_the_robot_and_the_schedule_starts_there(self):
        import zmq

        from igris_ik.configuration import RobotConfiguration
        from igris_ik.ik import UpperBodyIK
        from igris_ik.realtime.robot_io import FakeRobot
        from igris_ik.realtime.zmq_test_trajectory import publish_test_trajectory

        solver = UpperBodyIK()
        state_endpoint = f"tcp://127.0.0.1:{_free_port()}"
        endpoint = f"tcp://127.0.0.1:{_free_port()}"
        robot = FakeRobot(
            state_bind=state_endpoint, cmd_bind=f"tcp://127.0.0.1:{_free_port()}", hz=100.0
        )
        robot.start()
        gate = Path(tempfile.mkdtemp()) / "go"
        context = zmq.Context()
        subscriber = context.socket(zmq.SUB)
        subscriber.setsockopt(zmq.RCVTIMEO, 500)
        subscriber.setsockopt(zmq.SUBSCRIBE, b"")
        subscriber.connect(endpoint)
        hands = []
        stop = threading.Event()

        def collect():
            while not stop.is_set():
                try:
                    hands.append(json.loads(subscriber.recv_string())["left"]["pos"])
                except zmq.Again:
                    continue
                except zmq.ZMQError:
                    return

        def publish():
            publish_test_trajectory(
                endpoint=endpoint,
                state_endpoint=state_endpoint,
                hz=30.0,
                transition_s=0.2,
                hold_s=0.0,
                start_file=gate,
                tail_s=0.0,
                ik=solver,
            )

        reader = threading.Thread(target=collect, name="collect", daemon=True)
        reader.start()
        publisher = threading.Thread(target=publish, name="publish", daemon=True)
        publisher.start()
        try:
            self._await(lambda: len(hands) >= 5, "no frames while waiting for the start file")
            held = np.asarray(hands[-1])
            # the controller moves the arms mid-wait; the published target must move with it
            robot.jump(SHOULDERS, -0.4)
            self._await(
                lambda: np.abs(np.asarray(hands[-1]) - held).max() > 0.02,
                "the wait kept publishing the stale q0 hand pose",
            )
            entry = np.array(robot.snapshot().q, dtype=np.float64)
            gate.touch()
            publisher.join(timeout=60.0)
            self.assertFalse(publisher.is_alive(), "the publisher did not finish")
        finally:
            stop.set()
            reader.join(timeout=5.0)
            subscriber.close(0)
            context.term()
            robot.stop()
        # K5 is q0, so the last played frame proves which pose the schedule was built from
        expected = solver.forward(RobotConfiguration.from_sdk(entry)).left.position
        np.testing.assert_allclose(np.asarray(hands[-1]), expected, atol=2e-3)

    def _await(self, ready, message: str, timeout_s: float = 30.0) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if ready():
                return
            time.sleep(0.02)
        self.fail(message)


if __name__ == "__main__":
    unittest.main()
