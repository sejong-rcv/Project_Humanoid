from __future__ import annotations

import json
import socket
import threading
import time
import unittest

import numpy as np

from igris_ik.constants import ARM_SDK_INDICES
from tests.cuda import CUDA_AVAILABLE

ARM = np.asarray(ARM_SDK_INDICES)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


class _FakeVrStream:
    """PUB one fixed pose frame in the HMD schema, optionally on/off in a duty cycle."""

    def __init__(self, endpoint: str, targets, hz: float = 30.0, duty_s: float | None = None):
        from igris_ik.realtime.zmq_fake_publisher import _entry
        from igris_ik.realtime.zmq_source import EE_FRAME

        self.endpoint = endpoint
        self.hz = hz
        self.duty_s = duty_s
        self.sent = 0
        self._frame = {
            "ee_frame": EE_FRAME,
            "left": _entry(targets.left),
            "right": _entry(targets.right),
            "head": _entry(targets.head),
        }
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="fake-vr", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5.0)

    def _sending(self, elapsed_s: float) -> bool:
        # A self-timing gap: the caller cannot know when the run's loop starts (the solver
        # build takes seconds), so the stream just alternates and the loop meets a gap.
        return self.duty_s is None or (elapsed_s % (2.0 * self.duty_s)) < self.duty_s

    def _loop(self) -> None:
        import zmq

        context = zmq.Context()
        socket_ = context.socket(zmq.PUB)
        socket_.setsockopt(zmq.LINGER, 0)
        socket_.bind(self.endpoint)
        started = time.monotonic()
        sequence = 0
        try:
            while not self._stop.is_set():
                if self._sending(time.monotonic() - started):
                    sequence += 1
                    socket_.send_string(
                        json.dumps(
                            {
                                "seq": sequence,
                                "t_capture": time.time(),
                                "t_capture_monotonic_ns": time.monotonic_ns(),
                                **self._frame,
                            }
                        )
                    )
                    self.sent += 1
                self._stop.wait(1.0 / self.hz)
        finally:
            socket_.close(0)
            context.term()


@unittest.skipUnless(CUDA_AVAILABLE, "CUDA required")
class VrTeleopSimTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from igris_ik import IKConfig, UpperBodyIK

        # only forward kinematics here -- the run builds and warms up its own solver
        cls.ik = UpperBodyIK(IKConfig(neck_mode="fixed", third_keypoint="torso"))

    def _run(self, *, duty_s: float | None, duration_s: float) -> tuple[dict, np.ndarray, np.ndarray]:
        """Start a fake robot and a fake VR stream, teleop for ``duration_s``, and report."""
        from igris_ik.configuration import RobotConfiguration
        from igris_ik.geometry import UpperBodyTargets
        from igris_ik.realtime.robot_io import FakeRobot
        from igris_ik.realtime.vr_teleop_sim import run_vr_teleop_sim

        state_port, cmd_port, vr_port = _free_port(), _free_port(), _free_port()
        robot = FakeRobot(
            state_bind=f"tcp://127.0.0.1:{state_port}",
            cmd_bind=f"tcp://127.0.0.1:{cmd_port}",
            hz=100.0,
            tau_s=0.05,
            mode="ROBOT_STATE_WALK_LOW",   # already standing in the walk mode: no ctl.sh call
        )
        robot.start()
        # the hands 3 cm forward of where the robot actually is, in the pelvis frame the
        # stream speaks; the head keeps the measured orientation, so the waist stays put
        measured = self.ik.forward(RobotConfiguration.from_sdk(robot.snapshot().q))
        targets = UpperBodyTargets(
            left=measured.left.translated([0.03, 0.0, 0.0]),
            right=measured.right.translated([0.03, 0.0, 0.0]),
            head=measured.head,
            torso=measured.torso,
        )
        stream = _FakeVrStream(f"tcp://127.0.0.1:{vr_port}", targets, duty_s=duty_s)
        stream.start()
        before = np.asarray(robot.snapshot().q).copy()
        try:
            summary = run_vr_teleop_sim(
                address="127.0.0.1",
                port=vr_port,
                state_endpoint=f"tcp://127.0.0.1:{state_port}",
                cmd_endpoint=f"tcp://127.0.0.1:{cmd_port}",
                viser_port=_free_port(),
                auto_mode_switch=False,
                bridge_script=None,
                duration_s=duration_s,
                status_every_s=1.0,
            )
        finally:
            stream.stop()
            after = np.asarray(robot.snapshot().q).copy()
            robot.stop()
        return summary, before, after

    def test_a_vr_stream_drives_the_arms_and_ends_in_hold(self) -> None:
        summary, before, after = self._run(duty_s=None, duration_s=3.0)

        self.assertGreaterEqual(summary["vr_frames"], 20, summary)
        self.assertTrue(summary["reached_following"], summary)
        self.assertEqual(summary["dropped_malformed"], 0, summary)
        # the 3 cm hand target actually reached the robot
        self.assertGreater(np.abs(after[ARM] - before[ARM]).max(), 0.01, summary)
        self.assertLess(summary["hand_error_mm_p50"], 15.0, summary)
        # and the run leaves it holding, not disarmed: the bridge keeps republishing
        self.assertEqual(summary["mode"], "ARMED", summary)
        self.assertEqual(summary["holds"], 0, summary)

    def test_a_one_second_stream_gap_holds_and_the_next_frame_follows_again(self) -> None:
        summary, _, _ = self._run(duty_s=1.4, duration_s=7.0)

        self.assertGreaterEqual(summary["holds"], 1, summary)
        self.assertGreaterEqual(summary["resumes"], 1, summary)
        self.assertIn("manual", summary["trips"], summary)
        self.assertTrue(summary["reached_following"], summary)


@unittest.skipUnless(CUDA_AVAILABLE, "CUDA required")
class VrTeleopSimGateTest(unittest.TestCase):
    def test_a_robot_that_is_not_standing_is_refused(self) -> None:
        from igris_ik.realtime.robot_io import FakeRobot
        from igris_ik.realtime.vr_teleop_sim import run_vr_teleop_sim

        state_port, cmd_port = _free_port(), _free_port()
        robot = FakeRobot(
            state_bind=f"tcp://127.0.0.1:{state_port}",
            cmd_bind=f"tcp://127.0.0.1:{cmd_port}",
            mode="ROBOT_STATE_JOINT_HOLD",
        )
        robot.start()
        try:
            with self.assertRaisesRegex(RuntimeError, "JOINT_HOLD"):
                run_vr_teleop_sim(
                    address="127.0.0.1",
                    port=_free_port(),
                    state_endpoint=f"tcp://127.0.0.1:{state_port}",
                    cmd_endpoint=f"tcp://127.0.0.1:{cmd_port}",
                    viser_port=_free_port(),
                    auto_mode_switch=False,
                    bridge_script=None,
                    duration_s=1.0,
                )
        finally:
            robot.stop()


if __name__ == "__main__":
    unittest.main()
