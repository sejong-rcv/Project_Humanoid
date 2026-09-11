from __future__ import annotations

from contextlib import redirect_stdout
import io
import sys
import unittest
from unittest import mock

from tests.cuda import CUDA_AVAILABLE


class FakeSubscriber:
    instances: list["FakeSubscriber"] = []

    def __init__(self, endpoint, **kwargs) -> None:
        self.endpoint = endpoint
        self.last_state = None
        self.closed = False
        type(self).instances.append(self)

    def receive(self):
        return None

    def age_s(self) -> float:
        return 0.0

    def close(self) -> None:
        self.closed = True


class FakeViewer:
    instances: list["FakeViewer"] = []

    def __init__(self, *args, **kwargs) -> None:
        self.url = "http://localhost:12345"
        self.close_requested = False
        self.tick_count = 0
        self.close_count = 0
        type(self).instances.append(self)

    def tick(self) -> None:
        self.tick_count += 1

    def close(self) -> None:
        self.close_count += 1
        self.state_source.close()


class RealPalmAlignCliTest(unittest.TestCase):
    def test_help_is_available_without_loading_a_robot_transport(self) -> None:
        from igris_ik import cli

        output = io.StringIO()
        with (
            mock.patch.object(sys, "argv", ["igris-real-palm-align-viser", "--help"]),
            redirect_stdout(output),
            self.assertRaises(SystemExit) as exited,
        ):
            cli.real_palm_align_viser()

        self.assertEqual(exited.exception.code, 0)
        self.assertIn("read-only", output.getvalue())
        self.assertIn("--minimum-palm-gap-m", output.getvalue())
        self.assertIn("--state", output.getvalue())
        self.assertNotIn("--domain-id", output.getvalue())
        self.assertNotIn("cyclonedds", sys.modules)

    @unittest.skipUnless(CUDA_AVAILABLE, "CUDA required")
    def test_runtime_subscribes_to_the_bridge_state_stream_only(self) -> None:
        from igris_ik import cli
        from igris_ik import gui
        from igris_ik.realtime import robot_io

        class Viewer(FakeViewer):
            def __init__(
                self, ground_ik, facing_ik, approach_ik, state_source, **kwargs
            ) -> None:
                super().__init__()
                self.state_source = state_source

        FakeSubscriber.instances.clear()
        Viewer.instances.clear()
        argv = ["igris-real-palm-align-viser", "--no-browser"]
        with (
            mock.patch.object(sys, "argv", argv),
            mock.patch.object(robot_io, "RobotStateSubscriber", FakeSubscriber),
            mock.patch.object(gui, "RealPalmAlignmentViewer", Viewer),
            mock.patch.object(cli.time, "sleep", side_effect=KeyboardInterrupt),
        ):
            cli.real_palm_align_viser()

        self.assertEqual(len(FakeSubscriber.instances), 1)
        self.assertEqual(
            FakeSubscriber.instances[0].endpoint, "tcp://172.17.0.2:5560"
        )
        self.assertTrue(FakeSubscriber.instances[0].closed)
        self.assertEqual(Viewer.instances[0].tick_count, 1)
        self.assertEqual(Viewer.instances[0].close_count, 1)


if __name__ == "__main__":
    unittest.main()
