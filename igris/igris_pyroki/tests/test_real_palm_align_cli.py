from __future__ import annotations

from contextlib import redirect_stdout
import io
import sys
import unittest
from unittest import mock


class FakeTransport:
    instances = []

    def __init__(self, *args, **kwargs) -> None:
        self.publisher_constructed = False
        self.closed = False
        type(self).instances.append(self)

    def start(self, on_lowcmd, on_lowstate) -> None:
        return None

    def start_stream(self, *args, **kwargs) -> None:
        self.publisher_constructed = True
        raise AssertionError("read-only CLI must not start a publisher")

    def close(self) -> None:
        self.closed = True


class FakeViewer:
    instances = []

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
        self.monitor.close()

    @property
    def monitor(self):
        return self._monitor

    @monitor.setter
    def monitor(self, value) -> None:
        self._monitor = value


class RealPalmAlignCliTest(unittest.TestCase):
    def test_help_is_available_without_loading_the_native_sdk(self) -> None:
        from igris_pyroki import cli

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
        self.assertIn("--collision-model", output.getvalue())
        self.assertIn("--collision-output", output.getvalue())
        self.assertIn("--approach-precompute-max-percent", output.getvalue())
        self.assertIn("--approach-planning-deadline-s", output.getvalue())
        self.assertIn("--approach-backend", output.getvalue())
        self.assertIn("--detour-candidates", output.getvalue())
        self.assertNotIn("igris_c_sdk", sys.modules)

    def test_collision_editor_help_uses_its_own_default_port(self) -> None:
        from igris_pyroki import cli

        output = io.StringIO()
        with (
            mock.patch.object(sys, "argv", ["igris-collision-editor-viser", "--help"]),
            redirect_stdout(output),
            self.assertRaises(SystemExit) as exited,
        ):
            cli.real_collision_editor_viser()

        self.assertEqual(exited.exception.code, 0)
        self.assertIn("8092", output.getvalue())
        self.assertNotIn("igris_c_sdk", sys.modules)

    def test_runtime_remains_publisher_free(self) -> None:
        from igris_pyroki import cli
        from igris_pyroki import gui
        from igris_pyroki.robot import sdk_transport

        class Viewer(FakeViewer):
            def __init__(
                self, ground_ik, facing_ik, approach_ik, monitor, **kwargs
            ) -> None:
                super().__init__()
                self.monitor = monitor
                self.kwargs = kwargs

        FakeTransport.instances.clear()
        Viewer.instances.clear()
        argv = ["igris-real-palm-align-viser", "--no-browser"]
        with (
            mock.patch.object(sys, "argv", argv),
            mock.patch.object(sdk_transport, "IgrisSdkTransport", FakeTransport),
            mock.patch.object(gui, "RealPalmAlignmentViewer", Viewer),
            mock.patch.object(cli.time, "sleep", side_effect=KeyboardInterrupt),
        ):
            cli.real_palm_align_viser()

        self.assertEqual(len(FakeTransport.instances), 1)
        self.assertFalse(FakeTransport.instances[0].publisher_constructed)
        self.assertTrue(FakeTransport.instances[0].closed)
        self.assertEqual(Viewer.instances[0].tick_count, 1)
        self.assertEqual(Viewer.instances[0].close_count, 1)
        self.assertTrue(Viewer.instances[0].kwargs["enable_background_planning"])
        self.assertEqual(
            Viewer.instances[0].kwargs["approach_precompute_lookahead_ratio"],
            0.20,
        )
        self.assertEqual(
            Viewer.instances[0].kwargs["approach_planning_deadline_s"],
            2.0,
        )
        self.assertEqual(Viewer.instances[0].kwargs["view_mode"], "alignment")
        self.assertEqual(Viewer.instances[0].kwargs["approach_backend"], "cpu")
        self.assertEqual(Viewer.instances[0].kwargs["detour_candidate_count"], 16)

    def test_collision_editor_runtime_uses_separate_read_only_view(self) -> None:
        from igris_pyroki import cli
        from igris_pyroki import gui
        from igris_pyroki.robot import sdk_transport

        class Viewer(FakeViewer):
            def __init__(
                self, ground_ik, facing_ik, approach_ik, monitor, **kwargs
            ) -> None:
                super().__init__()
                self.monitor = monitor
                self.kwargs = kwargs

        FakeTransport.instances.clear()
        Viewer.instances.clear()
        argv = ["igris-collision-editor-viser", "--no-browser"]
        with (
            mock.patch.object(sys, "argv", argv),
            mock.patch.object(sdk_transport, "IgrisSdkTransport", FakeTransport),
            mock.patch.object(gui, "RealPalmAlignmentViewer", Viewer),
            mock.patch.object(cli.time, "sleep", side_effect=KeyboardInterrupt),
        ):
            cli.real_collision_editor_viser()

        self.assertEqual(len(FakeTransport.instances), 1)
        self.assertFalse(FakeTransport.instances[0].publisher_constructed)
        self.assertEqual(Viewer.instances[0].kwargs["view_mode"], "collision_editor")
        self.assertFalse(Viewer.instances[0].kwargs["enable_background_planning"])
        self.assertEqual(Viewer.instances[0].kwargs["port"], 8092)


if __name__ == "__main__":
    unittest.main()
