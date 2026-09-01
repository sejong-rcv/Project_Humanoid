from __future__ import annotations

import os
import subprocess
import sys
import unittest

import numpy as np


class GuiContractTest(unittest.TestCase):
    def test_gui_module_exposes_standalone_viewer(self) -> None:
        from igris_pyroki.gui import (
            BimanualIKViewer,
            RealtimeBenchmarkViewer,
            VRNeutralViewer,
        )

        self.assertTrue(callable(BimanualIKViewer))
        self.assertTrue(callable(RealtimeBenchmarkViewer))
        self.assertTrue(callable(VRNeutralViewer))

    def test_realtime_viewer_updates_reference_ghost_targets_and_diagnostics(self) -> None:
        from igris_pyroki import GmrTrajectory, RealtimeUpperBodyIK
        from igris_pyroki.gui import RealtimeBenchmarkViewer
        from igris_pyroki.realtime.types import TrackerSample
        from igris_pyroki.result import UpperBodyDiagnostics, UpperBodyIKResult

        ik = RealtimeUpperBodyIK()
        q0 = ik.default_configuration()
        trajectory = GmrTrajectory(
            fps=1.0,
            root_pos=np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
            root_rot=np.tile([1.0, 0.0, 0.0, 0.0], (2, 1)),
            dof_pos=np.tile(q0.q_sdk, (2, 1)),
        )
        sample = TrackerSample(1, 1.0, 0.5, ik.forward(q0), q0)
        result = UpperBodyIKResult(
            q0,
            True,
            True,
            (),
            UpperBodyDiagnostics(0.012, 0.001, 0.002, 0.003, 0.004, 0.005, 0.006, 0.01),
        )
        viewer = RealtimeBenchmarkViewer(ik, trajectory, port=0, deadline_ms=16.67)
        try:
            viewer.update(sample, result)
            np.testing.assert_allclose(viewer.root.position, [0.5, 0.0, 0.0])
            self.assertEqual(viewer.status.value, "SOLVED")
            self.assertIn("solve=12.0 ms", viewer.diagnostics.value)
            self.assertIn("sequence=1", viewer.stream.value)
        finally:
            viewer.close()

    def test_realtime_benchmark_cli_exposes_viser_options(self) -> None:
        environment = os.environ.copy()
        environment["PYTHONPATH"] = "src"
        code = "from igris_pyroki.cli import vr_realtime_benchmark; vr_realtime_benchmark()"
        completed = subprocess.run(
            [sys.executable, "-c", code, "--help"],
            check=False,
            capture_output=True,
            text=True,
            env=environment,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("--viser", completed.stdout)
        self.assertIn("--port", completed.stdout)

    def test_real_robot_cli_help_is_sdk_independent_and_safety_explicit(self) -> None:
        environment = os.environ.copy()
        environment["PYTHONPATH"] = "src"
        code = "from igris_pyroki.cli import real_robot_viser; real_robot_viser()"
        completed = subprocess.run(
            [sys.executable, "-c", code, "--help"],
            check=False,
            capture_output=True,
            text=True,
            env=environment,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        for option in (
            "--domain-id",
            "--namespace",
            "--imu-mount-rpy-deg",
            "--enable-lowcmd",
            "--lowstate-timeout-s",
            "--stream-echo-timeout-s",
            "--source-quiet-period-s",
            "--publisher-warmup-s",
            "--arm-velocity-limit-rad-s",
            "--capture-position-tolerance-rad",
            "--max-deadline-miss-delta",
            "--deadline-miss-window-s",
            "--trajectory-rate-hz",
            "--arm-acceleration-limit-rad-s2",
            "--plan-position-residual-m",
            "--plan-orientation-residual-rad",
            "--return-tolerance-rad",
            "--experiment-log-dir",
        ):
            self.assertIn(option, completed.stdout)
        self.assertIn("monitor-only", completed.stdout)
        self.assertIn("default: 100", completed.stdout)
        self.assertNotIn("--imu-topic", completed.stdout)
        self.assertIn("LowState IMU", completed.stdout)
        self.assertRegex(
            completed.stdout,
            r"default: \(0\.0,\s+90\.0, 0\.0\)",
        )

    def test_real_robot_preflight_help_is_explicitly_read_only(self) -> None:
        environment = os.environ.copy()
        environment["PYTHONPATH"] = "src"
        code = "from igris_pyroki.cli import real_robot_preflight; real_robot_preflight()"
        completed = subprocess.run(
            [sys.executable, "-c", code, "--help"],
            check=False,
            capture_output=True,
            text=True,
            env=environment,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("read-only", completed.stdout.lower())
        self.assertIn("--duration-s", completed.stdout)
        self.assertIn("--domain-id", completed.stdout)
        self.assertIn("--namespace", completed.stdout)
        self.assertIn("--allow-static-sequence", completed.stdout)
        self.assertNotIn("--enable-lowcmd", completed.stdout)

    def test_command_enabled_cli_rejects_unvalidated_publish_rate_before_sdk_import(self) -> None:
        environment = os.environ.copy()
        environment["PYTHONPATH"] = "src"
        code = "from igris_pyroki.cli import real_robot_viser; real_robot_viser()"
        completed = subprocess.run(
            [sys.executable, "-c", code, "--enable-lowcmd", "--rate-hz", "250"],
            check=False,
            capture_output=True,
            text=True,
            env=environment,
        )
        self.assertEqual(completed.returncode, 2)
        self.assertIn("deferred until sensor integration", completed.stderr)

    def test_core_import_does_not_import_gui_module(self) -> None:
        environment = os.environ.copy()
        environment["PYTHONPATH"] = "src"
        code = (
            "import sys, igris_pyroki; "
            "assert 'igris_pyroki.gui.viser_app' not in sys.modules; "
            "assert 'viser' not in sys.modules"
        )
        subprocess.run([sys.executable, "-c", code], check=True, env=environment)

    def test_viewer_solves_default_targets_and_closes(self) -> None:
        from igris_pyroki import BimanualIK
        from igris_pyroki.gui import BimanualIKViewer

        ik = BimanualIK()
        viewer = BimanualIKViewer(ik, ik.default_configuration(), port=0)
        try:
            result = viewer.solve_once()
            self.assertTrue(result.success, result.reasons)
        finally:
            viewer.close()

    def test_waist_assisted_viewer_solves_and_reports_assistance(self) -> None:
        import igris_pyroki.gui as gui
        from igris_pyroki import WaistAssistedBimanualIK

        viewer_type = getattr(gui, "WaistAssistedIKViewer", None)
        self.assertIsNotNone(
            viewer_type, "WaistAssistedIKViewer must be publicly exported"
        )
        ik = WaistAssistedBimanualIK()
        viewer = viewer_type(ik, ik.default_configuration(), port=0)
        try:
            result = viewer.solve_once()
            self.assertTrue(result.success, result.reasons)
            self.assertIn("reach=", viewer.diagnostics.value)
            self.assertIn("pitch assist=", viewer.diagnostics.value)
            self.assertIn("waist yaw=", viewer.diagnostics.value)
            self.assertIn("waist pitch=", viewer.diagnostics.value)
            self.assertIn("palm weight=", viewer.diagnostics.value)
            self.assertIn("palm normal angle=", viewer.diagnostics.value)
            self.assertIn("finger alignment=", viewer.diagnostics.value)
            self.assertIn("hand separation=", viewer.diagnostics.value)
        finally:
            viewer.close()

    def test_waist_assisted_viewer_ramps_palm_facing_weight(self) -> None:
        from igris_pyroki import WaistAssistedBimanualIK
        from igris_pyroki.gui import WaistAssistedIKViewer

        ik = WaistAssistedBimanualIK()
        viewer = WaistAssistedIKViewer(
            ik, ik.default_configuration(), port=0, palm_ramp_s=0.50
        )
        try:
            self.assertTrue(viewer.palm_facing.value)
            self.assertEqual(viewer.palm_facing_weight, 1.0)

            viewer.set_palm_facing(False)
            viewer.tick(dt_s=0.25)
            self.assertAlmostEqual(viewer.palm_facing_weight, 0.5)

            viewer.tick(dt_s=0.25)
            self.assertAlmostEqual(viewer.palm_facing_weight, 0.0)

            viewer.set_palm_facing(True)
            viewer.tick(dt_s=0.50)
            self.assertAlmostEqual(viewer.palm_facing_weight, 1.0)
            self.assertIn("palm weight=1.000", viewer.diagnostics.value)
        finally:
            viewer.close()

    def test_waist_assisted_viewer_does_not_hard_block_fixed_waist_bounds(self) -> None:
        from igris_pyroki import Pose, WaistAssistedBimanualIK
        from igris_pyroki.gui import WaistAssistedIKViewer

        ik = WaistAssistedBimanualIK()
        viewer = WaistAssistedIKViewer(ik, ik.default_configuration(), port=0)
        try:
            viewer.left.position = np.asarray(viewer.left.position) + [0.0, -0.35, 0.0]
            workspace = ik.workspace.check(
                Pose(viewer.left.position, viewer.left.wxyz),
                Pose(viewer.right.position, viewer.right.wxyz),
            )
            result = viewer.solve_once()

            self.assertFalse(workspace.accepted)
            self.assertNotEqual(viewer.status.value, "WORKSPACE_BLOCKED")
            self.assertIn("fixed-waist workspace=advisory", viewer.diagnostics.value)
        finally:
            viewer.close()

    def test_waist_assisted_cli_help_is_dds_free(self) -> None:
        environment = os.environ.copy()
        environment["PYTHONPATH"] = "src"
        code = "from igris_pyroki.cli import waist_assisted_viser; waist_assisted_viser()"
        completed = subprocess.run(
            [sys.executable, "-c", code, "--help"],
            check=False,
            capture_output=True,
            text=True,
            env=environment,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("--port", completed.stdout)
        self.assertIn("--no-browser", completed.stdout)
        self.assertIn("DDS-free", completed.stdout)
        self.assertNotIn("--domain-id", completed.stdout)
        self.assertNotIn("--enable-lowcmd", completed.stdout)


if __name__ == "__main__":
    unittest.main()
