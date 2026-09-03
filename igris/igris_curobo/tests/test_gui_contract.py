from __future__ import annotations

import os
import subprocess
import sys
import unittest

import numpy as np

from tests.cuda import CUDA_AVAILABLE


class GuiContractTest(unittest.TestCase):
    def test_gui_module_exposes_standalone_viewer(self) -> None:
        from igris_ik.gui import BimanualIKViewer, RealtimeBenchmarkViewer

        self.assertTrue(callable(BimanualIKViewer))
        self.assertTrue(callable(RealtimeBenchmarkViewer))

    @unittest.skipUnless(CUDA_AVAILABLE, "CUDA required")
    def test_realtime_viewer_updates_reference_ghost_targets_and_diagnostics(self) -> None:
        from igris_ik import GmrTrajectory, UpperBodyIK
        from igris_ik.gui import RealtimeBenchmarkViewer
        from igris_ik.realtime.types import TrackerSample
        from igris_ik.result import IKDiagnostics, SolveResult

        ik = UpperBodyIK()
        q0 = ik.default_configuration()
        trajectory = GmrTrajectory(
            fps=1.0,
            root_pos=np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
            root_rot=np.tile([1.0, 0.0, 0.0, 0.0], (2, 1)),
            dof_pos=np.tile(q0.q_sdk, (2, 1)),
        )
        sample = TrackerSample(1, 1.0, 0.5, ik.forward(q0), q0)
        result = SolveResult(
            q0,
            True,
            True,
            (),
            IKDiagnostics(0.012, 0.001, 0.002, 0.003, 0.004, 0.005, used_global=False),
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
        code = "from igris_ik.cli import vr_realtime_benchmark; vr_realtime_benchmark()"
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
        self.assertNotIn("--solver", completed.stdout)

    def test_keypoint_cli_option_rejects_a_solved_neck(self) -> None:
        environment = os.environ.copy()
        environment["PYTHONPATH"] = "src"
        for entry, extra in (
            ("robot_monitor", ["--state", "tcp://127.0.0.1:1", "--cmd", "tcp://127.0.0.1:2"]),
            ("vr_zmq_track", ["tcp://127.0.0.1:1"]),
        ):
            code = f"from igris_ik.cli import {entry}; {entry}()"
            with self.subTest(entry=entry):
                helped = subprocess.run(
                    [sys.executable, "-c", code, "--help"],
                    check=False, capture_output=True, text=True, env=environment,
                )
                self.assertEqual(helped.returncode, 0, helped.stderr)
                self.assertIn("--keypoint", helped.stdout)
                # torso needs a locked neck, and argparse says so before any CUDA work starts
                refused = subprocess.run(
                    [sys.executable, "-c", code, *extra, "--neck-mode", "ik", "--keypoint", "torso"],
                    check=False, capture_output=True, text=True, env=environment,
                )
                self.assertEqual(refused.returncode, 2, refused.stdout)
                self.assertIn("--keypoint torso needs --neck-mode fixed", refused.stderr)

    def test_core_import_does_not_import_gui_module(self) -> None:
        environment = os.environ.copy()
        environment["PYTHONPATH"] = "src"
        code = (
            "import sys, igris_ik; "
            "assert 'igris_ik.gui.viser_app' not in sys.modules; "
            "assert 'viser' not in sys.modules"
        )
        subprocess.run([sys.executable, "-c", code], check=True, env=environment)

    @unittest.skipUnless(CUDA_AVAILABLE, "CUDA required")
    def test_viewer_solves_default_targets_and_closes(self) -> None:
        from igris_ik import UpperBodyIK
        from igris_ik.gui import BimanualIKViewer

        ik = UpperBodyIK()
        ik.warmup(ik.default_configuration())
        viewer = BimanualIKViewer(ik, ik.default_configuration(), port=0)
        try:
            result = viewer.solve_once()
            self.assertTrue(result.success, result.reasons)
        finally:
            viewer.close()


if __name__ == "__main__":
    unittest.main()
