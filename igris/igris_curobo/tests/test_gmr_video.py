from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("cv2")
torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)

from igris_ik import Pose, RobotConfiguration, UpperBodyIK
from igris_ik.constants import UPPER_BODY_FIXED_SDK_INDICES, UPPER_BODY_SDK_INDICES
from igris_ik.sim import load_fixed_hand_model


class GmrVideoTest(unittest.TestCase):
    def test_gmr_reference_video_cli_exposes_help(self) -> None:
        completed = subprocess.run(
            [
                sys.executable,
                "-c",
                "from igris_ik.cli import gmr_reference_video; gmr_reference_video()",
                "--help",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("--output", completed.stdout)

    def test_gmr_kinematic_comparison_keeps_raw_reference_and_replaces_only_upper_body(self) -> None:
        from igris_ik.sim.video import gmr_kinematic_configurations

        ik = UpperBodyIK()
        reference_q = ik.default_configuration().q_sdk.copy()
        reference_q += np.linspace(-0.05, 0.05, 31)
        solved_q = ik.default_configuration().q_sdk.copy()
        solved_q[UPPER_BODY_SDK_INDICES] += 0.12

        reference, reconstructed = gmr_kinematic_configurations(
            RobotConfiguration.from_sdk(reference_q),
            RobotConfiguration.from_sdk(solved_q),
        )

        np.testing.assert_array_equal(reference.q_sdk, reference_q)
        np.testing.assert_array_equal(
            reconstructed.q_sdk[UPPER_BODY_FIXED_SDK_INDICES],
            reference_q[UPPER_BODY_FIXED_SDK_INDICES],
        )
        np.testing.assert_array_equal(
            reconstructed.q_sdk[UPPER_BODY_SDK_INDICES],
            solved_q[UPPER_BODY_SDK_INDICES],
        )

    def test_gmr_reference_camera_tracks_original_root_position_and_yaw(self) -> None:
        from igris_ik.sim.video import gmr_reference_camera

        camera = gmr_reference_camera(
            Pose([1.0, 2.0, 0.9], [np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)])
        )

        np.testing.assert_allclose(camera.lookat, [1.0, 2.0, 0.83], atol=1e-12)
        self.assertAlmostEqual(camera.azimuth, 225.0)
        self.assertAlmostEqual(camera.distance, 2.65)
        self.assertAlmostEqual(camera.elevation, -7.0)

    def test_foot_locked_comparison_uses_sim_legs_and_ik_upper_body(self) -> None:
        from igris_ik.sim.video import foot_locked_configuration

        ik = UpperBodyIK()
        sim_q = ik.default_configuration().q_sdk.copy()
        sim_q[3:15] += np.linspace(-0.03, 0.03, 12)
        sim_q[29:31] += [0.02, -0.02]
        ik_q = ik.default_configuration().q_sdk.copy()
        ik_q[[0, 1, 2, 15, 22]] += [0.05, -0.02, 0.04, 0.03, -0.03]
        locked = foot_locked_configuration(
            RobotConfiguration.from_sdk(sim_q), RobotConfiguration.from_sdk(ik_q)
        )
        np.testing.assert_array_equal(
            locked.q_sdk[UPPER_BODY_FIXED_SDK_INDICES],
            sim_q[UPPER_BODY_FIXED_SDK_INDICES],
        )
        np.testing.assert_array_equal(
            locked.q_sdk[UPPER_BODY_SDK_INDICES],
            ik_q[UPPER_BODY_SDK_INDICES],
        )

        bundle = load_fixed_hand_model()
        sim_data = mujoco.MjData(bundle.model)
        locked_data = mujoco.MjData(bundle.model)
        addresses = np.asarray(bundle.qpos_addresses)
        sim_data.qpos[addresses] = sim_q
        locked_data.qpos[addresses] = locked.q_sdk
        mujoco.mj_forward(bundle.model, sim_data)
        mujoco.mj_forward(bundle.model, locked_data)
        for name in ("l_foot_original", "r_foot_original"):
            body_id = mujoco.mj_name2id(bundle.model, mujoco.mjtObj.mjOBJ_BODY, name)
            np.testing.assert_array_equal(sim_data.xpos[body_id], locked_data.xpos[body_id])
            np.testing.assert_array_equal(sim_data.xquat[body_id], locked_data.xquat[body_id])

    def test_headless_recorder_writes_h264_mp4(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "smoke.mp4"
            code = f'''import numpy as np
from igris_ik import GmrTrajectory, UpperBodyIK
from igris_ik.sim.video import record_gmr_mujoco_video
ik = UpperBodyIK()
q = np.tile(ik.default_configuration().q_sdk, (2, 1))
t = GmrTrajectory(30.0, np.zeros((2, 3)), np.tile([1, 0, 0, 0], (2, 1)), q)
record_gmr_mujoco_video(t, r"{output}", width=320, height=240)
'''
            environment = os.environ.copy()
            environment["PYTHONPATH"] = "src"
            environment["MUJOCO_GL"] = "egl"
            completed = subprocess.run(
                [sys.executable, "-c", code],
                check=False,
                capture_output=True,
                text=True,
                env=environment,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertTrue(output.is_file())
            self.assertGreater(output.stat().st_size, 1_000)
            probe = subprocess.run(
                [
                    "ffprobe", "-v", "error", "-select_streams", "v:0",
                    "-show_entries", "stream=codec_name,width,height,nb_frames",
                    "-of", "default=noprint_wrappers=1", str(output),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn("codec_name=h264", probe.stdout)
            self.assertIn("width=320", probe.stdout)
            self.assertIn("height=240", probe.stdout)
            self.assertIn("nb_frames=2", probe.stdout)

    def test_headless_comparison_recorder_writes_two_panel_mp4(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "comparison.mp4"
            code = f'''import numpy as np
from igris_ik import GmrTrajectory, UpperBodyIK
from igris_ik.sim.video import record_gmr_foot_locked_comparison_video
ik = UpperBodyIK()
q = np.tile(ik.default_configuration().q_sdk, (2, 1))
t = GmrTrajectory(30.0, np.zeros((2, 3)), np.tile([1, 0, 0, 0], (2, 1)), q)
record_gmr_foot_locked_comparison_video(t, r"{output}", width=640, height=240)
'''
            environment = os.environ.copy()
            environment["PYTHONPATH"] = "src"
            environment["MUJOCO_GL"] = "egl"
            completed = subprocess.run(
                [sys.executable, "-c", code],
                check=False,
                capture_output=True,
                text=True,
                env=environment,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            probe = subprocess.run(
                [
                    "ffprobe", "-v", "error", "-select_streams", "v:0",
                    "-show_entries", "stream=width,height,nb_frames",
                    "-of", "default=noprint_wrappers=1", str(output),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn("width=640", probe.stdout)
            self.assertIn("height=240", probe.stdout)
            self.assertIn("nb_frames=2", probe.stdout)

    def test_headless_gmr_reference_vs_ik_recorder_writes_two_panel_mp4(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "gmr_vs_ik.mp4"
            code = f'''import numpy as np
from igris_ik import GmrTrajectory, UpperBodyIK
from igris_ik.sim.video import record_gmr_reference_vs_ik_video
ik = UpperBodyIK()
q = np.tile(ik.default_configuration().q_sdk, (2, 1))
root_pos = np.asarray([[0.2, -0.3, 0.9], [0.21, -0.3, 0.9]])
root_rot = np.tile([1, 0, 0, 0], (2, 1))
t = GmrTrajectory(30.0, root_pos, root_rot, q)
record_gmr_reference_vs_ik_video(t, r"{output}", width=640, height=240)
'''
            environment = os.environ.copy()
            environment["PYTHONPATH"] = "src"
            environment["MUJOCO_GL"] = "egl"
            completed = subprocess.run(
                [sys.executable, "-c", code],
                check=False,
                capture_output=True,
                text=True,
                env=environment,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            probe = subprocess.run(
                [
                    "ffprobe", "-v", "error", "-select_streams", "v:0",
                    "-show_entries", "stream=codec_name,width,height,nb_frames",
                    "-of", "default=noprint_wrappers=1", str(output),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn("codec_name=h264", probe.stdout)
            self.assertIn("width=640", probe.stdout)
            self.assertIn("height=240", probe.stdout)
            self.assertIn("nb_frames=2", probe.stdout)


if __name__ == "__main__":
    unittest.main()
