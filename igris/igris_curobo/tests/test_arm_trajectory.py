from __future__ import annotations

from pathlib import Path
import socket
import tempfile
import unittest

import numpy as np

from igris_ik.constants import ARM_SDK_INDICES
from tests.cuda import CUDA_AVAILABLE

ARM = np.asarray(ARM_SDK_INDICES)


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


class ProfileTableTest(unittest.TestCase):
    def test_every_gui_profile_name_builds_a_spec(self) -> None:
        from igris_ik.realtime.arm_trajectory import PROFILE_NAMES, profile_spec

        self.assertEqual(len(PROFILE_NAMES), 14)
        self.assertEqual(PROFILE_NAMES[0], "symmetric_forward")
        for name in PROFILE_NAMES:
            with self.subTest(profile=name):
                spec = profile_spec(
                    name,
                    translation_m=0.02,
                    orientation_rad=np.radians(5.0),
                    duration_s=4.0,
                    cycles=1,
                )
                self.assertEqual(spec.duration_s, 4.0)
                self.assertEqual(spec.cycles, 1)

    def test_an_unknown_profile_is_refused(self) -> None:
        from igris_ik.realtime.arm_trajectory import profile_spec

        with self.assertRaises(ValueError):
            profile_spec(
                "spiral", translation_m=0.02, orientation_rad=0.05, duration_s=4.0, cycles=1
            )


@unittest.skipUnless(CUDA_AVAILABLE, "CUDA required")
class ArmTrajectoryRunTest(unittest.TestCase):
    def _run(self, *, execute: bool, log_dir: Path, mode: str = "ROBOT_STATE_WALK_LOW"):
        from igris_ik.realtime.arm_trajectory import run_arm_trajectory
        from igris_ik.realtime.robot_io import FakeRobot
        from igris_ik.configuration import RobotConfiguration

        state_port, cmd_port = _free_port(), _free_port()
        q = RobotConfiguration.default().q_sdk.copy()
        q[[15, 22]] = -.5; q[[16, 23]] = [.4, -.4]; q[[18, 25]] = -1.7
        robot = FakeRobot(
            state_bind=f"tcp://127.0.0.1:{state_port}",
            cmd_bind=f"tcp://127.0.0.1:{cmd_port}",
            hz=100.0,
            tau_s=0.05,
            mode=mode,   # the run refuses to arm in anything but standing/WALK_LOW
            q0=q,       # current RCV-hand geometry needs a collision-free capture
        )
        robot.start()
        try:
            before = np.asarray(robot.snapshot().q).copy()
            try:
                summary = run_arm_trajectory(
                    profile="symmetric_forward",
                    amplitude_m=0.01,
                    orientation_deg=5.0,
                    duration_s=1.0,
                    cycles=1,
                    velocity_rad_s=0.10,
                    execute=execute,
                    sim=False,
                    state_endpoint=f"tcp://127.0.0.1:{state_port}",
                    cmd_endpoint=f"tcp://127.0.0.1:{cmd_port}",
                    viser_port=0,
                    log_dir=log_dir,
                )
            finally:
                # on the instance too, so a run that raises can still be checked
                self.q_before = before
                self.q_after = np.asarray(robot.snapshot().q)
            return summary, self.q_before, self.q_after
        finally:
            robot.stop()

    def test_execute_follows_the_plan_and_records_the_run(self) -> None:
        log_dir = Path(tempfile.mkdtemp(prefix="igris_arm_trajectory_"))
        summary, before, measured = self._run(execute=True, log_dir=log_dir)

        # the 1 s return blend put the arms back where they were captured
        np.testing.assert_allclose(measured[ARM], before[ARM], atol=0.02)

        self.assertTrue(summary["executed"])
        self.assertIsNone(summary["trip"])
        self.assertEqual(summary["skipped"], 0)
        self.assertGreater(summary["submitted"], 50)
        self.assertGreater(summary["planned_duration_s"], 0.0)
        self.assertGreaterEqual(summary["time_scale"], 1.0)
        self.assertLessEqual(summary["max_joint_velocity_rad_s"], 0.10 + 1e-9)
        self.assertLess(summary["max_lateness_s"], 0.05)
        self.assertLess(summary["follow_start_delta_rad"], 0.05)
        self.assertLess(summary["tracking_error_rad_max"], 0.05)
        self.assertLessEqual(
            summary["tracking_error_rad_p50"], summary["tracking_error_rad_max"]
        )

        runs = sorted(log_dir.glob("*/metadata.json"))
        self.assertEqual(len(runs), 1)
        trace = runs[0].parent / "trace.npz"
        self.assertTrue(trace.exists())
        with np.load(trace) as data:
            self.assertGreater(data["command_q"].shape[0], 50)
            self.assertEqual(data["command_q"].shape[1], 31)

    def test_an_unsupported_robot_mode_refuses_before_anything_moves(self) -> None:
        log_dir = Path(tempfile.mkdtemp(prefix="igris_arm_trajectory_"))
        with self.assertRaises(RuntimeError) as caught:
            self._run(execute=True, log_dir=log_dir, mode="FAKE")

        self.assertIn("FAKE", str(caught.exception))
        # refused before the arm was armed, let alone commanded
        np.testing.assert_allclose(self.q_after[ARM], self.q_before[ARM], atol=1e-6)
        self.assertEqual(sorted(log_dir.glob("*/metadata.json")), [])

    def test_without_execute_the_robot_holds_its_pose(self) -> None:
        log_dir = Path(tempfile.mkdtemp(prefix="igris_arm_trajectory_"))
        summary, before, measured = self._run(execute=False, log_dir=log_dir)

        self.assertFalse(summary["executed"])
        self.assertEqual((summary["submitted"], summary["skipped"]), (0, 0))
        # measured on every run, execute or not
        self.assertGreaterEqual(summary["follow_start_delta_rad"], 0.0)
        self.assertIsNone(summary["trip"])
        # the preview only moved the ghost: the fake robot is still where it started
        np.testing.assert_allclose(measured[ARM], before[ARM], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
