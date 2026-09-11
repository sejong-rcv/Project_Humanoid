from __future__ import annotations

from pathlib import Path
import socket
import tempfile
import time
import unittest

import numpy as np

from igris_ik.constants import ARM_SDK_INDICES, WAIST_SDK_INDICES
from igris_ik.realtime.robot_io import RobotState
from tests.cuda import CUDA_AVAILABLE

ARM = np.asarray(ARM_SDK_INDICES)
WAIST = np.asarray(WAIST_SDK_INDICES)


def _angle_between(a, b) -> float:
    """Rotation angle between two wxyz quaternions, taking q and -q as the same rotation."""
    return 2.0 * np.arccos(min(1.0, abs(float(np.dot(a, b)))))


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


class CsvFormatTest(unittest.TestCase):
    def test_header_and_row_line_up(self) -> None:
        from igris_ik.gui.robot_monitor import CSV_HEADER, csv_row

        self.assertEqual(CSV_HEADER[:4], ("t_wall", "seq", "mode", "trip"))
        self.assertEqual(len(CSV_HEADER), 4 + 14 + 14 + 31 + 31 + 31 + 14 + 14 + 3 + 3 + 4)
        self.assertEqual(CSV_HEADER[4], "ik_q_15")
        self.assertEqual(CSV_HEADER[17], "ik_q_28")
        self.assertEqual(CSV_HEADER[18], "cmd_q_15")
        self.assertEqual(CSV_HEADER[32], "q_0")
        # the waist and IMU columns are appended, so the arms-only layout keeps its offsets
        self.assertEqual(CSV_HEADER[-11], "kd_28")
        self.assertEqual(CSV_HEADER[-10:-4], ("ik_q_0", "ik_q_1", "ik_q_2", "cmd_q_0", "cmd_q_1", "cmd_q_2"))
        self.assertEqual(CSV_HEADER[-4:], ("imu_qw", "imu_qx", "imu_qy", "imu_qz"))

        state = RobotState(
            seq=7,
            t_wall=1.0,
            t_robot=None,
            ns="test",
            q=np.arange(31.0),
            dq=np.full(31, 0.5),
            tau=np.full(31, -2.0),
            mode="PJS",
            imu_quat=(0.7071068, 0.0, 0.7071068, 0.0),
        )
        row = csv_row(
            1.25,
            state,
            "FOLLOWING",
            None,
            np.full(14, 0.25),
            np.arange(31.0) * -1.0,
            np.full(31, 100.0),
            np.full(31, 5.0),
            np.full(3, 0.125),
        )
        self.assertEqual(len(row), len(CSV_HEADER))
        self.assertEqual(row[:4], ["1.250000", "7", "FOLLOWING", ""])
        self.assertEqual(row[4], "0.250000")
        self.assertEqual(row[18], "-15.000000")
        self.assertEqual(row[32], "0.000000")
        self.assertEqual(row[-11], "5.000000")
        self.assertEqual(row[-10:-4], ["0.125000"] * 3 + ["-0.000000", "-1.000000", "-2.000000"])
        self.assertEqual(row[-4:], ["0.707107", "0.000000", "0.707107", "0.000000"])

    def test_row_without_an_ik_result_is_nan(self) -> None:
        from igris_ik.gui.robot_monitor import csv_row

        state = RobotState(
            seq=1,
            t_wall=0.0,
            t_robot=None,
            ns="test",
            q=np.zeros(31),
            dq=np.zeros(31),
            tau=np.zeros(31),
            mode=None,
        )
        row = csv_row(
            0.0, state, "ARMED", "state_timeout", None, np.zeros(31), np.zeros(31), np.zeros(31)
        )
        self.assertEqual(row[3], "state_timeout")
        self.assertEqual(row[4:18], ["nan"] * 14)
        # the waist is not commanded here, so its IK columns are nan and its cmd columns hold
        self.assertEqual(row[-10:-4], ["nan"] * 3 + ["0.000000"] * 3)
        self.assertEqual(row[-4:], ["nan"] * 4)   # no IMU in this state frame


@unittest.skipUnless(CUDA_AVAILABLE, "CUDA required")
class RobotMonitorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from igris_ik import IKConfig, UpperBodyIK

        cls.ik = UpperBodyIK(IKConfig())
        cls.ik.warmup(cls.ik.default_configuration())

    def test_arm_follow_stop_and_log_against_a_fake_robot(self) -> None:
        from igris_ik.configuration import RobotConfiguration
        from igris_ik.gui.robot_monitor import RobotMonitor
        from igris_ik.realtime.robot_control import ControlConfig
        from igris_ik.realtime.robot_io import FakeRobot

        state_port, cmd_port = _free_port(), _free_port()
        robot = FakeRobot(
            state_bind=f"tcp://127.0.0.1:{state_port}",
            cmd_bind=f"tcp://127.0.0.1:{cmd_port}",
            hz=100.0,
            tau_s=0.05,
        )
        robot.start()
        log_dir = Path(tempfile.mkdtemp(prefix="igris_monitor_test_"))
        monitor = RobotMonitor(
            self.ik,
            f"tcp://127.0.0.1:{state_port}",
            f"tcp://127.0.0.1:{cmd_port}",
            port=0,
            control=ControlConfig(),
            log_dir=log_dir,
        )
        try:
            monitor.start()
            self.assertIsNotNone(monitor.snapshot()["robot_mode"])
            monitor.set_recording(True)

            # Arm: the hold target is the measured pose, so nothing moves.
            q_before = np.asarray(robot.snapshot().q).copy()
            monitor.arm()
            time.sleep(0.3)
            self.assertEqual(monitor.snapshot()["mode"], "ARMED")
            np.testing.assert_allclose(robot.snapshot().q, q_before, atol=0.01)

            # Follow a hand target 5 cm forward.
            measured = RobotConfiguration.from_sdk(robot.snapshot().q)
            targets = self.ik.forward(measured)
            monitor.set_hand_targets(targets.left.translated([0.05, 0.0, 0.0]), None, None)
            monitor.follow()
            self.assertEqual(monitor.snapshot()["mode"], "FOLLOWING")
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                snapshot = monitor.snapshot()
                command = np.asarray(snapshot["q_cmd_arm"])
                measured_arm = np.asarray(robot.snapshot().q)[ARM]
                if (
                    np.abs(command - snapshot["ik_q_arm"]).max() < 0.01
                    and np.abs(measured_arm - command).max() < 0.05
                ):
                    break
                time.sleep(0.05)
            # and it stays there: a converged follow must not drift or oscillate
            for _ in range(20):
                time.sleep(0.05)
                snapshot = monitor.snapshot()
                command = np.asarray(snapshot["q_cmd_arm"])
                np.testing.assert_allclose(command, snapshot["ik_q_arm"], atol=0.01)
                np.testing.assert_allclose(
                    np.asarray(robot.snapshot().q)[ARM], command, atol=0.05
                )
                self.assertEqual(snapshot["mode"], "FOLLOWING")
                self.assertIsNone(snapshot["last_trip"])
            # converged is not enough: the 5 cm hand move must have moved the arm at all
            self.assertGreater(np.abs(command - q_before[ARM]).max(), 0.05)

            # STOP freezes the command where it was last sent.
            monitor.stop()
            frozen = np.asarray(monitor.snapshot()["q_cmd_arm"])
            time.sleep(0.3)
            self.assertEqual(monitor.snapshot()["mode"], "ARMED")
            self.assertEqual(monitor.snapshot()["last_trip"], "manual")
            np.testing.assert_allclose(monitor.snapshot()["q_cmd_arm"], frozen, atol=1e-12)

            csv_path = Path(monitor.snapshot()["csv_path"])
            monitor.set_recording(False)
            lines = csv_path.read_text(encoding="utf-8").splitlines()
            self.assertGreater(len(lines) - 1, 50)
            self.assertEqual(len(lines[0].split(",")), len(lines[-1].split(",")))
        finally:
            monitor.close()
            robot.stop()


    def test_command_waist_commands_the_waist_and_logs_it(self) -> None:
        from igris_ik.configuration import RobotConfiguration
        from igris_ik.geometry import Pose
        from igris_ik.gui.robot_monitor import CSV_HEADER, RobotMonitor
        from igris_ik.realtime.robot_control import ControlConfig
        from igris_ik.realtime.robot_io import FakeRobot
        from igris_ik.realtime.zmq_source import _multiply_wxyz

        state_port, cmd_port = _free_port(), _free_port()
        robot = FakeRobot(
            state_bind=f"tcp://127.0.0.1:{state_port}",
            cmd_bind=f"tcp://127.0.0.1:{cmd_port}",
            hz=100.0,
            tau_s=0.05,
        )
        robot.start()
        log_dir = Path(tempfile.mkdtemp(prefix="igris_monitor_test_"))
        monitor = RobotMonitor(
            self.ik,
            f"tcp://127.0.0.1:{state_port}",
            f"tcp://127.0.0.1:{cmd_port}",
            port=0,
            control=ControlConfig(command_waist=True),
            log_dir=log_dir,
        )
        try:
            monitor.start()
            monitor.set_recording(True)
            monitor.arm()
            # turn the torso gizmo 30 deg about pelvis z: with the neck locked that is a waist
            # yaw goal. The position handed in is deliberately wrong -- only the orientation is
            # a target, and the gizmo is put back on the solved torso origin.
            measured = RobotConfiguration.from_sdk(robot.snapshot().q)
            targets = self.ik.forward(measured)
            self.assertEqual(monitor._third_keypoint, "torso")
            half = np.radians(30.0) / 2.0
            turned = Pose(
                targets.torso.position + [0.5, 0.5, 0.5],
                _multiply_wxyz(np.asarray([np.cos(half), 0.0, 0.0, np.sin(half)]), targets.torso.wxyz),
            )
            result = monitor.set_hand_targets(None, None, turned)
            np.testing.assert_allclose(
                monitor.third.position,
                self.ik.forward(result.configuration).torso.position,
                atol=1e-6,
            )
            # the older keyword still names the same gizmo and lands in the same place
            result = monitor.set_hand_targets(None, None, head=turned)
            waist_goal = np.asarray(result.q_sdk)[WAIST]
            self.assertGreater(np.abs(waist_goal - np.asarray(robot.snapshot().q)[WAIST]).max(), 0.1)
            monitor.follow()

            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                if monitor.snapshot()["waist_error_max_rad"] < 0.02:
                    break
                time.sleep(0.05)
            snapshot = monitor.snapshot()
            self.assertEqual(snapshot["mode"], "FOLLOWING")
            self.assertLess(snapshot["waist_error_max_rad"], 0.02)
            np.testing.assert_allclose(np.asarray(robot.snapshot().q)[WAIST], waist_goal, atol=0.05)

            csv_path = Path(snapshot["csv_path"])
            monitor.set_recording(False)
            rows = csv_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(rows[0].split(",")[-10:-4], list(CSV_HEADER[-10:-4]))
            last = [float(value) for value in rows[-1].split(",")[-10:-4]]
            np.testing.assert_allclose(last[:3], waist_goal, atol=1e-6)
            np.testing.assert_allclose(last[3:], waist_goal, atol=0.02)
        finally:
            monitor.close()
            robot.stop()

    def test_an_external_waist_yaw_target_replaces_the_ik_waist(self) -> None:
        """The teleop path: the waist yaw is a joint command, roll and pitch hold."""
        from igris_ik.gui.robot_monitor import RobotMonitor
        from igris_ik.realtime.robot_control import ControlConfig
        from igris_ik.realtime.robot_io import FakeRobot

        state_port, cmd_port = _free_port(), _free_port()
        robot = FakeRobot(
            state_bind=f"tcp://127.0.0.1:{state_port}",
            cmd_bind=f"tcp://127.0.0.1:{cmd_port}",
            hz=100.0,
            tau_s=0.05,
        )
        robot.start()
        monitor = RobotMonitor(
            self.ik,
            f"tcp://127.0.0.1:{state_port}",
            f"tcp://127.0.0.1:{cmd_port}",
            port=0,
            control=ControlConfig(command_waist=True),
            log_dir=Path(tempfile.mkdtemp(prefix="igris_monitor_test_")),
        )
        try:
            monitor.start()
            monitor.arm()
            hold = np.asarray(monitor.controller.q_cmd)[WAIST].copy()
            self.assertIsNone(monitor.snapshot()["waist_yaw_target_rad"])

            target = float(hold[0]) + 0.3
            monitor.set_waist_yaw_target(target)
            self.assertAlmostEqual(monitor.snapshot()["waist_yaw_target_rad"], target)
            monitor.follow()

            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                if monitor.snapshot()["waist_error_max_rad"] < 0.01:
                    break
                time.sleep(0.05)
            measured = np.asarray(robot.snapshot().q)[WAIST]
            self.assertAlmostEqual(float(measured[0]), target, delta=0.02)
            # roll and pitch kept the Arm snapshot, not whatever the IK solved for them
            np.testing.assert_allclose(measured[1:], hold[1:], atol=0.01)
            self.assertEqual(monitor.snapshot()["mode"], "FOLLOWING")

            with self.assertRaises(ValueError):
                monitor.set_waist_yaw_target(float("nan"))
        finally:
            monitor.close()
            robot.stop()

    def test_a_tilted_pelvis_is_taken_out_of_the_gravity_aligned_targets(self) -> None:
        from igris_ik.configuration import RobotConfiguration
        from igris_ik.geometry import Pose
        from igris_ik.gui.robot_monitor import RobotMonitor
        from igris_ik.realtime.gravity import pelvis_tilt_deg, tilt_rotation
        from igris_ik.realtime.robot_control import ControlConfig
        from igris_ik.realtime.robot_io import FakeRobot

        state_port, cmd_port = _free_port(), _free_port()
        robot = FakeRobot(
            state_bind=f"tcp://127.0.0.1:{state_port}",
            cmd_bind=f"tcp://127.0.0.1:{cmd_port}",
            hz=100.0,
            tau_s=0.05,
            base_tilt_rpy_deg=(0.0, 5.0, 0.0),   # walker leans the pelvis 5 deg nose-down
            # Fixed bent hands collide with the thighs in the hanging neutral.
            # Isolate gravity alignment using the collision-free teleop ready arms.
            q0=np.array([-.5 if i in (15,22) else -1.7 if i in (18,25) else q
                         for i,q in enumerate(self.ik.default_configuration().q_sdk)]),
        )
        robot.start()
        monitor = RobotMonitor(
            self.ik,
            f"tcp://127.0.0.1:{state_port}",
            f"tcp://127.0.0.1:{cmd_port}",
            port=0,
            control=ControlConfig(command_waist=True),
            log_dir=Path(tempfile.mkdtemp(prefix="igris_monitor_test_")),
        )

        def _settled_waist_deg() -> np.ndarray:
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                if monitor.snapshot()["waist_error_max_rad"] < 0.005:
                    break
                time.sleep(0.05)
            return np.degrees(np.asarray(robot.snapshot().q)[WAIST])

        try:
            monitor.start()
            snapshot = monitor.snapshot()
            self.assertTrue(snapshot["gravity_align"])
            # the stream carries the torso IMU exactly; the shown pelvis tilt is that reading
            # less the measured waist, which the fake robot holds within a degree of zero
            np.testing.assert_allclose(
                pelvis_tilt_deg(robot.snapshot().imu_quat), [5.0, 0.0], atol=1e-6
            )
            np.testing.assert_allclose(snapshot["pelvis_tilt_deg"], [5.0, 0.0], atol=1.0)

            # Sync put the gizmos in G: the measured hand FK (P) turned by R_GP = R_PG.T
            rotation = tilt_rotation(robot.snapshot().imu_quat)
            hands = self.ik.forward(RobotConfiguration.from_sdk(robot.snapshot().q))
            np.testing.assert_allclose(
                monitor.left.position, rotation.T @ hands.left.position, atol=1e-6
            )

            # Level the torso against gravity: identity in G, R_PG in P.
            level = Pose(monitor.third.position, (1.0, 0.0, 0.0, 0.0))
            monitor.set_hand_targets(None, None, level)
            monitor.arm()
            monitor.follow()
            # +5 deg of waist pitch, i.e. against the pelvis's own +5 deg (measured here:
            # positive waist pitch leans the torso back)
            self.assertAlmostEqual(_settled_waist_deg()[2], 5.0, delta=0.5)

            # The same gizmo read in the pelvis frame asks for no waist pitch at all.
            monitor.gravity_align = False
            monitor.sync_ik_to_robot()
            monitor.set_hand_targets(None, None, level)
            self.assertAlmostEqual(_settled_waist_deg()[2], 0.0, delta=0.5)
            self.assertFalse(monitor.snapshot()["gravity_align"])
            # the tilt is still measured and shown, only no longer taken out of the targets
            np.testing.assert_allclose(
                monitor.snapshot()["pelvis_tilt_deg"], [5.0, 0.0], atol=1.0
            )
        finally:
            monitor.close()
            robot.stop()

    def test_the_igris_frame_stands_the_robot_on_the_grid(self) -> None:
        """The /igris frame carries the measured pelvis height, not a fixed 0.89064."""
        from igris_ik.assets import load_default_pose
        from igris_ik.constants import URDF_JOINT_NAMES
        from igris_ik.gui.robot_monitor import RobotMonitor
        from igris_ik.realtime.robot_control import ControlConfig
        from igris_ik.realtime.robot_io import imu_quaternion

        monitor = RobotMonitor(
            self.ik,
            f"tcp://127.0.0.1:{_free_port()}",
            f"tcp://127.0.0.1:{_free_port()}",
            port=0,
            control=ControlConfig(),
            log_dir=Path(tempfile.mkdtemp(prefix="igris_monitor_test_")),
        )
        try:
            default = load_default_pose().q_sdk
            # deeper than the (already crouched) default stance: hip back, knee up, ankle with it
            crouched = default.copy()
            for side in ("l", "r"):
                for joint, delta in (("hip", -0.4), ("knee", 0.8), ("ankle", -0.4)):
                    crouched[URDF_JOINT_NAMES.index(f"{side}_{joint}_pitch")] += delta
            heights = []
            for q_sdk in (default, crouched):
                monitor._render((q_sdk, monitor._ik_configuration, monitor.snapshot()))
                heights.append(float(np.asarray(monitor.base.position)[2]))
            # the measured legs decide the height, not the old fixed 0.89064
            self.assertNotAlmostEqual(heights[0], 0.89064, places=3)
            self.assertLess(heights[1] + 0.1, heights[0])

            # the drawn lean comes off the IMU whatever gravity_align says
            monitor.gravity_align = False
            monitor._imu_quat = lambda: imu_quaternion((0.0, 10.0, 0.0))
            monitor._render((default, monitor._ik_configuration, monitor.snapshot()))
            self.assertGreater(
                _angle_between(np.asarray(monitor.pelvis.wxyz), (1.0, 0.0, 0.0, 0.0)), 0.05
            )
        finally:
            monitor.close()

    def test_resolve_on_failure_off_keeps_the_local_solution(self) -> None:
        """A failed solve is re-solved globally only with the flag on (branch jumps: sim off)."""
        import dataclasses

        from igris_ik.gui.robot_monitor import RobotMonitor
        from igris_ik.realtime.robot_control import ControlConfig

        monitor = RobotMonitor(
            self.ik,
            f"tcp://127.0.0.1:{_free_port()}",
            f"tcp://127.0.0.1:{_free_port()}",
            port=0,
            control=ControlConfig(),
            log_dir=Path(tempfile.mkdtemp(prefix="igris_monitor_test_")),
            resolve_on_failure=False,
        )

        class _FailingIK:
            """Delegates to the real solver but reports every solve as failed."""

            def __init__(self, ik) -> None:
                self.ik, self.solves, self.resets = ik, 0, 0

            def __getattr__(self, name):
                return getattr(self.ik, name)

            def solve(self, seed, targets):
                self.solves += 1
                return dataclasses.replace(
                    self.ik.solve(seed, targets), success=False, reasons=("hand_position_residual",)
                )

            def reset(self, *args) -> None:
                self.resets += 1
                self.ik.reset(*args)

        try:
            monitor.ik = spy = _FailingIK(self.ik)
            result = monitor._solve()
            self.assertFalse(result.success)
            self.assertEqual((spy.solves, spy.resets), (1, 0))
            np.testing.assert_allclose(monitor.snapshot()["ik_q_arm"], result.q_sdk[ARM])

            monitor.resolve_on_failure = True
            monitor._solve()
            self.assertEqual((spy.solves, spy.resets), (3, 1))
        finally:
            monitor.close()

    def test_branch_guard_rejects_a_global_solve_off_the_measured_branch(self) -> None:
        """The global re-solve is only kept while it stays near the measured arm."""
        import dataclasses

        from igris_ik.configuration import RobotConfiguration
        from igris_ik.gui.robot_monitor import RobotMonitor
        from igris_ik.realtime.robot_control import ControlConfig

        class _BranchIK:
            """Local solve always fails; the global one lands ``offset`` rad off the seed."""

            def __init__(self, ik, offset) -> None:
                self.ik, self.offset, self.solves, self.restores = ik, offset, 0, 0

            def __getattr__(self, name):
                return getattr(self.ik, name)

            def solve(self, seed, targets):
                self.solves += 1
                result = self.ik.solve(seed, targets)
                if self.solves % 2 == 1:   # the local solve, which the monitor re-solves
                    return dataclasses.replace(
                        result, success=False, reasons=("hand_position_residual",)
                    )
                q = np.asarray(seed.q_sdk, dtype=np.float64).copy()
                q[ARM] += self.offset
                return dataclasses.replace(result, configuration=RobotConfiguration.from_sdk(q))

            def restore_warm_start(self, snapshot) -> None:
                self.restores += 1
                self.ik.restore_warm_start(snapshot)

        for offset, accepted in ((0.2, True), (1.0, False)):
            monitor = RobotMonitor(
                self.ik,
                f"tcp://127.0.0.1:{_free_port()}",
                f"tcp://127.0.0.1:{_free_port()}",
                port=0,
                control=ControlConfig(),
                log_dir=Path(tempfile.mkdtemp(prefix="igris_monitor_test_")),
                resolve_on_failure=True,
                branch_guard_rad=0.5,
            )
            try:
                monitor.ik = spy = _BranchIK(self.ik, offset)
                result = monitor._solve()
                seed = np.asarray(monitor._seed().q_sdk, dtype=np.float64)
                np.testing.assert_allclose(monitor.snapshot()["ik_q_arm"], result.q_sdk[ARM])
                if accepted:
                    np.testing.assert_allclose(result.q_sdk[ARM], seed[ARM] + offset)
                    self.assertEqual((spy.restores, monitor.branch_guard_rejections), (0, 0))
                else:
                    self.assertGreater(np.abs(result.q_sdk[ARM] - seed[ARM] - offset).max(), 0.1)
                    self.assertEqual((spy.restores, monitor.branch_guard_rejections), (1, 1))
                self.assertEqual(monitor.snapshot()["branch_guard_rejections"], 0 if accepted else 1)
            finally:
                monitor.close()

    def test_arm_refuses_a_stale_or_missing_state(self) -> None:
        from igris_ik.gui.robot_monitor import RobotMonitor
        from igris_ik.realtime.robot_control import ControlConfig
        from igris_ik.realtime.robot_io import FakeRobot

        state_port, cmd_port = _free_port(), _free_port()
        robot = FakeRobot(
            state_bind=f"tcp://127.0.0.1:{state_port}",
            cmd_bind=f"tcp://127.0.0.1:{cmd_port}",
        )
        monitor = RobotMonitor(
            self.ik,
            f"tcp://127.0.0.1:{state_port}",
            f"tcp://127.0.0.1:{cmd_port}",
            port=0,
            control=ControlConfig(),
            log_dir=Path(tempfile.mkdtemp(prefix="igris_monitor_test_")),
        )
        try:
            # never fed: no state has ever arrived
            with self.assertRaisesRegex(RuntimeError, "state stale"):
                monitor.arm()
            self.assertEqual(monitor.snapshot()["mode"], "DISARMED")

            # fed, then the robot stops: the newest frame is still there but it is old
            robot.start()
            monitor.start()
            monitor.arm()
            self.assertEqual(monitor.snapshot()["mode"], "ARMED")
            monitor.disarm()
            robot.stop()
            time.sleep(0.5)
            with self.assertRaisesRegex(RuntimeError, "state stale"):
                monitor.arm()
            self.assertEqual(monitor.snapshot()["mode"], "DISARMED")
            # and the panel says so, through the same path the GUI button takes
            monitor._guard("arm", monitor.arm)
            self.assertIn("state stale", monitor.action.value)
        finally:
            monitor.close()
            robot.stop()

    def test_a_failing_publisher_stops_the_loop_in_hold(self) -> None:
        from igris_ik.gui.robot_monitor import RobotMonitor
        from igris_ik.realtime.robot_control import ControlConfig
        from igris_ik.realtime.robot_io import FakeRobot

        state_port, cmd_port = _free_port(), _free_port()
        robot = FakeRobot(
            state_bind=f"tcp://127.0.0.1:{state_port}",
            cmd_bind=f"tcp://127.0.0.1:{cmd_port}",
        )
        robot.start()
        monitor = RobotMonitor(
            self.ik,
            f"tcp://127.0.0.1:{state_port}",
            f"tcp://127.0.0.1:{cmd_port}",
            port=0,
            control=ControlConfig(),
            log_dir=Path(tempfile.mkdtemp(prefix="igris_monitor_test_")),
        )
        try:
            monitor.start()
            monitor.arm()
            monitor.follow()

            def _fail(_command):
                raise OSError("socket gone")

            monitor.publisher.send = _fail
            deadline = time.monotonic() + 2.0
            while monitor._thread.is_alive() and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertFalse(monitor._thread.is_alive())
            snapshot = monitor.snapshot()
            self.assertEqual(snapshot["mode"], "ARMED")
            self.assertEqual(snapshot["last_trip"], "loop_error")
            self.assertIn("OSError", snapshot["loop_error"])
        finally:
            monitor.close()
            robot.stop()

    def test_joint_targets_bypass_the_ik_until_they_are_cleared(self) -> None:
        """The trajectory runner drives the 14 axes directly; the gizmo solves stand aside."""
        from igris_ik.gui.robot_monitor import RobotMonitor
        from igris_ik.realtime.robot_control import ControlConfig
        from igris_ik.realtime.robot_io import FakeRobot

        state_port, cmd_port = _free_port(), _free_port()
        robot = FakeRobot(
            state_bind=f"tcp://127.0.0.1:{state_port}",
            cmd_bind=f"tcp://127.0.0.1:{cmd_port}",
            hz=100.0,
            tau_s=0.05,
        )
        robot.start()
        monitor = RobotMonitor(
            self.ik,
            f"tcp://127.0.0.1:{state_port}",
            f"tcp://127.0.0.1:{cmd_port}",
            port=0,
            control=ControlConfig(),
            log_dir=Path(tempfile.mkdtemp(prefix="igris_monitor_test_")),
        )
        try:
            monitor.start()
            monitor.arm()
            self.assertFalse(monitor.snapshot()["joint_target_mode"])
            targets = np.asarray(monitor.snapshot()["ik_q_arm"]) + 0.05

            monitor.set_arm_joint_targets(targets)
            snapshot = monitor.snapshot()
            self.assertTrue(snapshot["joint_target_mode"])
            np.testing.assert_allclose(snapshot["ik_q_arm"], targets)
            self.assertTrue(snapshot["ik_collision_free"])
            self.assertEqual(snapshot["ik_hand_error_m"], 0.0)
            # the ghost carries them too, so a preview shows the trajectory
            np.testing.assert_allclose(monitor._ik_configuration.q_sdk[ARM], targets)

            # a gizmo solve still runs, it just no longer writes the cache
            result = monitor.sync_ik_to_robot()
            self.assertGreater(np.abs(result.q_sdk[ARM] - targets).max(), 0.01)
            np.testing.assert_allclose(monitor.snapshot()["ik_q_arm"], targets)
            monitor.set_hand_targets(None, None, None)
            np.testing.assert_allclose(monitor.snapshot()["ik_q_arm"], targets)

            # FOLLOWING slews the commanded arm towards them
            monitor.follow()
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                if np.abs(np.asarray(monitor.snapshot()["q_cmd_arm"]) - targets).max() < 0.01:
                    break
                time.sleep(0.05)
            np.testing.assert_allclose(monitor.snapshot()["q_cmd_arm"], targets, atol=0.01)

            # None hands the cache back to the solver
            monitor.set_arm_joint_targets(None)
            self.assertFalse(monitor.snapshot()["joint_target_mode"])
            result = monitor.sync_ik_to_robot()
            np.testing.assert_allclose(monitor.snapshot()["ik_q_arm"], result.q_sdk[ARM])

            with self.assertRaises(ValueError):
                monitor.set_arm_joint_targets(np.zeros(31))
        finally:
            monitor.close()
            robot.stop()


if __name__ == "__main__":
    unittest.main()
