from __future__ import annotations

import unittest

import numpy as np


class RobotTypesTest(unittest.TestCase):
    def test_released_state_and_publish_rate_are_validated(self) -> None:
        from igris_pyroki.robot import ControlState, SessionStatus

        status = SessionStatus(
            ControlState.RELEASED, (), None, None, None, 100, 0, 0, 99.5
        )
        self.assertEqual(status.publish_rate_hz, 99.5)
        with self.assertRaisesRegex(ValueError, "publish_rate"):
            SessionStatus(
                ControlState.RELEASED, (), None, None, None, 100, 0, 0, -1.0
            )

    def test_command_snapshot_owns_read_only_finite_arrays(self) -> None:
        from igris_pyroki.robot import LowCmdSnapshot

        source = np.arange(31, dtype=np.float64)
        modes = np.ones(5, dtype=np.uint8)
        snapshot = LowCmdSnapshot(
            source,
            source + 100.0,
            source + 200.0,
            source + 300.0,
            source + 400.0,
            modes,
            received_at_s=1.25,
            sequence=7,
        )
        source[:] = -1.0
        modes[:] = 0

        np.testing.assert_array_equal(snapshot.q, np.arange(31, dtype=np.float64))
        np.testing.assert_array_equal(snapshot.kinematic_modes, np.ones(5, dtype=np.uint8))
        self.assertFalse(snapshot.q.flags.writeable)
        self.assertFalse(snapshot.kinematic_modes.flags.writeable)

    def test_command_snapshot_rejects_invalid_values_shapes_and_modes(self) -> None:
        from igris_pyroki.robot import LowCmdSnapshot

        vector = np.zeros(31)

        def make(*, q=vector, modes=np.ones(5), timestamp=1.0, sequence=0):
            return LowCmdSnapshot(
                q,
                vector,
                vector,
                vector,
                vector,
                modes,
                timestamp,
                sequence,
            )

        for kwargs in (
            {"q": np.zeros(30)},
            {"q": np.full(31, np.nan)},
            {"q": np.zeros(31, dtype=bool)},
            {"modes": np.ones(4)},
            {"modes": [1, 1, 2, 1, 1]},
            {"timestamp": -0.1},
            {"sequence": -1},
            {"sequence": True},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                make(**kwargs)

    def test_state_and_command_frame_validate_their_contracts(self) -> None:
        from igris_pyroki.robot import CommandFrame, LowStateSnapshot

        state = LowStateSnapshot(np.arange(31), received_at_s=2.0)
        self.assertFalse(state.q_joint.flags.writeable)
        self.assertIsNone(state.imu_wxyz)
        self.assertIsNone(state.imu_rpy)
        with self.assertRaises(ValueError):
            LowStateSnapshot(np.full(31, np.inf), received_at_s=2.0)

        frame = CommandFrame(
            np.zeros(31), np.ones(31), np.ones(31) * 2, np.ones(31) * 3, np.ones(31) * 4
        )
        self.assertFalse(frame.kp.flags.writeable)
        with self.assertRaises(ValueError):
            CommandFrame(np.zeros(30), np.zeros(31), np.zeros(31), np.zeros(31), np.zeros(31))

    def test_lowstate_owns_and_validates_optional_imu_orientation(self) -> None:
        from igris_pyroki.robot import LowStateSnapshot

        quaternion = np.array([2.0, 0.0, 0.0, 0.0])
        rpy = np.array([0.1, -0.2, 0.3])
        state = LowStateSnapshot(
            np.arange(31),
            received_at_s=2.0,
            imu_wxyz=quaternion,
            imu_rpy=rpy,
        )
        quaternion[:] = 7.0
        rpy[:] = 7.0

        np.testing.assert_allclose(state.imu_wxyz, [1.0, 0.0, 0.0, 0.0])
        np.testing.assert_allclose(state.imu_rpy, [0.1, -0.2, 0.3])
        self.assertFalse(state.imu_wxyz.flags.writeable)
        self.assertFalse(state.imu_rpy.flags.writeable)

        for kwargs in (
            {"imu_wxyz": [1.0, 0.0, 0.0]},
            {"imu_wxyz": [0.0, 0.0, 0.0, 0.0]},
            {"imu_wxyz": [np.nan, 0.0, 0.0, 0.0]},
            {"imu_rpy": [0.0, 0.0]},
            {"imu_rpy": [0.0, np.inf, 0.0]},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                LowStateSnapshot(np.arange(31), received_at_s=2.0, **kwargs)

    def test_control_config_rejects_nonpositive_limits(self) -> None:
        from igris_pyroki.robot import RobotControlConfig

        config = RobotControlConfig()
        self.assertEqual(config.source_quiet_period_s, 0.25)
        self.assertEqual(config.publisher_warmup_s, 5.0)
        self.assertEqual(config.lowstate_timeout_s, 0.10)
        self.assertEqual(config.arm_velocity_limit_rad_s, 0.50)
        self.assertEqual(config.smoothing_seconds, 0.0)
        self.assertEqual(config.fixed_axis_tracking_error_limit_rad, 0.15)
        self.assertEqual(config.arm_tracking_error_limit_rad, 0.35)

        names = (
            "source_quiet_period_s",
            "lowstate_timeout_s",
            "stream_echo_timeout_s",
            "native_command_timeout_s",
            "arm_velocity_limit_rad_s",
            "capture_position_tolerance_rad",
            "fixed_axis_tracking_error_limit_rad",
            "arm_tracking_error_limit_rad",
            "deadline_miss_window_s",
        )
        for name in names:
            with self.subTest(name=name), self.assertRaises(ValueError):
                RobotControlConfig(**{name: 0.0})
        with self.assertRaises(ValueError):
            RobotControlConfig(smoothing_seconds=-0.01)
        with self.assertRaises(ValueError):
            RobotControlConfig(smoothing_seconds=0.01)
        with self.assertRaises(ValueError):
            RobotControlConfig(capture_feedforward_tolerance=-0.01)
        with self.assertRaises(ValueError):
            RobotControlConfig(publisher_warmup_s=-0.01)
        with self.assertRaises(ValueError):
            RobotControlConfig(max_deadline_miss_delta=-1)

    def test_session_status_normalizes_blockers_and_counts(self) -> None:
        from igris_pyroki.robot import ControlState, SessionStatus

        status = SessionStatus(
            ControlState.MONITOR,
            ["lowcmd_missing", "lowstate_missing"],
            None,
            None,
            None,
            2,
            1,
        )
        self.assertEqual(status.blockers, ("lowcmd_missing", "lowstate_missing"))
        with self.assertRaises(ValueError):
            SessionStatus(ControlState.MONITOR, (), None, None, None, -1, 0)
        with self.assertRaises(ValueError):
            SessionStatus(ControlState.MONITOR, (), None, None, None, 0, 0, -1)


if __name__ == "__main__":
    unittest.main()
