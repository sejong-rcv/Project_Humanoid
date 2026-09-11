from __future__ import annotations

import unittest

import numpy as np

from igris_ik import GmrTrajectory, Pose, UpperBodyTargets


class _ForwardIK:
    def forward(self, configuration):
        value = float(configuration.q_sdk[0])
        return UpperBodyTargets(
            left=Pose([value, 0.3, 0.2], [1.0, 0.0, 0.0, 0.0]),
            right=Pose([value, -0.3, 0.2], [1.0, 0.0, 0.0, 0.0]),
            head=Pose([value, 0.0, 0.5], [1.0, 0.0, 0.0, 0.0]),
        )


def _trajectory() -> GmrTrajectory:
    return GmrTrajectory(
        fps=1.0,
        root_pos=np.zeros((2, 3)),
        root_rot=np.tile([1.0, 0.0, 0.0, 0.0], (2, 1)),
        dof_pos=np.stack((np.zeros(31), np.ones(31))),
    )


class RealtimeSourceTest(unittest.TestCase):
    def test_slerp_uses_shortest_path_for_opposite_quaternion_signs(self) -> None:
        from igris_ik.realtime.source import slerp_wxyz

        quaternion = np.asarray([np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)])
        np.testing.assert_allclose(
            slerp_wxyz(quaternion, -quaternion, 0.5),
            quaternion,
            atol=1e-12,
        )

    def test_source_interpolates_pose_configuration_and_timestamps(self) -> None:
        from igris_ik.realtime.source import GmrTrackerSource

        source = GmrTrackerSource(_ForwardIK(), _trajectory(), tracker_hz=2.0)
        sample = source.sample(1, captured_at_s=123.0)

        np.testing.assert_allclose(sample.reference.q_sdk, np.full(31, 0.5))
        np.testing.assert_allclose(sample.targets.head.position, [0.5, 0.0, 0.5])
        self.assertIsNone(sample.targets.torso_yaw)
        self.assertEqual(sample.sequence, 1)
        self.assertEqual(sample.captured_at_s, 123.0)
        self.assertEqual(sample.motion_time_s, 0.5)
        self.assertEqual(source.sample_count, 4)
        self.assertEqual(source.duration_s, 2.0)

    def test_source_holds_final_frame_until_recorded_duration(self) -> None:
        from igris_ik.realtime.source import GmrTrackerSource

        source = GmrTrackerSource(_ForwardIK(), _trajectory(), tracker_hz=2.0)
        sample = source.sample(3, captured_at_s=1.5)

        np.testing.assert_array_equal(sample.reference.q_sdk, np.ones(31))
        np.testing.assert_array_equal(sample.targets.left.position, [1.0, 0.3, 0.2])

    def test_source_rejects_invalid_rate_sequence_and_capture_time(self) -> None:
        from igris_ik.realtime.source import GmrTrackerSource

        with self.assertRaises(ValueError):
            GmrTrackerSource(_ForwardIK(), _trajectory(), tracker_hz=0.0)
        source = GmrTrackerSource(_ForwardIK(), _trajectory(), tracker_hz=2.0)
        for sequence, captured_at_s in ((-1, 0.0), (True, 0.0), (0, np.nan)):
            with self.subTest(sequence=sequence, captured_at_s=captured_at_s):
                with self.assertRaises(ValueError):
                    source.sample(sequence, captured_at_s)
        with self.assertRaises(IndexError):
            source.sample(source.sample_count, 0.0)


if __name__ == "__main__":
    unittest.main()
