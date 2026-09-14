from __future__ import annotations

import unittest

from igris_ik import Pose
from igris_ik.workspace import FixedWaistWorkspace
from tests.cuda import CUDA_AVAILABLE


def wrist_goals(left, right):
    from igris_ik.assets import hand_tool_transforms
    from igris_ik._rigid import compose_pose as compose
    from scipy.spatial.transform import Rotation
    return [compose(p, Pose(t[:3, 3], Rotation.from_matrix(t[:3, :3]).as_quat()[[3, 0, 1, 2]]))
            for p, t in zip((left, right), hand_tool_transforms())]


class WorkspaceTest(unittest.TestCase):
    def test_reach_shell_matches_the_shoulder_to_hand_chain(self) -> None:
        # 0.52 m is the shoulder-to-wrist_connector chain length (about 0.49 m) plus a margin.
        for side, config in FixedWaistWorkspace.igris_default().sides.items():
            with self.subTest(side=side):
                self.assertAlmostEqual(config.max_radius_m, 0.52)

    @unittest.skipUnless(CUDA_AVAILABLE, "CUDA required")
    def test_default_fk_targets_are_accepted(self) -> None:
        from igris_ik.ik import UpperBodyIK

        ik = UpperBodyIK()
        targets = ik.forward(ik.default_configuration())
        result = FixedWaistWorkspace.igris_default().check(targets.left, targets.right)
        self.assertTrue(result.accepted, result.reasons)

    def test_far_left_target_has_side_specific_reason(self) -> None:
        workspace = FixedWaistWorkspace.igris_default()
        result = workspace.check(*wrist_goals(
            Pose([2.0, 0.2, 0.0], [1.0, 0.0, 0.0, 0.0]),
            Pose([0.0, -0.3, 0.0], [1.0, 0.0, 0.0, 0.0]),
        ))
        self.assertFalse(result.accepted)
        self.assertIn("left_workspace_max_radius", result.reasons)

    def test_cross_body_targets_are_rejected_by_side_bounds(self) -> None:
        workspace = FixedWaistWorkspace.igris_default()
        result = workspace.check(*wrist_goals(
            Pose([0.1, -0.2, 0.1], [1.0, 0.0, 0.0, 0.0]),
            Pose([0.1, 0.2, 0.1], [1.0, 0.0, 0.0, 0.0]),
        ))
        self.assertIn("left_workspace_y_min", result.reasons)
        self.assertIn("right_workspace_y_max", result.reasons)


if __name__ == "__main__":
    unittest.main()
