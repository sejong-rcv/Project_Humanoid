from __future__ import annotations

import unittest

from igris_pyroki import Pose, UpperBodyPoses


class UpperBodyTypesTest(unittest.TestCase):
    def test_three_pose_record_requires_pose_values(self) -> None:
        pose = Pose([0, 0, 0], [1, 0, 0, 0])
        targets = UpperBodyPoses(torso=pose, left=pose, right=pose)
        self.assertIs(targets.torso, pose)
        with self.assertRaises(ValueError):
            UpperBodyPoses(torso=pose, left=pose, right=[0, 0, 0])  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
