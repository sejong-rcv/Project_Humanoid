from __future__ import annotations

import unittest
import zipfile
from pathlib import Path


class WheelContentTest(unittest.TestCase):
    def test_wheel_contains_complete_robot_resources(self) -> None:
        wheels = tuple(Path("dist").glob("igris_pyroki-*.whl"))
        self.assertEqual(len(wheels), 1, "build exactly one wheel before this test")
        with zipfile.ZipFile(wheels[0]) as archive:
            names = set(archive.namelist())
        self.assertIn("igris_pyroki/data/default_pose.json", names)
        self.assertIn(
            "igris_pyroki/data/igris_c_description/urdf/igris_c_rcv_hand_pelvis.urdf",
            names,
        )
        self.assertIn(
            "igris_pyroki/data/igris_c_description/package.xml", names
        )
        self.assertEqual(sum(name.endswith(".stl") for name in names), 108)


if __name__ == "__main__":
    unittest.main()
