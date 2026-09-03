from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import pytest

pytest.importorskip("build", reason="pip install build to check the wheel contents")


class WheelContentTest(unittest.TestCase):
    def test_wheel_contains_complete_robot_resources(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            # --no-isolation reuses this environment's setuptools instead of downloading one.
            subprocess.run(
                [sys.executable, "-m", "build", "--wheel", "--no-isolation",
                 "--outdir", directory, "."],
                check=True,
                capture_output=True,
                text=True,
            )
            wheels = tuple(Path(directory).glob("igris_ik-*.whl"))
            self.assertEqual(len(wheels), 1, wheels)
            with zipfile.ZipFile(wheels[0]) as archive:
                names = set(archive.namelist())
        self.assertIn("igris_ik/data/default_pose.json", names)
        self.assertIn("igris_ik/data/curobo/igris_c_rcv_hand_pelvis.yml", names)
        self.assertIn(
            "igris_ik/data/igris_c_description/urdf/igris_c_rcv_hand_pelvis.urdf",
            names,
        )
        self.assertIn("igris_ik/data/igris_c_description/package.xml", names)
        self.assertEqual(sum(name.endswith(".stl") for name in names), 108)


if __name__ == "__main__":
    unittest.main()
