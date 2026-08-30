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
        for module in (
            "tracker_packet.py",
            "zmq_transport.py",
            "home.py",
            "transforms.py",
            "neutral.py",
            "virtual_bridge.py",
            "fixed_waist.py",
            "target_generator.py",
            "teleop.py",
            "teleop_log.py",
        ):
            self.assertIn(f"igris_pyroki/realtime/{module}", names)
        self.assertIn("igris_pyroki/gui/vr_neutral.py", names)

        metadata_name = next(
            name for name in names if name.endswith(".dist-info/METADATA")
        )
        entry_points_name = next(
            name for name in names if name.endswith(".dist-info/entry_points.txt")
        )
        with zipfile.ZipFile(wheels[0]) as archive:
            metadata = archive.read(metadata_name).decode("utf-8")
            entry_points = archive.read(entry_points_name).decode("utf-8")
        self.assertIn('Requires-Dist: viser<2,>=1.1.0; extra == "vr"', metadata)
        self.assertIn('Requires-Dist: pyzmq<28,>=26; extra == "vr"', metadata)
        self.assertIn("igris-vr-virtual-bridge = igris_pyroki.cli:vr_virtual_bridge", entry_points)
        self.assertIn("igris-vr-neutral-viser = igris_pyroki.cli:vr_neutral_viser", entry_points)


if __name__ == "__main__":
    unittest.main()
