import argparse
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools/run_igris_core_calibration_pilot.py"
SPEC = importlib.util.spec_from_file_location("run_igris_core_calibration_pilot", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class PilotContractTests(unittest.TestCase):
    def test_plan_uses_home_duration_and_two_reviewed_routes(self):
        plan = MODULE.load_live_plan()
        self.assertEqual([p["source_id"] for p in plan["poses"]], ["search_057", "search_060"])
        self.assertGreater(plan["poses"][0]["duration_s"], 20)
        self.assertGreater(plan["poses"][1]["duration_s"], 6)
        self.assertTrue(all(p["reviewed_route"]["passes"] for p in plan["poses"]))

    def test_live_flags_require_hoist_and_feed(self):
        args = argparse.Namespace(execute_authorized=True, physical_ready=True, hoist_confirmed=False, feed_dir=None)
        with self.assertRaisesRegex(ValueError, "hoist-confirmed"):
            MODULE.require_live_flags(args)
        args.hoist_confirmed = True
        with self.assertRaisesRegex(ValueError, "feed-dir"):
            MODULE.require_live_flags(args)

    def test_capture_quality_rejects_low_corner_median(self):
        with tempfile.TemporaryDirectory() as directory:
            captures = []
            for i, corners in enumerate((14, 8, 8)):
                path = Path(directory) / str(i)
                path.mkdir()
                record = {
                    "detection": {"corner_count": corners},
                    "board_pose": {"reprojection_rms_px": 0.5},
                    "observation": {"camera_source_sec": 10, "camera_source_nanosec": i * 250_000_000},
                }
                (path / "metadata.json").write_text(json.dumps(record))
                captures.append({"path": str(path)})
            quality = MODULE.evaluate_captures(captures, 12, 1.5)
            self.assertFalse(quality["visibility_qualified"])


if __name__ == "__main__":
    unittest.main()
