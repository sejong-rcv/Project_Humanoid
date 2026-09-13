import importlib.util
import math
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools/run_igris_core_calibration_bank.py"
SPEC = importlib.util.spec_from_file_location("run_igris_core_calibration_bank", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class BankRunnerTests(unittest.TestCase):
    def test_frozen_bank_has_fifteen_reviewed_home_round_trips(self):
        plan = MODULE.load_bank_plan()
        self.assertEqual(len(plan["poses"]), 15)
        self.assertEqual(
            [p["role"] for p in plan["poses"]].count("fit_primary"), 8
        )
        self.assertTrue(all(p["reviewed_home_route"]["passes"] for p in plan["poses"]))

    def test_summary_uses_explicit_pose_and_frame_denominators(self):
        poses = [{
            "quality": {
                "captured_frames": 3,
                "valid_frames": 2,
                "visibility_qualified": False,
                "endpoint_error_rate_pct": 10.0,
            }
        }]
        summary = MODULE.summary_for(poses)
        self.assertEqual(summary["planned_poses"], 15)
        self.assertEqual(summary["planned_frames"], 45)
        self.assertTrue(math.isclose(summary["pose_completion_rate"], 1 / 15))
        self.assertTrue(math.isclose(summary["frame_success_rate"], 2 / 45))


if __name__ == "__main__":
    unittest.main()
