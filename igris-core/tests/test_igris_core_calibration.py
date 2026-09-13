import argparse
import importlib.util
import json
from pathlib import Path
import tempfile
import threading
import tomllib
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools/run_igris_core_calibration.py"
SPEC = importlib.util.spec_from_file_location("run_igris_core_calibration", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class IgrisCoreCalibrationContractTests(unittest.TestCase):
    def test_calibration_profile_preserves_non_left_wrist_parallel_targets(self):
        with MODULE.DEFAULT_CONFIG.open("rb") as stream:
            config = tomllib.load(stream)
        self.assertEqual(config["motion"]["kinematic_modes"], [0, 0, 0, 1, 0])
        self.assertEqual(config["motion"]["gain_profile"], "manufacturer")

    def test_calibration_uses_the_stable_bilateral_arm_gain_preset(self):
        self.assertIs(MODULE.CALIBRATION_GAINS, MODULE.STABLE_ARM_GAINS)
        self.assertEqual(
            MODULE.CALIBRATION_GAINS["l_wrist_roll"],
            {"kp": 90.0, "kd": 3.0},
        )
        self.assertEqual(
            MODULE.CALIBRATION_GAINS["r_wrist_roll"],
            {"kp": 90.0, "kd": 3.0},
        )

    def test_default_next_fit_pose_commands_only_left_arm_and_neck(self):
        pose, preflight = MODULE.load_pose(MODULE.PLAN, "left_info_05")
        self.assertEqual(preflight["split"], "fit")
        self.assertEqual(set(preflight["targets_rad"]), set(MODULE.MOVING_JOINTS))
        self.assertGreaterEqual(preflight["reviewed_route"]["minimum_gap_m"], 0.010)
        self.assertEqual(preflight["rendered_corners"], 24)
        self.assertFalse(preflight["prior_hardware_approved"])
        self.assertEqual(len(pose["joints_rad"]), 31)

    def test_excluded_pose_cannot_be_live_authorized(self):
        _, preflight = MODULE.load_pose(MODULE.PLAN, "left_info_02")
        args = argparse.Namespace(execute_authorized=True, physical_ready=True, feed_dir=Path("feed"))
        with self.assertRaisesRegex(ValueError, "excluded"):
            MODULE.require_live_flags(args, preflight)

    def test_failed_geometry_record_is_rejected(self):
        plan = json.loads(MODULE.PLAN.read_text())
        plan["presets"][0]["home_to_target"]["passes"] = False
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "plan.json"
            path.write_text(json.dumps(plan))
            with self.assertRaisesRegex(ValueError, "path is not accepted"):
                MODULE.load_pose(path, plan["presets"][0]["id"])

    def test_execute_requires_fresh_physical_confirmation_and_feed(self):
        _, preflight = MODULE.load_pose(MODULE.PLAN, "left_info_05")
        args = argparse.Namespace(execute_authorized=True, physical_ready=False, feed_dir=None)
        with self.assertRaisesRegex(ValueError, "physical-ready"):
            MODULE.require_live_flags(args, preflight)
        args.physical_ready = True
        with self.assertRaisesRegex(ValueError, "feed-dir"):
            MODULE.require_live_flags(args, preflight)

    def test_capture_worker_refreshes_expiring_camera_identity(self):
        class Calibration:
            calls = 0

            def refresh_identity(self):
                self.calls += 1

            def status(self):
                return {"binding_valid": True, "error": ""}

        class Session:
            calibration = Calibration()

        result = {"captures": []}
        with patch.object(MODULE, "read_rgbd_packet", side_effect=RuntimeError("stop")):
            MODULE._capture_worker(
                session=Session(),
                feed_dir=Path("feed"),
                count=1,
                deadline_s=1,
                stop=threading.Event(),
                result=result,
            )
        self.assertEqual(Session.calibration.calls, 1)
        self.assertTrue(result["capture_identity"]["binding_valid"])
        self.assertEqual(result["error"], "RuntimeError: stop")


if __name__ == "__main__":
    unittest.main()
