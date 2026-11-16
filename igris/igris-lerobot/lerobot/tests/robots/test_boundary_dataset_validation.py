"""Check replay clock, safety classification, and guard accounting without DDS."""

import importlib.util
from pathlib import Path
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("boundary_dataset_validation", ROOT / "examples/igris/validate_boundary_dataset.py")
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


class DatasetReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = audit.load_runtime(ROOT)
        cls.limits = (np.full(31, -10.0), np.full(31, 10.0))
        cls.config = {
            "start_tolerance":0.4, "max_action_step":1.5, "max_tracking_error":0.3,
            "interpolation_delay":0.8, "max_velocity":0.5, "max_acceleration":1.0,
            "max_jerk":100.0, "velocity_limit_gate":False, "acceleration_limit_gate":False,
            "jerk_limit_gate":False, "tracking_error_gate":True,
            "boundary_policy":"project", "policy_stale_behavior":"hold", "endpoint_velocity":"zero",
        }

    def test_policy_events_arrive_between_independent_sender_ticks(self):
        schedule = list(audit.sender_schedule(np.arange(4) / 15, 0.2))
        arrivals = [(tick, arrived) for tick, _, arrived in schedule if arrived]
        self.assertEqual(arrivals, [(0, [0]), (7, [1]), (14, [2]), (20, [3])])
        self.assertEqual(len(schedule), 41)
        self.assertAlmostEqual(schedule[-1][1], 0.4)

    def test_boundary_points_fail_strict_polygon_validation(self):
        polygon = self.module.SafeSetPolygon("square", "waist", "joint", 1, 2,
            ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)), "test", 0.0)
        positions = np.zeros((3, 31))
        positions[1, 1] = 1.0
        positions[2, 2] = 1.01
        result = audit.positions_valid(positions, self.limits, [polygon])
        np.testing.assert_array_equal(result, [True, False, False])
        self.assertEqual(result.tolist(), [polygon.contains(q[[1, 2]]) for q in positions])

    def test_reference_replay_counts_ttl_hold_without_further_motion(self):
        action = np.zeros((4, 17))
        action[:, 0] = 0.05
        episode = {"episode":0, "timestamps":np.arange(4) / 15, "action":action,
                   "state":np.zeros_like(action)}
        result, trace = audit.replay_episode(self.module, episode, self.limits, self.config, "reference", 0.2)
        self.assertIsNone(result["fatal"])
        self.assertEqual(result["counts"]["accepted_policy_frames"], 4)
        self.assertEqual(result["counts"]["sender_ticks"], 41)
        self.assertGreaterEqual(result["counts"]["stale_holding_ticks"], 5)
        self.assertEqual(result["counts"]["stale_moving_ticks"], 0)
        self.assertEqual(result["counts"]["hold_events"], 1)
        self.assertEqual(result["counts"]["native_invalid_commands"], 0)
        self.assertGreater(trace["command"][-1, 0], 0.0)
        np.testing.assert_array_equal(trace["command"][-1], trace["command"][-2])

    def test_fatal_guard_stops_replay_instead_of_silently_skipping_input(self):
        action = np.zeros((2, 17))
        action[:, 0] = 1.0
        episode = {"episode":7, "timestamps":np.arange(2) / 15, "action":action,
                   "state":np.zeros_like(action)}
        result, trace = audit.replay_episode(self.module, episode, self.limits, self.config, "reference")
        self.assertEqual(result["fatal"]["source_frame"], 0)
        self.assertIn("start mismatch", result["fatal"]["message"])
        self.assertEqual(result["counts"]["fatal_episodes"], 1)
        self.assertEqual(len(trace["command"]), 0)


if __name__ == "__main__":
    unittest.main()
