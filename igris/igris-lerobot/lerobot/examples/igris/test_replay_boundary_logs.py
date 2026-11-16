"""Behavioral tests of offline replay timing and tracking assumptions."""

import unittest

import yaml

from replay_boundary_logs import replay_window


def bundle():
    cfg = {
        "boundary_policy": "project", "start_tolerance": 0.4,
        "max_action_step": 1.5, "max_tracking_error": 0.05,
        "tracking_error_gate": True, "interpolation_delay": 0.8,
        "endpoint_velocity": "zero", "max_velocity": 0.5,
        "max_acceleration": 1.0, "max_jerk": 100.0,
        "velocity_limit_gate": False, "acceleration_limit_gate": False,
        "jerk_limit_gate": False, "policy_stale_behavior": "hold",
    }
    rows, timings = [], {}
    for tick in range(201):
        now = 1 + tick * 0.01
        seq = tick // 7
        observed = 0.98 + seq * 0.07
        q = [0.0] * 31
        requested = q.copy()
        requested[0] = 0.2 if seq else 0.0
        rows.append({
            "at": now, "elapsed_s": now, "q": q, "measured_q": q,
            "policy_target": requested, "requested_policy_target": requested,
            "policy_seq": seq, "policy_generation": 2,
            "policy_age": now - observed, "control_phase": "policy",
            "target_projection_fraction": 1.0, "replan_rejections": 0,
        })
        timings[f"2:{seq}"] = {"observed": observed, "finished": observed + 0.005}
    window = {"id": "synthetic", "run": "example", "start_s": 1.0, "end_s": 3.0, "warmup_s": 0.0}
    return {
        "owned": [0, 1, 2, *range(15, 29)], "fps": 15,
        "controller_params_yaml": yaml.safe_dump({"igris_c_param_server": {"ros__parameters": {
            "position_min": [-2.0] * 31, "position_max": [2.0] * 31,
        }}}),
        "runs": {"example": {
            "config": cfg, "rows": rows, "timings": timings, "source_commands_sha256": "synthetic",
        }},
        "windows": [window],
    }, window


class ReplayBehavior(unittest.TestCase):
    def test_ideal_tracking_moves_and_static_recorded_feedback_stops(self):
        data, window = bundle()
        ideal, trace = replay_window(data, window, "ideal", {})
        self.assertIsNone(ideal["failure"])
        self.assertEqual(ideal["completed_commands"], 201)
        self.assertGreater(ideal["yaw_span_rad"], 0.19)
        self.assertEqual(ideal["submitted_results"], 28)
        self.assertLess(max(row["tracking_error_rad"] for row in trace), 0.01)
        recorded, _ = replay_window(data, window, "recorded", {})
        self.assertIn("tracking error", recorded["failure"]["message"])
        self.assertLess(recorded["completed_commands"], 201)

    def test_mixed_control_phase_cannot_be_misrepresented_as_policy(self):
        data, window = bundle()
        data["runs"]["example"]["rows"][30]["control_phase"] = "waiting"
        with self.assertRaisesRegex(ValueError, "policy-only"):
            replay_window(data, window, "ideal", {})

    def test_new_projection_logs_accept_null_legacy_fraction(self):
        data, window = bundle()
        for row in data["runs"]["example"]["rows"]:
            row["target_projection_fraction"] = None
            row["target_projected"] = False
            row["correction_axes"] = []
            row["max_correction_rad"] = 0.0
        result, trace = replay_window(data, window, "ideal", {})
        self.assertIsNone(result["failure"])
        self.assertEqual(result["completed_commands"], 201)
        self.assertGreater(result["yaw_span_rad"], 0.19)
        self.assertIsInstance(trace[0]["target_projected"], bool)


if __name__ == "__main__":
    unittest.main()
