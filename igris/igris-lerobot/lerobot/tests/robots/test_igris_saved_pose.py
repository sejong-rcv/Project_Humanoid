"""Offline-only saved-pose approach checks; no robot or DDS connection."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "examples/igris"))
import move_to_saved_pose as move  # noqa: E402

AXES = (0, 1, 2, *range(15, 29))
CONTRACT = SimpleNamespace(
    owned=AXES,
    action_indices=AXES,
    state_indices=AXES,
    fps=15,
    action=lambda values: np.asarray(values),
)
CFG = {
    "interpolation_delay": 0.8,
    "endpoint_velocity": "zero",
    "max_velocity": 3.5,
    "max_acceleration": 3.0,
    "max_jerk": 100.0,
    "max_action_step": 0.05,
    "start_tolerance": 0.1,
    "max_tracking_error": 0.15,
    "tracking_error_gate": False,
    "boundary_policy": "project",
}


class SavedPose(unittest.TestCase):
    def test_episode_target_uses_first_action_with_contract_mapping(self):
        action = np.zeros(31)
        state = np.zeros(31)
        action[28], state[28] = -0.5570031404495239, -0.49273985624313354
        contract = SimpleNamespace(
            owned=AXES,
            action_indices=tuple(reversed(AXES)),
            state_indices=AXES,
            fps=15,
            action=lambda values: np.asarray(values)[::-1],
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "episode.json"
            path.write_text(
                json.dumps(
                    {
                        "episode": 5,
                        "rows": {
                            "episode_index": [5, 5],
                            "timestamp": [0, 1 / 15],
                            "action": [action[list(contract.action_indices)].tolist()] * 2,
                            "observation.state": [state[list(AXES)].tolist()] * 2,
                        },
                    }
                )
            )
            pose = move.load_episode_pose(path, contract)
            np.testing.assert_array_equal(pose[list(AXES)], action[list(AXES)])
            payload, goal = move.approach(state, pose, contract, AXES, 8, 3)
            np.testing.assert_array_equal(goal[list(AXES)], action[list(AXES)])
            np.testing.assert_array_equal(
                payload["rows"]["action"][-1], action[list(contract.action_indices)]
            )

    def test_arrival_uses_feedback_not_just_completed_commands(self):
        goal = np.zeros(31)
        goal[28] = -0.5570031404495239
        measured = goal.copy()
        measured[28] = -0.4386363625526428
        row = {"q": goal.tolist(), "measured_q": measured.tolist(), "at": 12.6, "lowstate_age": 0.002}
        report = move.arrival_report(row, goal, AXES, 0.1)
        self.assertEqual(report["command_error_rad"], 0)
        self.assertFalse(report["measured_within_start_tolerance"])
        self.assertAlmostEqual(report["measured_error_rad"], 0.1183667778968811)
        self.assertEqual(report["worst_joint"], "right_wrist_pitch")
        measured[28] = goal[28] + 0.081
        row["measured_q"] = measured.tolist()
        self.assertTrue(move.arrival_report(row, goal, AXES, 0.1)["measured_within_start_tolerance"])
        row["q"][28] += 0.02
        self.assertFalse(move.arrival_report(row, goal, AXES, 0.1)["command_reached_goal"])

    def test_approach_starts_at_measured_and_changes_only_owned(self):
        start, saved = np.zeros(31), np.full(31, 0.6)
        start[3:15], start[29:] = 0.2, -0.1
        payload, goal = move.approach(start, saved, CONTRACT, AXES, 8, 3)
        rows = payload["rows"]
        positions = np.asarray(rows["action"])
        np.testing.assert_array_equal(positions[0], start[list(AXES)])
        np.testing.assert_array_equal(positions[-1], saved[list(AXES)])
        self.assertTrue(np.all(np.diff(positions, axis=0) >= -1e-12))
        self.assertLess(np.max(abs(np.diff(positions, axis=0))), 0.05)
        np.testing.assert_array_equal(goal[3:15], start[3:15])
        np.testing.assert_array_equal(goal[29:], start[29:])
        np.testing.assert_allclose(np.diff(rows["timestamp"]), 1 / 15)

    def test_preflight_checks_entire_path_and_rejects_invalid_saved_pose(self):
        start, saved = np.zeros(31), np.zeros(31)
        saved[22] = 0.66
        limits = np.full(31, -2.0), np.full(31, 2.0)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "approach.json"
            payload, goal = move.approach(start, saved, CONTRACT, AXES, 8, 3)
            p.write_text(json.dumps(payload))
            result = move.preflight(p, start, goal, CONTRACT, AXES, limits, CFG)
            self.assertEqual(result["final_command_error_rad"], 0)
            self.assertGreater(result["samples"], 1200)
            goal[28] = -0.9
            with self.assertRaisesRegex(ValueError, "coupled"):
                move.preflight(p, start, goal, CONTRACT, AXES, limits, CFG)

    def test_saved_start_cannot_be_used_for_dds_and_invalid_duration_fails(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            move.arguments(
                [
                    "--pose-file",
                    "/pose",
                    "--initial-state",
                    "/start",
                    "--output-mode",
                    "dds",
                    "--pjs-provenance-confirmed",
                ]
            )
        for value in ("0", "-1", "nan", "inf"):
            with self.subTest(value=value), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                move.arguments(["--pose-file", "/pose", "--move-seconds", value])

    def test_pose_schema_and_offline_main_delegation(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "pose.json"
            valid = {"joint_names": move.joint_names(), "unit": "rad", "joint_q": [0.0] * 31}
            for change in ({"unit": "deg"}, {"joint_names": []}, {"joint_q": [float("nan")] * 31}):
                p.write_text(json.dumps(valid | change))
                with self.assertRaises(ValueError):
                    move.load_pose(p)
            p.write_text(json.dumps(valid))
            output = Path(tmp) / "new"

            def sent(_):
                replay = output / "replay"
                replay.mkdir()
                row = {"q": [0.0] * 31, "measured_q": [0.0] * 31, "at": 12.6, "lowstate_age": 0.0}
                (replay / "commands.jsonl").write_text(json.dumps(row) + "\n")
                return {}

            with (
                patch.object(move, "read_start", side_effect=AssertionError("offline must not connect")),
                patch.object(
                    move.sender,
                    "load_contract",
                    return_value=(CONTRACT, AXES, {}, (np.full(31, -2.0), np.full(31, 2.0))),
                ),
                patch.object(move.sender, "main", side_effect=sent) as sender_main,
                redirect_stdout(io.StringIO()),
            ):
                move.main(["--pose-file", str(p), "--initial-state", str(p), "--output-dir", str(output)])
            forwarded = sender_main.call_args.args[0]
            self.assertEqual(forwarded[-1], str(output / "replay"))
            self.assertTrue((output / "approach.json").is_file())
            plan = json.loads((output / "plan.json").read_text())
            self.assertEqual(plan["preflight"]["final_command_error_rad"], 0)
            report = json.loads((output / "arrival.json").read_text())
            self.assertTrue(report["measured_within_start_tolerance"])
            self.assertEqual(report["feedback_source"], "ideal_offline")

    def test_episode_start_cli_and_exclusive_target(self):
        args, cfg, _ = move.arguments(["--episode-start"])
        self.assertTrue(args.episode_start)
        self.assertEqual(cfg["input_mode"], "episode")
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            move.arguments(["--episode-start", "--pose-file", "/pose"])

    def test_interruption_cancels_following_rollout_even_after_pose_was_reached(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pose.json"
            path.write_text(json.dumps({"joint_names": move.joint_names(), "joint_q": [0.0] * 31}))
            output = Path(tmp) / "out"
            with (
                patch.object(move.sender, "load_contract", return_value=(CONTRACT, AXES, {}, None)),
                patch.object(move, "preflight", return_value={"duration_s": 12.6}),
                patch.object(move.sender, "main", return_value={"termination_reason": "operator_interrupt"}),
                redirect_stdout(io.StringIO()),
                self.assertRaises(KeyboardInterrupt),
            ):
                move.main(
                    ["--pose-file", str(path), "--initial-state", str(path), "--output-dir", str(output)]
                )
            self.assertFalse((output / "arrival.json").exists())

    def test_main_rejects_incomplete_measured_arrival_after_successful_sender(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pose.json"
            goal = np.zeros(31)
            goal[28] = -0.55
            path.write_text(json.dumps({"joint_names": move.joint_names(), "joint_q": goal.tolist()}))
            output = Path(tmp) / "out"

            def sent(_):
                measured = goal.copy()
                measured[28] = -0.43
                row = {"q": goal.tolist(), "measured_q": measured.tolist(), "at": 12.6, "lowstate_age": 0.001}
                (output / "replay").mkdir()
                (output / "replay/commands.jsonl").write_text(json.dumps(row) + "\n")
                return {}

            with (
                patch.object(move, "read_start", side_effect=AssertionError("offline must not connect")),
                patch.object(
                    move.sender,
                    "load_contract",
                    return_value=(
                        CONTRACT,
                        AXES,
                        {},
                        (np.full(31, -2.0), np.full(31, 2.0)),
                    ),
                ),
                patch.object(move.sender, "main", side_effect=sent),
                redirect_stdout(io.StringIO()),
                self.assertRaisesRegex(RuntimeError, "measured arrival failed.*right_wrist_pitch"),
            ):
                move.main(
                    ["--pose-file", str(path), "--initial-state", str(path), "--output-dir", str(output)]
                )
            report = json.loads((output / "arrival.json").read_text())
            self.assertTrue(report["command_reached_goal"])
            self.assertFalse(report["measured_within_start_tolerance"])


if __name__ == "__main__":
    unittest.main()
