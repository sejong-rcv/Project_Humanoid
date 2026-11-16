"""Correction history describes accepted targets, without driving a robot."""

import copy
import json
from pathlib import Path
import tempfile
import unittest
import urllib.request

from lerobot.robots.igris_c.act_correction_log import CorrectionLog, build_correction_snapshot
from lerobot.robots.igris_c.act_web import ActWebControl
from tests.robots.test_igris_group_projection import recorded_target


def recorded_correction(seq=1, generation=0):
    target, requested = recorded_target()
    target.cfg.update(velocity_limit_gate=False, acceleration_limit_gate=False, jerk_limit_gate=False)
    target.submit(seq, 10., 10., requested[target.axes], target.q, 10.)
    command = target.sample(10.01, target.q)
    payload = build_correction_snapshot(target, command, at=10.01,
                                        policy_id="bucheon17", generation=generation)
    return target, payload


class CorrectionHistory(unittest.TestCase):
    def test_recorded_elbow_correction_and_unchanged_waist_are_distinct_from_command(self):
        target, payload = recorded_correction()
        history = CorrectionLog()
        history.record(payload)
        view = history.snapshot()
        event = view["latest"]
        self.assertEqual(event["changed_axes"], [25])
        self.assertEqual(len(event["rows"]), 17)
        rows = {r["axis"]: r for r in event["rows"]}
        self.assertEqual(rows[25]["name"], "right_elbow_pitch")
        self.assertAlmostEqual(rows[25]["requested"], -2.00114369392395)
        self.assertEqual(rows[25]["corrected"], -1.98)
        self.assertAlmostEqual(rows[25]["delta"], .02114369392395)
        self.assertEqual(rows[0]["requested"], rows[0]["corrected"])
        self.assertEqual(rows[0]["delta"], 0.)
        self.assertNotEqual(rows[0]["command"], rows[0]["corrected"])
        self.assertEqual(rows[0]["trajectory_target"], rows[0]["corrected"])
        self.assertEqual(event["replan_status"], "applied")
        self.assertEqual(view["total_events"], 1)
        self.assertEqual([row["axis"] for row in view["events"][0]["rows"]], [25])
        saved = copy.deepcopy(event)
        target.goal[:] = 0.
        self.assertEqual(event, saved)

    def test_repeated_ticks_hold_and_normal_targets_do_not_flood_or_erase_history(self):
        _, payload = recorded_correction()
        history = CorrectionLog()
        for tick in range(100):
            history.record(payload | {"at": 10.01 + tick * .01})
        history.record(payload | {"holding": True, "replan_status": "stale_hold"})
        self.assertEqual(history.snapshot()["total_events"], 1)
        self.assertTrue(history.snapshot()["current"]["holding"])
        history.record(payload | {"policy_seq": 2, "projected": False, "rows": []})
        view = history.snapshot()
        self.assertEqual(view["latest"]["policy_seq"], 1)
        self.assertFalse(view["current"]["projected"])
        self.assertEqual(view["total_events"], 1)

    def test_generation_and_model_identity_and_capacity(self):
        _, payload = recorded_correction()
        history = CorrectionLog()
        for seq in range(35):
            history.record(payload | {"policy_seq": seq, "at": 10.01 + seq})
        history.record(payload | {"policy_seq": 34, "generation": 2})
        history.record(payload | {"policy_seq": 34, "generation": 2, "policy_id": "other"})
        view = history.snapshot()
        self.assertEqual(view["total_events"], 37)
        self.assertEqual(len(view["events"]), 30)
        self.assertEqual(view["events"][0]["id"], 37)
        self.assertEqual(view["events"][-1]["id"], 8)
        history.clear()
        self.assertEqual(history.snapshot()["total_events"], 0)
        self.assertIsNone(history.snapshot()["latest"])
        self.assertIsNone(history.snapshot()["current"])

    def test_rejected_plan_does_not_claim_corrected_goal_was_applied(self):
        target, _ = recorded_correction()
        requested = target.requested_goal.copy()
        requested[0] += .1
        target.cfg.update(velocity_limit_gate=True, max_velocity=.000001)
        target.derivative_limits[0] = .000001
        target.submit(2, 10.07, 10.07, requested[target.axes], target.q, 10.07)
        command = target.sample(10.07, target.q)
        self.assertEqual(target.replan_status, "rejected")
        payload = build_correction_snapshot(target, command, at=10.07, policy_id="bucheon17", generation=0)
        history = CorrectionLog()
        history.record(payload)
        event = history.snapshot()["latest"]
        self.assertEqual(event["replan_status"], "rejected")
        self.assertEqual(event["applied_seq"], 1)
        self.assertNotEqual(event["rows"][0]["trajectory_target"], event["rows"][0]["corrected"])

    def test_unaccepted_action_and_pre_policy_state_cannot_become_a_new_correction(self):
        target, payload = recorded_correction()
        history = CorrectionLog()
        history.record(payload)
        requested = target.requested_goal.copy()
        requested[25] = float("nan")
        with self.assertRaises(ValueError):
            target.submit(2, 10.07, 10.07, requested[target.axes], target.q, 10.07)
        history.record(build_correction_snapshot(target, target.q, at=10.07, policy_id="bucheon17", generation=0))
        self.assertEqual(history.snapshot()["total_events"], 1)
        fresh, _ = recorded_target()
        history.record(build_correction_snapshot(fresh, fresh.q, at=10.08, policy_id="bucheon17", generation=2))
        self.assertEqual(history.snapshot()["total_events"], 1)

    def test_exceeded_threshold_is_logged_once_and_current_warning_clears(self):
        target, _ = recorded_correction()
        requested = target.requested_goal.copy()
        requested[25] = -2.010964
        target.submit(2, 10.07, 10.07, requested[target.axes], target.q, 10.07)
        command = target.sample(10.07, target.q)
        payload = build_correction_snapshot(target, command, at=10.07, policy_id="bucheon17", generation=0)
        history = CorrectionLog()
        history.record(payload)
        history.record(payload)
        view = history.snapshot()
        self.assertEqual(view["total_events"], 1)
        warning = view["latest"]["correction_warnings"][0]
        self.assertEqual(warning["axis"], 25)
        self.assertAlmostEqual(warning["correction_rad"], .030964)
        self.assertAlmostEqual(warning["threshold_rad"], .03)
        self.assertEqual(warning["corrected"], -1.98)
        self.assertEqual(view["current"]["correction_warnings"], [warning])
        self.assertEqual(view["events"][0]["correction_warnings"], [warning])
        requested[25] = -1.9
        target.submit(3, 10.14, 10.14, requested[target.axes], target.q, 10.14)
        command = target.sample(10.14, target.q)
        history.record(build_correction_snapshot(target, command, at=10.14, policy_id="bucheon17", generation=0))
        view = history.snapshot()
        self.assertEqual(view["current"]["correction_warnings"], [])
        self.assertEqual(view["latest"]["correction_warnings"], [warning])

    def test_fourteen_axis_policy_does_not_include_unowned_waist(self):
        target, _ = recorded_correction()
        target.axes = list(range(15, 29))
        payload = build_correction_snapshot(target, target.q, at=11., policy_id="arms14", generation=0)
        self.assertEqual([row["axis"] for row in payload["rows"]], list(range(15, 29)))

    def test_first_frame_deferred_goal_is_waiting_not_previous_applied_status(self):
        target, _ = recorded_correction()
        target.submit(2, 10.07, 10.07, target.requested_goal[target.axes], target.q, 10.07)
        target.entry_deferred, target.pending = target.pending, None
        payload = build_correction_snapshot(target, target.q, at=10.07, policy_id="bucheon17", generation=0)
        self.assertEqual(payload["replan_status"], "waiting")
        self.assertEqual(payload["applied_seq"], 1)


class CorrectionWeb(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        root = Path(self.folder.name)
        pose = root / "pose.json"
        pose.write_text('{"name":"fixture"}')
        cfg = dict(checkpoint="unused",device="cpu",input_mode="sample",output_mode="shadow",
                   pregrasp_pose=str(pose),web_port=0,web_host="127.0.0.1")
        policies = {"test":dict(name="fixture",status="ready",checkpoint="unused",pose_file=str(pose),
                                pose_name="fixture",images={})}
        self.web = ActWebControl(cfg,root,policies=policies)
        self.addCleanup(self.web.close)

    def test_http_reports_all_intermediate_events_without_browser_polling(self):
        _, payload = recorded_correction()
        for seq in range(5):
            self.web.update("policy", correction=payload | {"policy_seq":seq})
        with urllib.request.urlopen(self.web.url + "/status") as response:
            state = json.load(response)
        self.assertEqual(state["correction_log"]["total_events"],5)
        self.assertEqual([e["policy_seq"] for e in state["correction_log"]["events"]],[4,3,2,1,0])
        self.assertFalse(state["hardware_executed"])
        self.assertFalse(self.web.started.is_set())
        state["correction_log"]["latest"]["rows"][0]["requested"] = 99
        self.assertNotEqual(self.web.snapshot()["correction_log"]["latest"]["rows"][0]["requested"],99)

    def test_error_preserves_last_accepted_history_and_selection_clears_it(self):
        _, payload = recorded_correction()
        self.web.update("policy",correction=payload)
        self.web.update("error",error="projection correction exceeds limit")
        self.assertEqual(self.web.snapshot()["correction_log"]["total_events"],1)
        self.web.select_policy("test")
        self.assertEqual(self.web.snapshot()["correction_log"]["total_events"],0)


if __name__ == "__main__":
    unittest.main()
