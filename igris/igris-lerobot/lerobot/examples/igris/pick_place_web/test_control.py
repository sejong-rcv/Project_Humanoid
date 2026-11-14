"""Offline checks against the real remote ACT classes; no DDS or cameras opened."""

import json
import os
from pathlib import Path
import queue
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace

import numpy as np

ROOT = Path(os.environ.get("IGRIS_LEROBOT_ROOT", str(Path(__file__).resolve().parents[3])))
if not (ROOT / "src/lerobot/robots/igris_c/act_pregrasp.py").is_file():
    raise unittest.SkipTest("IGRIS ACT source is missing from the selected checkout")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "examples/igris"))
from lerobot.robots.igris_c.act_direct import InterpolatedTarget
from lerobot.robots.igris_c.act_pregrasp import PreGraspReset, UPPER_BODY
from lerobot.robots.igris_c.act_web import ActWebControl, PAGE
from lerobot.robots.igris_c.igris_c import joint_names
from .control import guarded_reset_class, guarded_web_class, overlay_page
from .launch import verify_upstream


def make_target(initial):
    cfg = {"start_tolerance": 0.1, "max_action_step": 0.05, "max_tracking_error": 0.15,
           "tracking_error_gate": False, "interpolation_delay": 0.35,
           "max_velocity": 0.5, "max_acceleration": 1.0, "max_jerk": 100.0}
    contract = SimpleNamespace(owned=tuple(UPPER_BODY), fps=15, images={})
    return InterpolatedTarget(initial, contract, contract.owned,
                              (np.full(31, -3.), np.full(31, 3.)), cfg)


class Controls(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.folder = Path(self.directory.name)
        self.pose = self.folder / "pose.json"
        self.positions = np.zeros(17)
        self.positions[0] = -0.3
        self.pose.write_text(json.dumps({
            "schema": "igris-init-pose-v1", "coordinate_space": "joint", "unit": "rad",
            "name": "test training frame 0",
            "joint_names": [joint_names()[i].replace("left_", "l_").replace("right_", "r_") for i in UPPER_BODY],
            "positions": self.positions.tolist(),
        }))

    def reset(self):
        target = make_target(np.zeros(31))
        goal = np.zeros(31)
        goal[0] = 0.1
        target.curve.retarget(0., goal, 1.)
        return guarded_reset_class(PreGraspReset)(target, self.pose, np.full(31, 10.), np.full(31, 2.), execute=False)

    def paused(self):
        reset = self.reset()
        self.assertTrue(reset.key("p", 0.35, 0.35))
        for now in np.arange(0.35, 2.02, 0.01):
            reset.sample(float(now), reset.q)
        self.assertEqual(reset.phase, "paused")
        return reset

    def web(self):
        cfg = dict(checkpoint=str(self.folder), device="cuda", input_mode="sample", output_mode="shadow",
                   pregrasp_pose=str(self.pose), web_port=0, web_host="127.0.0.1")
        policies = {name: dict(name=name, checkpoint=str(self.folder), pose_file=str(self.pose), pose_name=name,
                               images={"head_cam": [480, 640, 3]}, status="unloaded", pid=None)
                    for name in ("pick_60", "place_60", "pick_200", "place_200")}
        web = guarded_web_class(ActWebControl)(cfg, self.folder, policies=policies)
        self.addCleanup(web.close)
        web.update("idle")
        return web

    def ready_web(self):
        web = self.web()
        for name in web.policies:
            web.set_resident(name, dict(status="ready", pid=123, error=None))
        return web

    def test_startup_preloads_four_models_without_start_or_robot_commands(self):
        web = self.web()
        requested = [web.model_requests.get_nowait() for _ in range(4)]
        self.assertEqual({key for action, key in requested if action == "load"}, set(web.policies))
        self.assertFalse(web.started.is_set())
        self.assertEqual(web.snapshot()["dds_writes"], 0)
        self.assertFalse(web.snapshot()["hardware_executed"])
        web.update("idle")
        with self.assertRaises(queue.Empty):
            web.model_requests.get_nowait()

    def test_pause_brakes_then_holds_without_init_pose_or_gain_change(self):
        reset = self.paused()
        q = reset.q.copy()
        self.assertNotAlmostEqual(q[0], self.positions[0])
        for now in (3., 10., 100.):
            command, kp, kd = reset.sample(now, q)
            np.testing.assert_array_equal(command, q)
            np.testing.assert_array_equal(kp, np.full(31, 10.))
            np.testing.assert_array_equal(kd, np.full(31, 2.))
        self.assertEqual([event["phase"] for event in reset.events], ["braking", "paused"])

    def test_initial_pose_does_not_auto_resume_on_upstream_space(self):
        reset = self.reset()
        reset.transition("ready_gains", 0.)
        reset.sample(.5, reset.q)
        end = reset.curve.start_s + reset.curve.duration_s
        reset.sample(end, reset.goal)
        reset.sample(end + .1, reset.goal)
        reset.sample(end + .4, reset.goal)
        self.assertEqual(reset.phase, "waiting")
        np.testing.assert_array_equal(reset.q[UPPER_BODY], self.positions)
        self.assertFalse(reset.key("space", end + .5, end + .5))
        self.assertEqual(reset.phase, "waiting")
        reset.key("r", end + .6, end + .6)
        self.assertEqual(reset.phase, "restore_gains")

    def test_explicit_move_first_from_pause_is_required_to_move(self):
        reset = self.paused()
        reset.key("i", 2.1, 2.1)
        self.assertEqual(reset.phase, "ready_gains")
        reset.sample(2.61, reset.q)
        self.assertEqual(reset.phase, "moving")
        np.testing.assert_array_equal(reset.goal[UPPER_BODY], self.positions)

    def test_resume_from_hold_preserves_gains_before_fresh_generation(self):
        reset = self.paused()
        reset.key("r", 2.1, 2.1)
        self.assertEqual(reset.phase, "restore_gains")
        _, kp, kd = reset.sample(2.3, reset.q)
        np.testing.assert_array_equal(kp, np.full(31, 10.))
        np.testing.assert_array_equal(kd, np.full(31, 2.))
        reset.sample(2.61, reset.q)
        self.assertEqual(reset.phase, "resuming")

    def test_stale_resume_or_move_click_cannot_change_pause(self):
        reset = self.paused()
        reset.key("r", 0., 3.)
        reset.key("i", 0., 3.)
        self.assertEqual(reset.phase, "paused")

    def test_move_first_launch_is_distinct_from_current_pose_inference(self):
        web = self.ready_web()
        self.assertIn("move_first", web.actions())
        web.command("move_first")
        self.assertTrue(web.started.is_set())
        self.assertEqual(web.requested_start_mode, "first_frame")
        with self.assertRaises(RuntimeError):
            web.select_policy("place_60")
        web.finish_run({"error": None})
        web.command("start")
        self.assertEqual(web.requested_start_mode, "inference")

    def test_pause_ui_requires_explicit_resume_or_first_pose_command(self):
        web = self.ready_web()
        web.keys = queue.SimpleQueue()
        web.started.set()
        web.update("paused")
        self.assertEqual(web.actions(), ["resume", "move_first", "stop", "shutdown"])
        web.command("resume")
        self.assertEqual(web.keys.get_nowait()[0], "r")
        self.assertNotIn("resume", web.actions())

    def held_web(self):
        web = self.ready_web()
        web.keys = queue.SimpleQueue()
        web.started.set()
        web.policies["pick_60"]["status"] = "active"
        web.update("paused", dds_writes=1234, command_count=1234, hardware_executed=True)
        return web

    def test_held_model_switch_preserves_sender_and_requires_explicit_motion(self):
        web = self.held_web()
        prepared = []
        lock_available = []
        def prepare(policy_id):
            def inspect_lock():
                acquired = web.lock.acquire(blocking=False)
                lock_available.append(acquired)
                if acquired:
                    web.lock.release()
            thread = threading.Thread(target=inspect_lock)
            thread.start()
            thread.join(timeout=1)
            prepared.append(policy_id)
        web.prepare_policy_switch = prepare
        self.assertTrue(web.snapshot()["can_select"])
        self.assertEqual(set(web.snapshot()["switch_supported"]), set(web.policies))
        self.assertEqual(web.model_actions(web.policies["place_60"]), [])
        web.select_policy("place_60")
        self.assertEqual(prepared, ["place_60"])
        self.assertEqual(lock_available, [True])
        self.assertEqual(web.state["policy_id"], "pick_60")
        self.assertEqual(web.actions(), ["stop", "shutdown"])
        self.assertFalse(web.snapshot()["can_select"])
        self.assertTrue(web.keys.empty())
        self.assertTrue(web.complete_policy_switch("place_60"))
        self.assertEqual(web.state["policy_id"], "place_60")
        self.assertEqual(web.policies["pick_60"]["status"], "ready")
        self.assertEqual(web.policies["place_60"]["status"], "active")
        self.assertEqual(web.state["phase"], "paused")
        self.assertEqual(web.state["dds_writes"], 1234)
        self.assertEqual(web.state["command_count"], 1234)
        self.assertTrue(web.started.is_set())
        self.assertTrue(web.state["hardware_executed"])
        self.assertTrue(web.keys.empty())
        web.command("move_first")
        self.assertEqual(web.keys.get_nowait()[0], "i")

    def test_switched_model_cannot_resume_until_first_pose_arrival(self):
        web = self.held_web()
        web.prepare_policy_switch = lambda key: None
        web.select_policy("place_60")
        web.complete_policy_switch("place_60")
        self.assertEqual(web.actions(), ["move_first", "stop", "shutdown"])
        self.assertTrue(web.snapshot()["switch_needs_first_pose"])
        with self.assertRaises(RuntimeError):
            web.command("resume")
        self.assertTrue(web.keys.empty())
        self.assertEqual(web.state["dds_writes"], 1234)
        web.command("move_first")
        self.assertEqual(web.keys.get_nowait()[0], "i")
        for phase in ("ready_gains", "moving", "settling"):
            web.update(phase)
            self.assertTrue(web.snapshot()["switch_needs_first_pose"])
            self.assertNotIn("resume", web.actions())
        web.update("waiting")
        self.assertFalse(web.snapshot()["switch_needs_first_pose"])
        self.assertIn("resume", web.actions())
        web.command("resume")
        self.assertEqual(web.keys.get_nowait()[0], "r")
        web.update("policy")
        web.update("paused")
        self.assertIn("resume", web.actions())

    def test_cold_select_and_current_held_selection_do_not_start_motion(self):
        web = self.ready_web()
        web.select_policy("place_60")
        self.assertEqual(web.state["policy_id"], "place_60")
        self.assertFalse(web.started.is_set())
        self.assertIsNone(web.snapshot()["switch_supported"])
        held = self.held_web()
        prepared = []
        held.prepare_policy_switch = prepared.append
        held.select_policy("pick_60")
        self.assertEqual(prepared, [])
        self.assertIsNone(held.pending)
        self.assertTrue(held.keys.empty())

    def test_failed_switch_keeps_previous_policy_and_hold(self):
        web = self.held_web()
        web.prepare_policy_switch = lambda key: None
        web.select_policy("place_200")
        self.assertTrue(web.complete_policy_switch("place_200", error="resident unavailable"))
        self.assertEqual(web.state["policy_id"], "pick_60")
        self.assertEqual(web.state["phase"], "paused")
        self.assertTrue(web.started.is_set())
        self.assertEqual(web.state["dds_writes"], 1234)
        self.assertIn("resident unavailable", web.state["error"])
        self.assertIsNone(web.pending)
        self.assertTrue(web.keys.empty())

    def test_prepare_failure_does_not_leave_controls_pending(self):
        web = self.held_web()
        def failed(key):
            raise ValueError("incompatible action order")
        web.prepare_policy_switch = failed
        with self.assertRaisesRegex(ValueError, "incompatible action order"):
            web.select_policy("place_60")
        self.assertIsNone(web.pending)
        self.assertEqual(web.state["policy_id"], "pick_60")
        self.assertTrue(web.started.is_set())
        self.assertTrue(web.keys.empty())

    def test_live_switch_rejects_unknown_unready_and_unsupported_policy(self):
        web = self.held_web()
        web.prepare_policy_switch = lambda key: None
        web.policies["unrelated"] = dict(web.policies["pick_60"])
        with self.assertRaises(ValueError):
            web.select_policy("absent")
        with self.assertRaises(RuntimeError):
            web.select_policy("unrelated")
        web.policies["place_60"]["status"] = "loading"
        with self.assertRaises(RuntimeError):
            web.select_policy("place_60")
        self.assertIsNone(web.pending)
        self.assertTrue(web.keys.empty())

    def test_switch_cannot_race_another_selection_or_explicit_stop(self):
        web = self.held_web()
        web.prepare_policy_switch = lambda key: None
        web.select_policy("place_60")
        with self.assertRaises(RuntimeError):
            web.select_policy("place_200")
        with self.assertRaises(RuntimeError):
            web.command("resume")
        self.assertFalse(web.complete_policy_switch("place_200"))
        web.command("stop")
        self.assertTrue(web.stopped.is_set())
        self.assertFalse(web.complete_policy_switch("place_60"))
        self.assertEqual(web.state["policy_id"], "pick_60")
        self.assertEqual(web.state["dds_writes"], 1234)

    def test_waiting_allows_switch_only_with_live_runner_preparation(self):
        web = self.held_web()
        web.update("waiting")
        self.assertFalse(web.snapshot()["can_select"])
        web.prepare_policy_switch = lambda key: None
        self.assertTrue(web.snapshot()["can_select"])
        web.select_policy("place_60")
        self.assertTrue(web.complete_policy_switch("place_60"))
        self.assertEqual(web.state["phase"], "paused")
        web.finish_run({"error": None})
        self.assertIsNone(web.prepare_policy_switch)
        self.assertIsNone(web.policy_switch_pending)

    def test_page_distinguishes_pause_from_saved_pose_and_keeps_original_unchanged(self):
        changed = overlay_page(PAGE)
        self.assertIn('data-action="move_first"', changed)
        self.assertIn("추론 정지 · 파지 자세 유지", changed)
        self.assertIn("제어 종료 (송신 중단)", changed)
        self.assertIn("Pick 완료", changed)
        self.assertIn("switch_supported", changed)
        self.assertNotIn("일시정지 → Init Pose", changed)
        self.assertNotIn('data-action="move_first"', PAGE)
        with self.assertRaises(RuntimeError):
            overlay_page("unreviewed markup")

    def test_reviewed_upstream_matches_remote_files(self):
        manifest = json.loads(Path(__file__).with_name("upstream_sha256.json").read_text())
        self.assertEqual(verify_upstream(ROOT, manifest), manifest)


if __name__ == "__main__":
    unittest.main()
