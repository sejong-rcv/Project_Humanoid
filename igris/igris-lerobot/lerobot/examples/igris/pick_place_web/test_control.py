"""Offline checks against the real remote ACT classes; no DDS or cameras opened."""

import json
import os
from pathlib import Path
import queue
import sys
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
import yaml

ROOT = Path(os.environ.get("IGRIS_LEROBOT_ROOT", "/home/rcv/workspace/Project_Humanoid/igris/igris-lerobot/lerobot"))
if not (ROOT / "src/lerobot/robots/igris_c/act_pregrasp.py").is_file():
    raise unittest.SkipTest("Run this integration suite with the reviewed 4090 ACT runtime")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "examples/igris"))
from lerobot.robots.igris_c.act_direct import InterpolatedTarget
from lerobot.robots.igris_c.act_pregrasp import PreGraspReset, UPPER_BODY
from lerobot.robots.igris_c.act_web import ActWebControl, PAGE
from lerobot.robots.igris_c.igris_c import joint_names
from control import guarded_reset_class, guarded_web_class, overlay_page
from launch import install_overlay, verify_upstream
from lerobot.robots.igris_c import act_catalog
from run_act_direct import arguments as runner_arguments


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

    def web(self, *, manual=()):
        cfg = dict(checkpoint=str(self.folder), device="cuda", input_mode="sample", output_mode="shadow",
                   pregrasp_pose=str(self.pose), web_port=0, web_host="127.0.0.1")
        policies = {name: dict(name=name, checkpoint=str(self.folder), pose_file=str(self.pose), pose_name=name,
                               images={"head_cam": [480, 640, 3]}, status="unloaded", pid=None)
                    for name in ("pick60", "place60", "pick200", "place200", "head_wrist_tactile", "head_joint_tau")}
        for name in manual:
            policies[name]["preload"] = False
        web = guarded_web_class(ActWebControl)(cfg, self.folder, policies=policies)
        self.addCleanup(web.close)
        web.update("idle")
        return web

    def ready_web(self):
        web = self.web()
        for name in web.policies:
            web.set_resident(name, dict(status="ready", pid=123, error=None))
        return web

    def test_startup_preloads_all_models_without_start_or_robot_commands(self):
        web = self.web()
        requested = [web.model_requests.get_nowait() for _ in web.policies]
        self.assertEqual({key for action, key in requested if action == "load"}, set(web.policies))
        self.assertFalse(web.started.is_set())
        self.assertEqual(web.snapshot()["dds_writes"], 0)
        self.assertFalse(web.snapshot()["hardware_executed"])
        web.update("idle")
        with self.assertRaises(queue.Empty):
            web.model_requests.get_nowait()

    def test_manual_model_stays_unloaded_at_startup_and_can_be_loaded_explicitly(self):
        web = self.web(manual=("place200",))
        requested = [web.model_requests.get_nowait() for _ in range(len(web.policies) - 1)]
        self.assertEqual({key for action, key in requested if action == "load"}, set(web.policies) - {"place200"})
        with self.assertRaises(queue.Empty):
            web.model_requests.get_nowait()
        self.assertEqual(web.policies["place200"]["status"], "unloaded")
        self.assertEqual(web.model_actions(web.policies["place200"]), ["load"])
        web.manage_model("load", "place200")
        self.assertEqual(web.model_requests.get_nowait(), ("load", "place200"))
        self.assertEqual(web.policies["place200"]["status"], "loading")
        self.assertFalse(web.started.is_set())
        self.assertEqual(web.snapshot()["dds_writes"], 0)

    def overlay_app(self):
        app = SimpleNamespace(
            execute_run=lambda *args, **kwargs: None,
            policy_descriptor=lambda cfg, name: {"name": name},
            runner=SimpleNamespace(run=lambda *args, **kwargs: None, InterpolatedTarget=InterpolatedTarget,
                                   arguments=runner_arguments),
        )
        self.addCleanup(setattr, act_catalog, "MODEL_KEYS", act_catalog.MODEL_KEYS)
        install_overlay(app, SimpleNamespace(ActWebControl=ActWebControl, PAGE=PAGE),
                        SimpleNamespace(PreGraspReset=PreGraspReset))
        return app

    def test_catalog_preload_setting_reaches_web_descriptor(self):
        app = self.overlay_app()
        base = self.folder / "base.yaml"
        model = self.folder / "model.yaml"
        catalog = self.folder / "catalog.yaml"
        base.write_text("{}\n")
        model.write_text(yaml.safe_dump({"pregrasp_pose": str(self.pose), "preload": False}))
        catalog.write_text(yaml.safe_dump({"control_config": str(base),
                                          "policies": {"manual": {"name": "Manual model", "config": str(model)}}}))
        policy = act_catalog.load_catalog(catalog)["manual"]
        cfg = app.runner.arguments([], defaults={
            "checkpoint": str(self.folder), "dataset_info": str(self.folder / "info.json"),
            "sample": str(self.folder / "sample.npz"), "output_dir": str(self.folder / "run"),
            **policy["config"],
        })
        descriptor = app.policy_descriptor(cfg, policy["name"])
        self.assertIs(descriptor["preload"], False)
        self.assertIs(app.policy_descriptor({"pregrasp_pose": str(self.pose)}, "Default")["preload"], True)

    def test_preload_rejects_non_boolean_config(self):
        app = self.overlay_app()
        for value in ("false", 0, None):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "preload.*bool"):
                app.policy_descriptor({"pregrasp_pose": str(self.pose), "preload": value}, "Invalid")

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
            web.select_policy("place60")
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

    def test_page_distinguishes_pause_from_saved_pose_and_keeps_original_unchanged(self):
        changed = overlay_page(PAGE)
        self.assertIn('data-action="move_first"', changed)
        self.assertIn("추론 정지 · 파지 자세 유지", changed)
        self.assertNotIn("일시정지 → Init Pose", changed)
        self.assertNotIn('data-action="move_first"', PAGE)
        with self.assertRaises(RuntimeError):
            overlay_page("unreviewed markup")

    def test_reviewed_upstream_matches_remote_files(self):
        manifest = json.loads(Path(__file__).with_name("upstream_sha256.json").read_text())
        self.assertEqual(verify_upstream(ROOT, manifest), manifest)


if __name__ == "__main__":
    unittest.main()
