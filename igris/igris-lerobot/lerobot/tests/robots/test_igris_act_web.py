"""Loopback HTTP and state guards; no model, sensors, or robot transport."""

import http.client
import json
import multiprocessing as mp
import queue
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from lerobot.robots.igris_c.act_web import ActWebControl, preview_image_shapes, preview_image_steps

ROOT = Path(__file__).resolve().parents[2]


def request(control, method, path, data=None, *, connect_host="127.0.0.1", **headers):
    connection = http.client.HTTPConnection(connect_host, control.server.server_port, timeout=2)
    try:
        connection.request(method, path, body=json.dumps(data) if data is not None else None, headers=headers)
        response = connection.getresponse()
        return response.status, response.read().decode()
    finally:
        connection.close()


class WebControls(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        cfg = {
            "checkpoint": "unused",
            "device": "cuda",
            "input_mode": "sample",
            "output_mode": "shadow",
            "pregrasp_pose": str(ROOT / "examples/igris/init_pose_8125.json"),
            "web_port": 0,
            "web_host": "0.0.0.0",
        }
        self.control = ActWebControl(cfg, Path(folder.name))
        self.control.keys = queue.SimpleQueue()
        self.addCleanup(self.control.close)

    def test_page_and_status_are_read_only_and_initially_disabled(self):
        control = self.control
        status, page = request(control, "GET", "/")
        self.assertEqual(status, 200)
        self.assertIn("일시정지 → Init Pose", page)
        self.assertIn(control.token, page)
        status, body = request(control, "GET", "/status")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["actions"], ["stop"])
        self.assertFalse(control.started.is_set())
        self.assertTrue(control.keys.empty())
        self.assertFalse(control.snapshot()["hardware_executed"])

    def test_rejects_cross_origin_missing_token_and_dns_rebinding(self):
        control = self.control
        control.update("idle")
        for headers in (
            {},
            {"X-ACT-Token": "wrong"},
            {"Host": "evil.example"},
            {"Origin": "https://evil.example"},
        ):
            with self.subTest(headers=headers):
                if "Host" in headers or "Origin" in headers:
                    headers = {"X-ACT-Token": control.token, **headers}
                status, _ = request(control, "POST", "/command", {"action": "start"}, **headers)
                self.assertEqual(status, 403)
                self.assertFalse(control.started.is_set())

    def test_all_interface_bind_accepts_destination_ip_and_same_origin(self):
        control = self.control
        self.assertEqual(control.server.server_address[0], "0.0.0.0")
        destination = "127.0.0.2"
        origin = f"http://{destination}:{control.server.server_port}"
        status, _ = request(control, "GET", "/", connect_host=destination)
        self.assertEqual(status, 200)
        control.update("idle")
        headers = {"X-ACT-Token": control.token, "Origin": origin}
        status, _ = request(
            control, "POST", "/command", {"action": "start"}, connect_host=destination, **headers
        )
        self.assertEqual(status, 200)
        self.assertTrue(control.started.is_set())
        headers["Origin"] = f"http://localhost:{control.server.server_port}"
        status, _ = request(
            control, "POST", "/command", {"action": "stop"}, connect_host=destination, **headers
        )
        self.assertEqual(status, 403)
        self.assertFalse(control.stopped.is_set())

    def test_start_pause_arrival_resume_and_duplicate_clicks(self):
        control = self.control
        headers = {"X-ACT-Token": control.token}
        control.update("idle", server_pid=123)
        self.assertEqual(request(control, "POST", "/command", {"action": "start"}, **headers)[0], 200)
        self.assertTrue(control.started.is_set())
        self.assertEqual(control.snapshot()["phase"], "starting")
        self.assertEqual(request(control, "POST", "/command", {"action": "start"}, **headers)[0], 409)
        control.update("policy")
        control.command("pause")
        self.assertEqual(control.keys.get_nowait()[0], "p")
        with self.assertRaises(RuntimeError):
            control.command("pause")
        for phase in ("braking", "ready_gains", "moving", "settling"):
            control.update(phase)
            self.assertEqual(control.snapshot()["actions"], ["stop"])
            with self.assertRaises(RuntimeError):
                control.command("resume")
        control.update("waiting")
        control.command("resume")
        key, pressed = control.keys.get_nowait()
        self.assertEqual(key, "space")
        self.assertGreater(pressed, 0)
        with self.assertRaises(RuntimeError):
            control.command("resume")
        control.update("resuming")
        control.update("policy")
        self.assertEqual(control.snapshot()["actions"], ["pause", "stop"])
        control.command("stop")
        self.assertTrue(control.stopped.is_set())
        self.assertEqual(control.snapshot()["actions"], [])

    def test_invalid_payload_never_starts(self):
        control = self.control
        control.update("idle")
        for data in ({"action": []}, [], {"action": "start", "extra": 1}):
            with self.subTest(data=data):
                self.assertEqual(
                    request(control, "POST", "/command", data, **{"X-ACT-Token": control.token})[0], 400
                )
                self.assertFalse(control.started.is_set())

    def test_failure_and_completion_disable_controls(self):
        for phase in ("error", "finished"):
            self.control.update(phase, error="test failure" if phase == "error" else None)
            self.assertEqual(self.control.snapshot()["actions"], [])


class InitPose(unittest.TestCase):
    def test_init_pose_matches_all_17_training_episode5_frame0_state_joints(self):
        pose = json.loads((ROOT / "examples/igris/init_pose_8125.json").read_text())
        self.assertEqual(pose["schema"], "igris-init-pose-v1")
        self.assertEqual(
            pose["positions"],
            [
                -0.20351696014404297,
                0.006115061696618795,
                0.05663596838712692,
                -0.5418863296508789,
                0.00934600830078125,
                0.11463356018066406,
                -1.820211410522461,
                -0.08983802795410156,
                -0.5318858623504639,
                0.08917441219091415,
                -0.3583955764770508,
                -0.24051952362060547,
                -0.21877574920654297,
                -1.9560155868530273,
                -0.19398021697998047,
                0.22546064853668213,
                -0.49736297130584717,
            ],
        )
        source = pose["dataset_source"]
        self.assertEqual(source["source_repo_id"], "kimyg119/box_palletizing_1kg_01_40")
        self.assertEqual((source["episode_index"], source["frame_index"], source["index"]), (5, 0, 3001))
        self.assertEqual(source["feature"], "observation.state")
        self.assertEqual(source["feature_indices"], list(range(17)))
        self.assertEqual(
            pose["joint_names"],
            [
                name.removesuffix(".pos").replace("left_", "l_").replace("right_", "r_")
                for name in source["feature_names"]
            ],
        )
        self.assertEqual(
            source["data_sha256"], "de0293c606482a49ea784e4be4641241dec42456013e31cd8f831ed8472c569d"
        )


class PolicySelection(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        cfg = {
            "checkpoint": "/model/wrist",
            "device": "cuda",
            "input_mode": "sample",
            "output_mode": "shadow",
            "pregrasp_pose": str(ROOT / "examples/igris/init_pose_8125.json"),
            "web_port": 0,
            "max_action_step": 0.25,
        }
        policies = {
            "wrist": {
                "name": "Wrist",
                "checkpoint": "/model/wrist",
                "pose_file": str(ROOT / "examples/igris/init_pose_8125.json"),
                "pose_name": "1kg40 episode 5 / frame 0 (waist + arms)",
                "images": {"head_cam": (2, 3, 3)},
                "status": "ready",
            },
            "ego": {
                "name": "Ego",
                "checkpoint": "/model/ego",
                "waist_yaw_step_gate": False,
                "pose_file": str(ROOT / "examples/igris/pre_grasp_pose.json"),
                "pose_name": "pre_grasp_pose",
                "images": {"tactile": (2, 4, 3)},
                "status": "ready",
            },
        }
        self.control = ActWebControl(cfg, Path(folder.name), policies=policies)
        self.control.update("idle")
        self.addCleanup(self.control.close)

    def test_policy_selection_displays_the_selected_pose_without_starting(self):
        c = self.control
        for key, filename, name in (
            ("ego", "pre_grasp_pose.json", "pre_grasp_pose"),
            ("wrist", "init_pose_8125.json", "1kg40 episode 5 / frame 0 (waist + arms)"),
        ):
            with self.subTest(policy=key):
                code, body = request(c, "POST", "/policy", {"policy_id": key}, **{"X-ACT-Token": c.token})
                self.assertEqual(code, 200)
                state = json.loads(body)
                self.assertEqual(state["pose_file"], str(ROOT / "examples/igris" / filename))
                self.assertEqual(state["pose_name"], name)
                self.assertIs(state["waist_yaw_step_gate"], key != "ego")
                self.assertFalse(c.started.is_set())
                self.assertFalse(state["hardware_executed"])
        c.set_resident("wrist", {"status": "unloaded", "pid": None})
        self.assertIsNone(c.snapshot()["pose_file"])
        self.assertIs(c.snapshot()["waist_yaw_step_gate"], True)

    def test_model_requests_are_authenticated_and_block_start_until_ready(self):
        c = self.control
        c.set_resident("ego", {"status": "unloaded", "pid": None})
        self.assertEqual(request(c, "POST", "/model", {"action": "load", "policy_id": "ego"})[0], 403)
        headers = {"X-ACT-Token": c.token}
        self.assertEqual(
            request(c, "POST", "/model", {"action": "load", "policy_id": "ego"}, **headers)[0], 200
        )
        self.assertEqual(c.model_requests.get_nowait(), ("load", "ego"))
        self.assertEqual(c.snapshot()["policies"][1]["status"], "loading")
        self.assertNotIn("start", c.snapshot()["actions"])
        with self.assertRaises(RuntimeError):
            c.select_policy("ego")
        self.assertEqual(
            request(c, "POST", "/model", {"action": "load", "policy_id": "ego"}, **headers)[0], 409
        )
        c.set_resident("ego", {"status": "ready", "pid": 123})
        c.command("start")
        self.assertEqual(
            request(c, "POST", "/model", {"action": "unload", "policy_id": "ego"}, **headers)[0], 409
        )

    def test_unload_clears_selection_and_late_health_check_cannot_restore_ready(self):
        c = self.control
        c.manage_model("unload", "wrist")
        self.assertNotIn("start", c.snapshot()["actions"])
        c.set_resident("wrist", {"status": "ready", "pid": 123})
        self.assertEqual(c.snapshot()["policies"][0]["status"], "unloading")
        c.set_resident("wrist", {"status": "unloaded", "pid": None, "error": None})
        self.assertIsNone(c.snapshot()["policy_id"])
        self.assertIsNone(c.snapshot()["server_pid"])
        c.select_policy("ego")
        self.assertIn("start", c.snapshot()["actions"])

    def test_shutdown_stops_rollout_and_stays_closed_after_run_cleanup(self):
        c = self.control
        c.command("start")
        c.command("shutdown")
        self.assertTrue(c.shutdown_requested.is_set())
        self.assertTrue(c.stopped.is_set())
        self.assertEqual(c.snapshot()["actions"], [])
        c.update("policy")
        c.finish_run({"error": None})
        self.assertEqual(c.snapshot()["phase"], "shutting_down")
        with self.assertRaises(RuntimeError):
            c.manage_model("load", "ego")
        with self.assertRaises(RuntimeError):
            c.command("start")

    def test_invalid_model_mutations_are_rejected_without_queueing(self):
        c = self.control
        for payload in (
            {"action": "load"},
            {"action": [], "policy_id": "ego"},
            {"action": "load", "policy_id": "../bad"},
            {"action": "load", "policy_id": "ego", "extra": 1},
        ):
            self.assertEqual(request(c, "POST", "/model", payload, **{"X-ACT-Token": c.token})[0], 400)
        self.assertTrue(c.model_requests.empty())

    def test_selection_never_starts_and_is_locked_until_run_finishes(self):
        c = self.control
        headers = {"X-ACT-Token": c.token}
        self.assertEqual(request(c, "POST", "/policy", {"policy_id": "ego"}, **headers)[0], 200)
        self.assertEqual(c.snapshot()["policy_id"], "ego")
        self.assertFalse(c.started.is_set())
        c.command("start")
        self.assertEqual(request(c, "POST", "/policy", {"policy_id": "wrist"}, **headers)[0], 409)
        for phase in ("policy", "braking", "moving", "waiting", "resuming"):
            c.update(phase)
            with self.assertRaises(RuntimeError):
                c.select_policy("wrist")
        c.command("stop")
        c.finish_run({"error": None, "dds_writes": 0, "hardware_executed": False})
        c.select_policy("wrist")
        c.command("start")
        self.assertTrue(c.started.is_set())
        self.assertFalse(c.stopped.is_set())
        self.assertEqual(c.snapshot()["policy_id"], "wrist")
        with self.assertRaises(RuntimeError):
            c.command("start")

    def test_invalid_or_unauthenticated_selection_and_busy_start_are_rejected(self):
        c = self.control
        self.assertEqual(request(c, "POST", "/policy", {"policy_id": "ego"})[0], 403)
        headers = {"X-ACT-Token": c.token}
        for data in ({"policy_id": "../ego"}, {"policy_id": []}, {"policy_id": "ego", "extra": 1}):
            self.assertEqual(request(c, "POST", "/policy", data, **headers)[0], 400)
        c.set_resident("wrist", {"status": "busy", "error": "external session"})
        self.assertNotIn("start", c.snapshot()["actions"])
        with self.assertRaises(RuntimeError):
            c.command("start")

    def test_preview_contains_real_rgb_and_is_cleared_on_selection(self):
        c = self.control
        preview = c.start_preview(mp.get_context("spawn"), {"head_cam": (2, 3, 3)})
        rgb = np.zeros((2, 3, 3), np.uint8)
        rgb[:, :, 0] = 240
        now = time.monotonic()
        preview.publish({"observation.images.head_cam": rgb}, 7, now - 0.01, now)
        deadline = time.monotonic() + 2
        while c.snapshot()["observation"] is None and time.monotonic() < deadline:
            time.sleep(0.01)
        observation = c.snapshot()["observation"]
        self.assertEqual(observation["seq"], 7)
        self.assertGreaterEqual(observation["age_ms"], 10)
        path = observation["images"][0]["url"]
        connection = http.client.HTTPConnection("127.0.0.1", c.server.server_port, timeout=2)
        connection.request("GET", path)
        response = connection.getresponse()
        self.assertEqual(response.status, 200)
        import cv2

        decoded = cv2.imdecode(np.frombuffer(response.read(), np.uint8), cv2.IMREAD_COLOR)
        connection.close()
        self.assertEqual(decoded.shape, (2, 3, 3))
        self.assertGreater(int(decoded[0, 0, 2]), 230)
        self.assertLess(int(decoded[0, 0, 0]), 10)
        rgb[:] = (0, 0, 240)
        preview.publish({"observation.images.head_cam": rgb}, 8, now + 0.2, now + 0.21)
        deadline = time.monotonic() + 2
        while c.snapshot()["observation"]["seq"] != 8 and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertNotEqual(c.snapshot()["observation"]["images"][0]["url"], path)
        connection = http.client.HTTPConnection("127.0.0.1", c.server.server_port, timeout=2)
        connection.request("GET", path)
        response = connection.getresponse()
        self.assertEqual(response.status, 200)
        previous_frame = cv2.imdecode(np.frombuffer(response.read(), np.uint8), cv2.IMREAD_COLOR)
        connection.close()
        self.assertGreater(int(previous_frame[0, 0, 2]), 230)
        c.stop_preview()
        c.select_policy("ego")
        self.assertIsNone(c.snapshot()["observation"])
        self.assertEqual(request(c, "GET", path)[0], 404)

    def test_stale_preview_status_remains_json_serializable(self):
        c = self.control
        preview = c.start_preview(mp.get_context("spawn"), {"head_cam": (2, 3, 3)})
        now = time.monotonic()
        preview.publish({"observation.images.head_cam": np.zeros((2, 3, 3), np.uint8)}, 7, now - 1, now)
        deadline = time.monotonic() + 2
        while c.snapshot()["observation"] is None and time.monotonic() < deadline:
            time.sleep(0.01)
        status, body = request(c, "GET", "/status")
        self.assertEqual(status, 200)
        self.assertIs(json.loads(body)["observation"]["stale"], True)

    def test_preview_uses_saved_head_preprocessing_and_keeps_raw_observations(self):
        import cv2
        import torch
        from torchvision.transforms import functional

        head_key = "observation.images.head_cam"
        shapes = {"head_cam": (12, 16, 3), "left_cam": (6, 8, 3)}
        rgb = np.random.default_rng(42).integers(0, 256, shapes["head_cam"], dtype=np.uint8)
        wrist = np.full(shapes["left_cam"], 127, dtype=np.uint8)
        observation = {head_key: rgb, "observation.images.left_cam": wrist}
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp)
            (checkpoint / "policy_preprocessor.json").write_text(
                json.dumps(
                    {
                        "steps": [
                            {
                                "registry_name": "image_crop_resize_processor",
                                "config": {
                                    "crop_params_dict": {head_key: [1, 2, 10, 12]},
                                    "image_keys": [head_key],
                                },
                            },
                            {
                                "registry_name": "image_crop_resize_processor",
                                "config": {"resize_size": [6, 8], "image_keys": [head_key]},
                            },
                            {"registry_name": "normalizer_processor", "config": {}},
                        ]
                    }
                )
            )
            display = preview_image_shapes(shapes, preview_image_steps(checkpoint))
            self.assertEqual(display["head_cam"], (6, 8, 3))
            self.assertEqual(display["left_cam"], shapes["left_cam"])
            preview = self.control.start_preview(mp.get_context("spawn"), shapes, checkpoint=checkpoint)
            preview.publish(observation, 1, 1.0, 1.01)
            deadline = time.monotonic() + 3
            while self.control.snapshot()["observation"] is None and time.monotonic() < deadline:
                time.sleep(0.01)
            status = self.control.snapshot()
            self.assertFalse(status.get("preview_error"))
            images = {row["name"]: row for row in status["observation"]["images"]}
            self.assertEqual((images["head_cam"]["height"], images["head_cam"]["width"]), (6, 8))
            tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255).unsqueeze(0)
            tensor = functional.resize(functional.crop(tensor, 1, 2, 10, 12), [6, 8])
            expected = tensor[0].permute(1, 2, 0).mul(255).round().clamp(0, 255).byte().numpy()
            for name, pixels in (("head_cam", expected), ("left_cam", wrist)):
                connection = http.client.HTTPConnection(
                    "127.0.0.1", self.control.server.server_port, timeout=2
                )
                try:
                    connection.request("GET", images[name]["url"])
                    response = connection.getresponse()
                    self.assertEqual(response.status, 200)
                    _, encoded = cv2.imencode(".jpg", pixels[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
                    self.assertEqual(response.read(), encoded.tobytes())
                finally:
                    connection.close()
            np.testing.assert_array_equal(preview.read()["images"]["head_cam"], rgb)
            self.assertEqual(observation[head_key].shape, shapes["head_cam"])

    def test_busy_run_failure_disables_start_until_server_is_available(self):
        c = self.control
        c.command("start")
        c.finish_run({"error": "RuntimeError: ACT server busy: another inference session is active"})
        self.assertNotIn("start", c.snapshot()["actions"])
        c.set_resident("wrist", {"status": "ready", "error": None})
        self.assertIn("start", c.snapshot()["actions"])

    def test_monitor_tactile_is_labeled_and_missing_sample_is_not_fabricated(self):
        c = self.control
        policy = c.snapshot()["policies"][0]
        self.assertEqual(set(policy["images"]), {"head_cam"})
        self.assertEqual(
            set(policy["preview_images"]), {"head_cam", "tactile_left_heatmap", "tactile_right_heatmap"}
        )
        preview = c.start_preview(mp.get_context("spawn"), {"head_cam": (2, 3, 3)})
        obs = {"observation.images.head_cam": np.zeros((2, 3, 3), np.uint8)}
        preview.publish(obs, 1, 1.0, 1.01)
        deadline = time.monotonic() + 2
        while c.snapshot()["observation"] is None and time.monotonic() < deadline:
            time.sleep(0.01)
        images = {i["name"]: i for i in c.snapshot()["observation"]["images"]}
        self.assertTrue(images["head_cam"]["model_input"])
        for name in ("tactile_left_heatmap", "tactile_right_heatmap"):
            self.assertFalse(images[name]["model_input"])
            self.assertFalse(images[name]["available"])
            self.assertIsNone(images[name]["url"])
            obs["observation.images." + name] = np.full((80, 320, 3), (240, 0, 0), np.uint8)
        preview.publish(obs, 2, 1.1, 1.11)
        deadline = time.monotonic() + 2
        while c.snapshot()["observation"]["seq"] != 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        for item in c.snapshot()["observation"]["images"]:
            self.assertTrue(item["available"])
            self.assertIsNotNone(item["url"])
        preview.publish({"observation.images.head_cam": obs["observation.images.head_cam"]}, 3, 1.2, 1.21)
        deadline = time.monotonic() + 2
        while c.snapshot()["observation"]["seq"] != 3 and time.monotonic() < deadline:
            time.sleep(0.01)
        for item in c.snapshot()["observation"]["images"][1:]:
            self.assertFalse(item["available"])
            self.assertIsNone(item["url"])


class SharedPreview(unittest.TestCase):
    def test_model_tactile_keeps_its_names_without_duplicate_monitor_images(self):
        from lerobot.robots.igris_c.act_web import ObservationPreview

        for prefix in ("usb_tactile", "tactile"):
            with self.subTest(prefix=prefix):
                shapes = {f"{prefix}_{side}_heatmap": (80, 320, 3) for side in ("left", "right")}
                preview = ObservationPreview(mp.get_context("spawn"), shapes, tactile_monitor=True)
                self.assertEqual(preview.images, shapes)
                self.assertEqual(preview.model_images, set(shapes))

    def test_every_15_hz_observation_can_be_published(self):
        from lerobot.robots.igris_c.act_web import ObservationPreview

        preview = ObservationPreview(mp.get_context("spawn"), {"head_cam": (2, 3, 3)})
        image = {"observation.images.head_cam": np.zeros((2, 3, 3), np.uint8)}
        for seq in range(15):
            stamp = 1 + seq / 15
            self.assertTrue(preview.publish(image, seq, stamp, stamp + 0.012))
            self.assertEqual(preview.read()["seq"], seq)

    def test_existing_dashboard_can_send_its_snapshot_to_a_new_worker(self):
        from lerobot.robots.igris_c.act_web import ObservationPreview

        preview = ObservationPreview(mp.get_context("spawn"), {"head_cam": (2, 3, 3)})
        del preview.changed  # State serialized by the previous dashboard version.
        del preview.available
        del preview.model_images
        image = {"observation.images.head_cam": np.zeros((2, 3, 3), np.uint8)}
        self.assertTrue(preview.publish(image, 2, 1.0, 1.02))
        self.assertEqual(preview.read()["seq"], 2)

    def test_snapshot_is_nonblocking_and_keeps_frame_metadata_together(self):
        from lerobot.robots.igris_c.act_web import ObservationPreview

        preview = ObservationPreview(mp.get_context("spawn"), {"head_cam": (2, 3, 3)})
        self.assertIsNone(preview.read())
        rgb = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
        self.assertTrue(preview.publish({"observation.images.head_cam": rgb}, 3, 1.0, 1.02))
        rgb[:] = 0
        frame = preview.read()
        self.assertEqual(frame["seq"], 3)
        self.assertEqual(frame["observed"], 1.0)
        np.testing.assert_array_equal(frame["images"]["head_cam"].ravel(), np.arange(18))
        with preview.lock:
            self.assertFalse(preview.publish({"observation.images.head_cam": rgb}, 4, 1.2, 1.22))
            self.assertIsNone(preview.read())
        self.assertEqual(preview.read()["seq"], 3)
