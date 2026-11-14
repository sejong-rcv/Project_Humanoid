"""Catalog isolation and GPU-server ownership; no real CUDA or robot I/O."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]


class Catalog(unittest.TestCase):
    def setUp(self):
        from lerobot.robots.igris_c.act_catalog import load_catalog

        self.load_catalog = load_catalog

    def require_assets(self, cfg):
        for key in ("checkpoint", "dataset_info", "sample"):
            path = ROOT / cfg[key]
            if not path.exists():
                self.skipTest(f"requires deployed model/data assets: {path}")

    def test_unload_reaps_owned_process_and_allows_reload(self):
        from unittest.mock import Mock

        from lerobot.robots.igris_c.act_catalog import ResidentModels

        with tempfile.TemporaryDirectory() as tmp:
            address = Path(tmp) / "one.sock"
            address.touch()
            models = ResidentModels({"one": {"config": {"inference_server": str(address)}}}, Path(tmp))
            process = Mock()
            process.poll.return_value = None
            models.owned["one"] = process
            models.status["one"] = {"status": "ready", "pid": 123}
            self.assertEqual(models.unload("one"), {"status": "unloaded", "pid": None, "error": None})
            process.terminate.assert_called_once()
            process.wait.assert_called_once()
            self.assertNotIn("one", models.owned)
            self.assertFalse(address.exists())
            with (
                patch(
                    "lerobot.robots.igris_c.act_catalog.RemoteActInference",
                    side_effect=FileNotFoundError(2, "missing"),
                ),
                patch("lerobot.robots.igris_c.act_catalog.subprocess.Popen") as spawn,
            ):
                self.assertEqual(models.ensure("one")["status"], "loading")
                spawn.assert_called_once()

    def test_close_attempts_every_owned_model_even_when_one_cleanup_fails(self):
        from unittest.mock import Mock

        from lerobot.robots.igris_c.act_catalog import ResidentModels

        with tempfile.TemporaryDirectory() as tmp:
            models = ResidentModels({}, Path(tmp))
            models.owned = {"one": Mock(), "two": Mock()}
            models.unload = Mock(side_effect=[OSError("cleanup failed"), {}])
            with self.assertRaises(ExceptionGroup):
                models.close()
            self.assertEqual([call.args[0] for call in models.unload.call_args_list], ["one", "two"])

    def test_unload_cannot_terminate_an_external_server(self):
        from lerobot.robots.igris_c.act_catalog import ResidentModels

        with tempfile.TemporaryDirectory() as tmp:
            models = ResidentModels({"one": {"config": {}}}, Path(tmp))
            models.status["one"] = {"status": "ready", "pid": 123}
            with self.assertRaisesRegex(RuntimeError, "owned"):
                models.unload("one")

    def test_selected_models_share_controls_but_keep_their_exact_images(self):
        policies = self.load_catalog(ROOT / "examples/igris/act_web_policies.yaml")
        self.assertEqual(
            set(policies),
            {
                "ego_tactile",
                "ego_wrist",
                "ego_wrist_tactile",
                "pi05_ego_wrist",
                "groot17_ego_wrist_tactile",
                "ego_wrist_tactile_aug",
                "ego_wrist_tactile_v7_mix",
                "box_pickup_head_tactile",
                "box_pickup_all_sensors",
                "box_pickup_merged60_e050",
                "box_palletizing_warehouse_20",
            },
        )
        ego, wrist = (policies[k]["config"] for k in ("ego_tactile", "ego_wrist"))
        all_sensors = policies["ego_wrist_tactile"]["config"]
        pi05 = policies["pi05_ego_wrist"]["config"]
        self.assertEqual(set(ego["cameras"]), {"head_cam"})
        self.assertEqual(set(ego["tactile"]), {"usb_tactile_left", "usb_tactile_right"})
        self.assertEqual(set(wrist["cameras"]), {"head_cam", "left_cam", "right_cam"})
        self.assertEqual(wrist["tactile"], {})
        self.assertEqual(set(all_sensors["cameras"]), {"head_cam", "left_cam", "right_cam"})
        self.assertEqual(set(all_sensors["tactile"]), {"tactile_left", "tactile_right"})
        self.assertEqual(set(pi05["cameras"]), {"head_cam", "left_cam", "right_cam"})
        self.assertEqual(pi05["tactile"], {})
        self.assertIsNone(pi05["temporal_ensemble_coeff"])
        self.assertTrue(pi05["dataset_task"].strip())
        aug = policies["ego_wrist_tactile_aug"]["config"]
        self.assertEqual(set(aug["cameras"]), {"head_cam", "left_cam", "right_cam"})
        self.assertEqual(set(aug["tactile"]), {"usb_tactile_left", "usb_tactile_right"})
        self.assertEqual([v["rows"] for v in aug["tactile"].values()], [12, 12])
        v7 = policies["ego_wrist_tactile_v7_mix"]["config"]
        self.assertEqual(v7["cameras"], aug["cameras"])
        self.assertEqual(v7["tactile"], aug["tactile"])
        self.assertNotEqual(v7["checkpoint"], aug["checkpoint"])
        warehouse = policies["box_palletizing_warehouse_20"]["config"]
        pickup = policies["box_pickup_all_sensors"]["config"]
        self.assertEqual(warehouse["cameras"], pickup["cameras"])
        self.assertEqual(warehouse["tactile"], pickup["tactile"])
        self.assertNotEqual(warehouse["checkpoint"], pickup["checkpoint"])
        self.assertEqual(warehouse["temporal_ensemble_coeff"], 0.01)
        for cfg in (ego, wrist, all_sensors, pi05, aug, v7, warehouse):
            self.assertEqual(cfg["max_action_step"], 0.25)
            self.assertEqual(cfg["start_tolerance"], 0.4)
            self.assertEqual(cfg["max_velocity"], 3.5)
        self.assertNotEqual(ego["checkpoint"], wrist["checkpoint"])
        ego["cameras"]["head_cam"]["width"] = 10
        self.assertEqual(wrist["cameras"]["head_cam"]["width"], 1280)

    def test_policy_specific_poses_keep_common_control_limits(self):
        policies = self.load_catalog(ROOT / "examples/igris/act_web_policies.yaml")
        pickup = {"box_pickup_head_tactile", "box_pickup_all_sensors"}
        for key, policy in policies.items():
            with self.subTest(policy=key):
                cfg = policy["config"]
                expected = "pre_grasp_pose.json" if key in pickup else "init_pose_8125.json"
                if key.startswith("box_palletizing_warehouse"):
                    expected = "init_pose_box_palletizing_warehouse.json"
                if key == "box_pickup_merged60_e050":
                    expected = "init_pose_box_pickup_ep171_200.json"
                self.assertEqual(cfg["pregrasp_pose"], f"examples/igris/{expected}")
                self.assertTrue(cfg["init_pose_on_start"])
                self.assertEqual(cfg["max_action_step"], 0.25)
                self.assertEqual(cfg["start_tolerance"], 0.4)
                self.assertIs(cfg.get("waist_yaw_step_gate", True), key != "box_pickup_merged60_e050")

    def test_latest_pickup_uses_requested_episode_zero_state_and_saved_checkpoint(self):
        from lerobot.robots.igris_c.act_policy import OWNED, PolicyContract

        cfg = self.load_catalog(ROOT / "examples/igris/act_web_policies.yaml")[
            "box_pickup_merged60_e050"
        ]["config"]
        self.require_assets(cfg)
        pose = json.loads((ROOT / cfg["pregrasp_pose"]).read_text())
        source = pose["dataset_source"]
        self.assertEqual(
            source["source_repo_id"],
            "kimyg119/Box_Pickup_pallete_261020_ep171-200_20261029_211605_060093",
        )
        self.assertEqual((source["episode_index"], source["frame_index"]), (0, 0))
        self.assertEqual(source["feature"], "observation.state")
        self.assertEqual(source["feature_indices"], list(OWNED))
        sample_path = ROOT / cfg["sample"]
        recorded = json.loads((sample_path.parent / "source_frame.json").read_text())
        expected = np.asarray(recorded["observation.state"])[list(OWNED)]
        np.testing.assert_array_equal(pose["positions"], expected)
        with np.load(sample_path, allow_pickle=False) as sample:
            np.testing.assert_array_equal(sample["observation.state"], expected)
        model = json.loads((Path(cfg["checkpoint"]) / "config.json").read_text())
        info = json.loads((ROOT / cfg["dataset_info"]).read_text())
        contract = PolicyContract(model, info)
        self.assertEqual(contract.state_indices, OWNED)
        self.assertEqual(contract.action_indices, OWNED)
        self.assertEqual(model["chunk_size"], 30)
        self.assertEqual(model["n_action_steps"], 1)
        self.assertEqual(cfg["temporal_ensemble_coeff"], model["temporal_ensemble_coeff"])
        self.assertEqual(Path(cfg["checkpoint"]).parent.name, "epoch_050")

    def test_warehouse_init_pose_matches_episode_zero_first_observation(self):
        cfg = self.load_catalog(ROOT / "examples/igris/act_web_policies.yaml")[
            "box_palletizing_warehouse_20"
        ]["config"]
        self.require_assets(cfg)
        pose = json.loads((ROOT / cfg["pregrasp_pose"]).read_text())
        source = pose["dataset_source"]
        self.assertEqual((source["episode_index"], source["frame_index"]), (0, 0))
        self.assertEqual(source["feature"], "observation.state")
        self.assertEqual(pose["schema"], "igris-init-pose-v1")
        self.assertEqual(source["feature_indices"], [0, 1, 2, *range(15, 29)])
        info = json.loads((ROOT / cfg["dataset_info"]).read_text())
        names = info["features"]["observation.state"]["names"]
        indices = [names.index(name) for name in source["feature_names"]]
        self.assertEqual(indices, list(range(17)))
        with np.load(ROOT / cfg["sample"], allow_pickle=False) as sample:
            np.testing.assert_array_equal(pose["positions"], sample["observation.state"][indices])

    def test_warehouse_17d_contract_excludes_neck_and_legs(self):
        from lerobot.robots.igris_c.act_policy import OWNED, PolicyContract

        cfg = self.load_catalog(ROOT / "examples/igris/act_web_policies.yaml")[
            "box_palletizing_warehouse_20"
        ]["config"]
        self.require_assets(cfg)
        model = json.loads((ROOT / cfg["checkpoint"] / "config.json").read_text())
        info = json.loads((ROOT / cfg["dataset_info"]).read_text())
        self.assertEqual(model["repo_id"], "kimyg119/BoxPalletizingPickWarehouse01_20_ACT_17D")
        contract = PolicyContract(model, info)
        self.assertEqual(contract.state_indices, OWNED)
        self.assertEqual(contract.action_indices, OWNED)
        with np.load(ROOT / cfg["sample"], allow_pickle=False) as sample:
            q = np.zeros(31, np.float32)
            q[list(OWNED)] = sample["observation.state"]
            frames = {name: (sample[f"observation.images.{name}"], 1.0) for name in contract.images}
            before = contract.observation(q, frames, now=1.0, state_at=1.0)
            q[[*range(3, 15), 29, 30]] = 0.0318450927734375
            after = contract.observation(q, frames, now=1.0, state_at=1.0)
            for key in sample.files:
                np.testing.assert_array_equal(before[key], sample[key])
                np.testing.assert_array_equal(after[key], before[key])
        recording = yaml.safe_load((ROOT / "examples/igris/record_robot_local.yaml").read_text())["robot"]
        for key in ("cameras", "tactile", "ros2_bundle"):
            self.assertEqual(cfg[key], recording[key])

    def test_warehouse_preview_matches_saved_resize_without_changing_camera_input(self):
        from lerobot.robots.igris_c.act_web import preview_image_shapes, preview_image_steps

        cfg = self.load_catalog(ROOT / "examples/igris/act_web_policies.yaml")[
            "box_palletizing_warehouse_20"
        ]["config"]
        self.require_assets(cfg)
        info = json.loads((ROOT / cfg["dataset_info"]).read_text())
        images = {
            key.removeprefix("observation.images."): tuple(value["shape"])
            for key, value in info["features"].items()
            if key.startswith("observation.images.")
        }
        display = preview_image_shapes(images, preview_image_steps(ROOT / cfg["checkpoint"]))
        self.assertEqual(images["head_cam"], (720, 1280, 3))
        self.assertEqual(display["head_cam"], (480, 640, 3))
        for name in set(images) - {"head_cam"}:
            self.assertEqual(display[name], images[name])

    def test_full_frame_checkpoint_configs_have_unambiguous_keys(self):
        for name in ("act_inference_1kg40_aug.yaml", "act_inference_1kg40_v7_mix.yaml"):
            with self.subTest(config=name):
                config = yaml.compose((ROOT / "examples/igris" / name).read_text())
                keys = [key.value for key, _ in config.value]
                self.assertEqual(len(keys), len(set(keys)))

    def test_policy_control_values_cannot_override_common_limits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "base.yaml"
            model = root / "model.yaml"
            catalog = root / "catalog.yaml"
            base.write_text(yaml.safe_dump({"max_action_step": 0.25, "start_tolerance": 0.2}))
            model.write_text(
                yaml.safe_dump({"checkpoint": "one", "max_action_step": 9, "start_tolerance": 9})
            )
            catalog.write_text(
                yaml.safe_dump(
                    {"control_config": str(base), "policies": {"one": {"name": "One", "config": str(model)}}}
                )
            )
            cfg = self.load_catalog(catalog)["one"]["config"]
            self.assertEqual(cfg["max_action_step"], 0.25)
            self.assertEqual(cfg["start_tolerance"], 0.2)
            self.assertEqual(cfg["checkpoint"], "one")
            catalog.write_text(
                yaml.safe_dump(
                    {
                        "control_config": str(base),
                        "policies": {"../one": {"name": "One", "config": str(model)}},
                    }
                )
            )
            with self.assertRaises(ValueError):
                self.load_catalog(catalog)

    def test_busy_external_server_is_not_replaced_or_closed(self):
        from lerobot.robots.igris_c.act_catalog import ResidentModels

        policies = {"one": {"name": "One", "config": {"inference_server": "/unused.sock"}}}
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch(
                "lerobot.robots.igris_c.act_catalog.RemoteActInference",
                side_effect=RuntimeError("ACT server busy: another inference session is active"),
            ),
            patch("lerobot.robots.igris_c.act_catalog.subprocess.Popen") as spawn,
        ):
            models = ResidentModels(policies, Path(tmp))
            status = models.ensure("one")
            self.assertEqual(status["status"], "busy")
            models.close()
            spawn.assert_not_called()

    def test_ready_monitor_does_not_acquire_an_inference_session_again(self):
        import os
        from types import SimpleNamespace

        from lerobot.robots.igris_c.act_catalog import ResidentModels

        policies = {"one": {"name": "One", "config": {"inference_server": "/unused.sock"}}}
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch(
                "lerobot.robots.igris_c.act_catalog.RemoteActInference",
                side_effect=[
                    SimpleNamespace(server_pid=os.getpid(), close=lambda: None),
                    RuntimeError("ACT server busy: another inference session is active"),
                ],
            ),
        ):
            models = ResidentModels(policies, Path(tmp))
            self.assertEqual(models.ensure("one")["status"], "ready")
            self.assertEqual(models.ensure("one")["status"], "ready")

    def test_exited_owned_process_cannot_remain_cached_ready(self):
        import os
        from types import SimpleNamespace

        from lerobot.robots.igris_c.act_catalog import ResidentModels

        with tempfile.TemporaryDirectory() as tmp:
            models = ResidentModels({"one": {"config": {}}}, Path(tmp))
            models.status["one"] = {"status": "ready", "pid": os.getpid()}
            models.owned["one"] = SimpleNamespace(poll=lambda: 1, returncode=1)
            (Path(tmp) / "one.log").write_text("CUDA failed")
            state = models.ensure("one")
            self.assertEqual(state["status"], "error")
            self.assertIn("CUDA failed", state["error"])

    def test_merged_configuration_passes_existing_runner_and_cli_overrides(self):
        path = ROOT / "examples/igris/run_act_direct.py"
        spec = importlib.util.spec_from_file_location("catalog_test_runner", path)
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        for key, policy in self.load_catalog(ROOT / "examples/igris/act_web_policies.yaml").items():
            cfg = runner.arguments(["--seconds", "2", "--no-display-data"], defaults=policy["config"])
            self.assertEqual(cfg["seconds"], 2)
            self.assertEqual(cfg["max_action_step"], 0.25)
            self.assertIs(cfg["waist_yaw_step_gate"], key != "box_pickup_merged60_e050")
            with self.subTest(policy=key):
                self.require_assets(cfg)
                contract, axes, _, _ = runner.load_contract(cfg)
                self.assertEqual(len(axes), 17)
                self.assertEqual(
                    len(contract.images),
                    5
                    if key
                    in (
                        "ego_wrist_tactile",
                        "ego_wrist_tactile_aug",
                        "groot17_ego_wrist_tactile",
                        "ego_wrist_tactile_v7_mix",
                        "box_pickup_all_sensors",
                        "box_pickup_merged60_e050",
                        "box_palletizing_warehouse_20",
                    )
                    else 3,
                )


class DashboardRuns(unittest.TestCase):
    def test_monitor_starts_empty_and_survives_spawn_failure_for_retry(self):
        import queue
        import sys
        import threading
        from types import SimpleNamespace
        from unittest.mock import Mock

        sys.path.insert(0, str(ROOT / "examples/igris"))
        self.addCleanup(sys.path.remove, str(ROOT / "examples/igris"))
        spec = importlib.util.spec_from_file_location(
            "web_monitor_test", ROOT / "examples/igris/run_act_web.py"
        )
        launcher = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(launcher)
        notified = threading.Event()
        errors = []
        web = SimpleNamespace(
            shutdown_requested=threading.Event(),
            model_requests=queue.SimpleQueue(),
            lock=threading.Lock(),
            started=threading.Event(),
        )
        web.set_resident = lambda key, state: (errors.append(state), notified.set())
        models = Mock(policies={"one": {}}, status={})
        models.ensure.side_effect = OSError("spawn failed")
        thread = threading.Thread(target=launcher.monitor_models, args=(web, models))
        thread.start()
        try:
            self.assertFalse(notified.wait(0.3))
            models.ensure.assert_not_called()
            web.model_requests.put(("load", "one"))
            self.assertTrue(notified.wait(2))
            self.assertEqual(errors[-1]["status"], "error")
            self.assertIn("spawn failed", errors[-1]["error"])
            self.assertTrue(thread.is_alive())
            notified.clear()
            self.assertFalse(notified.wait(0.3))
            models.ensure.assert_called_once()
            models.ensure.side_effect = None
            models.ensure.return_value = {"status": "ready", "pid": 123}
            web.model_requests.put(("load", "one"))
            self.assertTrue(notified.wait(2))
            self.assertEqual(errors[-1]["status"], "ready")
        finally:
            web.shutdown_requested.set()
            thread.join(timeout=3)
        self.assertFalse(thread.is_alive())

    def test_failed_run_is_saved_and_next_run_gets_fresh_state(self):
        import json
        import sys
        from types import SimpleNamespace

        sys.path.insert(0, str(ROOT / "examples/igris"))
        self.addCleanup(sys.path.remove, str(ROOT / "examples/igris"))
        spec = importlib.util.spec_from_file_location(
            "web_runner_test", ROOT / "examples/igris/run_act_web.py"
        )
        launcher = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(launcher)
        finished = []
        web = SimpleNamespace(update=lambda *a, **kw: None, finish_run=finished.append)
        cfg = {"input_mode": "sample", "output_mode": "shadow", "output_dir": "/unused"}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(launcher.runner, "run", side_effect=ValueError("bad frame")):
                first = launcher.execute_run(cfg, root / "one", web, "ego")
            self.assertIn("bad frame", first["error"])
            self.assertFalse(first["hardware_executed"])
            self.assertEqual(json.loads((root / "one/result.json").read_text())["policy_id"], "ego")
            with patch.object(launcher.runner, "run", return_value=None):
                second = launcher.execute_run(cfg, root / "two", web, "wrist")
            self.assertIsNone(second["error"])
            self.assertEqual(len(finished), 2)
            self.assertEqual(
                json.loads((root / "two/config.json").read_text())["output_dir"], str(root / "two")
            )
            self.assertEqual(cfg["output_dir"], "/unused")


if __name__ == "__main__":
    unittest.main()
