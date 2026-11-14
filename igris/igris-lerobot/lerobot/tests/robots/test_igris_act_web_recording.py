"""No devices, CUDA or Hub writes: recording lifecycle observable behavior."""

import json
import multiprocessing as mp
import tempfile
import threading
import unittest
import sys
from pathlib import Path
from unittest.mock import Mock, patch
from types import SimpleNamespace

import numpy as np

from test_igris_act_recording import CONTRACT, config, frame
from lerobot.robots.igris_c.act_recording import RolloutRecorder, recording_frame
from lerobot.robots.igris_c.act_web_recording import RecordingStore, push_dataset, recording_web_class
from lerobot.robots.igris_c.act_web import ActWebControl
from test_igris_act_web import request, ROOT

sys.path.insert(0, str(ROOT / "examples/igris/pick_place_web"))
from control import guarded_web_class
from lerobot.robots.igris_c.act_live_switch import prepare_switch


class PolicyAnnotationTests(unittest.TestCase):
    def test_policy_change_round_trips_video_tasks_and_checkpoint_registry(self):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            recorder = RolloutRecorder(mp.get_context("spawn"), config() | {"annotate_policy": True}, CONTRACT, root)
            recorder.wait_ready()
            for i, name in enumerate(("pick", "place", "pick")):
                original = frame(i)
                item = recording_frame(CONTRACT,
                    {k: v for k, v in original.items() if k.startswith("observation.")},
                    np.zeros(17), [*np.zeros(31), 10.0], stamp=10+i, started=10+i,
                    finished=10.1+i, seq=i, task="move box",
                    policy={"id": name, "name": name.title(), "checkpoint": "/models/"+name,
                            "model_sha256": name+"-hash"})
                recorder.frames.put(item)
            result = recorder.close()
            self.assertIsNone(result["error"])
            dataset = LeRobotDataset("test/rollout", root=root / "dataset", video_backend="pyav")
            self.assertEqual(dataset.num_frames, 3)
            self.assertIn("model=pick", dataset[0]["task"])
            self.assertIn("model=place", dataset[1]["task"])
            self.assertEqual([int(dataset[i]["complementary_info.policy_index"]) for i in range(3)], [0, 1, 0])
            models = json.loads((root / "dataset/rollout_provenance.json").read_text())["policies"]
            self.assertEqual([p["model_sha256"] for p in models], ["pick-hash", "place-hash"])
            with patch("lerobot.datasets.lerobot_dataset.HfApi") as api, \
                 patch("lerobot.datasets.lerobot_dataset.create_lerobot_dataset_card"):
                push_dataset({"repo_id": "test/rollout", "output_dir": str(root), **result})
            api.return_value.create_repo.assert_called_once_with(
                repo_id="test/rollout", private=True, repo_type="dataset", exist_ok=True)
            self.assertEqual(api.return_value.upload_folder.call_args.kwargs["ignore_patterns"], ["images/"])

    def test_worktree_resolves_legacy_assets_against_explicit_operating_root(self):
        sys.path.insert(0, str(ROOT / "examples/igris"))
        from run_act_web import resolve_asset_paths

        cfg = {"checkpoint": "../../../outputs/model", "controller_params": "../../configs/params.yaml",
               "sample": "/data/sample.npz", "dataset_root": None, "dataset_task": "do not change"}
        resolve_asset_paths(cfg, Path("/operating/project/igris/igris-lerobot/lerobot"))
        self.assertEqual(cfg["checkpoint"], "/operating/project/outputs/model")
        self.assertEqual(cfg["controller_params"], "/operating/project/igris/configs/params.yaml")
        self.assertEqual(cfg["sample"], "/data/sample.npz")
        self.assertEqual(cfg["dataset_task"], "do not change")


class RecordingStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.calls = []
        self.store = RecordingStore(self.root / "index", "test", uploader=lambda entry: self.calls.append(entry))

    def tearDown(self):
        self.store.wait(5)
        self.tmp.cleanup()

    def begin(self):
        output = self.root / "run"
        output.mkdir()
        entry = self.store.begin(output, "pick", "Pick")
        self.assertTrue(entry["repo_id"].startswith("test/igris-inference-"))
        return output

    def finalize(self, output, **values):
        result = {"frames": 3, "saved_episodes": 1, "error": None,
                  "encoder_dropped_frames": 0, "dataset_root": str(output / "dataset")} | values
        (output / "recording_result.json").write_text(json.dumps(result))
        self.store.finish({"recording": result})

    def test_upload_waits_for_finalization_and_clicks_are_idempotent(self):
        output = self.begin()
        self.store.request_upload()
        self.store.request_upload()
        self.assertEqual(self.calls, [])
        self.finalize(output)
        self.store.wait(5)
        self.store.request_upload()
        self.store.wait(5)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.store.snapshot()["entries"][0]["status"], "uploaded")

    def test_upload_failure_keeps_data_and_retries_same_repo_after_restart(self):
        output = self.begin()
        self.finalize(output)
        def fail(entry):
            self.calls.append(entry)
            raise OSError("network unavailable")
        self.store.uploader = fail
        self.store.request_upload()
        self.store.wait(5)
        self.assertEqual(self.store.snapshot()["entries"][0]["status"], "error")
        self.store = RecordingStore(self.root / "index", "test", uploader=self.calls.append)
        self.store.request_upload()
        self.store.wait(5)
        self.assertEqual(self.calls[0]["repo_id"], self.calls[1]["repo_id"])
        self.assertTrue((output / "recording_result.json").exists())

    def test_empty_or_incomplete_recording_is_not_uploaded(self):
        output = self.begin()
        self.store.request_upload()
        self.finalize(output, frames=0, saved_episodes=0)
        self.store.wait(5)
        self.assertEqual(self.calls, [])
        self.assertEqual(self.store.snapshot()["entries"][0]["status"], "empty")

    def test_encoder_error_blocks_upload_even_if_some_frames_were_saved(self):
        output = self.begin()
        self.store.request_upload()
        self.finalize(output, error="encoder dropped frames", encoder_dropped_frames=1)
        self.store.wait(5)
        self.assertEqual(self.calls, [])
        self.assertEqual(self.store.snapshot()["entries"][0]["status"], "invalid")

    def test_restart_recovers_finalized_result_but_does_not_publish_without_click(self):
        output = self.begin()
        (output / "recording_result.json").write_text(json.dumps({"frames": 3, "saved_episodes": 1,
            "error": None, "encoder_dropped_frames": 0, "dataset_root": str(output / "dataset")}))
        self.store = RecordingStore(self.root / "index", "test", uploader=self.calls.append)
        self.assertEqual(self.store.snapshot()["entries"][0]["status"], "ready")
        self.assertEqual(self.calls, [])

    def test_concurrent_clicks_have_one_upload_worker(self):
        output = self.begin()
        self.finalize(output)
        gate = threading.Event()
        self.store.uploader = lambda e: (self.calls.append(e), gate.wait(3))
        threads = [threading.Thread(target=self.store.request_upload) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        gate.set()
        self.store.wait(5)
        self.assertEqual(len(self.calls), 1)


class RecordingWebTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        cfg = dict(checkpoint="unused", device="cpu", input_mode="sample", output_mode="shadow",
                   pregrasp_pose=str(ROOT / "examples/igris/init_pose_8125.json"),
                   web_port=0, web_host="127.0.0.1", recording_index=str(self.root / "index"),
                   rollout_hub_owner="test")
        policy = dict(name="Pick", checkpoint="unused", pose_file=cfg["pregrasp_pose"],
                      pose_name="test", images={}, status="ready", pid=0, error=None)
        self.web = recording_web_class(guarded_web_class(ActWebControl))(
            cfg, self.root, policies={"pick": policy})
        self.addCleanup(self.web.close)
        self.web.recordings.uploader = Mock()
        self.web.update("idle")

    def test_authenticated_finish_during_start_cannot_upload_before_recorder_drains(self):
        web = self.web
        web.command("start")
        self.assertEqual(request(web, "POST", "/command", {"action": "finish_upload"})[0], 403)
        headers = {"X-ACT-Token": web.token}
        self.assertEqual(request(web, "POST", "/command", {"action": "finish_upload"}, **headers)[0], 200)
        self.assertTrue(web.stopped.is_set())
        output = self.root / "run"
        output.mkdir()
        cfg = {}
        web.prepare_recording_run(cfg, output, "pick")
        self.assertIn("recording_repo_id", cfg)
        self.assertFalse(web.snapshot()["can_select"])
        self.assertNotIn("start", web.snapshot()["actions"])
        web.recordings.uploader.assert_not_called()
        result = {"frames": 5, "saved_episodes": 1, "error": None,
                  "dataset_root": str(output / "dataset")}
        (output / "recording_result.json").write_text(json.dumps(result))
        web.finish_run({"recording": result})
        web.recordings.wait(5)
        web.recordings.uploader.assert_called_once()
        self.assertFalse(web.started.is_set())
        self.assertEqual(web.snapshot()["recording"]["entries"][0]["status"], "uploaded")

    def test_plain_stop_finalizes_locally_until_upload_button_is_clicked(self):
        web = self.web
        web.command("start")
        output = self.root / "run"
        output.mkdir()
        web.prepare_recording_run({}, output, "pick")
        web.update("policy")
        web.command("stop")
        web.finish_run({"recording": {"frames": 3, "saved_episodes": 1, "error": None,
                                     "dataset_root": str(output / "dataset")}})
        web.recordings.uploader.assert_not_called()
        self.assertIn("finish_upload", web.snapshot()["actions"])
        web.command("finish_upload")
        web.recordings.wait(5)
        web.recordings.uploader.assert_called_once()

    def test_finish_click_during_run_completion_is_not_lost(self):
        web = self.web
        web.command("start")
        output = self.root / "run"
        output.mkdir()
        web.prepare_recording_run({}, output, "pick")
        finalized = web.recordings.finish
        attempted = threading.Event()

        def click():
            attempted.set()
            web.command("finish_upload")

        click_thread = threading.Thread(target=click)

        def finish_in_gap(result):
            finalized(result)
            click_thread.start()
            self.assertTrue(attempted.wait(2))
            click_thread.join(.1)

        with patch.object(web.recordings, "finish", side_effect=finish_in_gap):
            web.finish_run({"recording": {"frames": 3, "saved_episodes": 1, "error": None,
                                         "dataset_root": str(output / "dataset")}})
        click_thread.join(2)
        web.recordings.wait(5)
        self.assertFalse(click_thread.is_alive())
        web.recordings.uploader.assert_called_once()


class RecordingSwitchTests(unittest.TestCase):
    def test_annotated_recording_allows_same_schema_switch_and_rejects_dimension_change(self):
        cfg = {"record_dataset": True, "annotate_policy": True, "display_data": False,
               "recording_policy_id": "pick", "recording_policy_name": "Pick",
               "recording_repo_id": "test/session", "pregrasp_pose": "unused", "output_mode": "shadow"}
        candidate = cfg | {"recording_policy_id": "place", "recording_policy_name": "Place"}
        contract = SimpleNamespace(**vars(CONTRACT), policy_type="act")
        limits = (np.full(31, -3.), np.full(31, 3.))

        class Reset:
            def __init__(self, target, *args, **kwargs):
                self.target = target
                self.q = np.zeros(31)
                self.goal = np.zeros(31)
                self.events = []

            def plan(self, now):
                self.curve = SimpleNamespace(start_s=now)

        class Target:
            def __init__(self, reference, contract, axes, limits, cfg):
                self.axes = axes

        def switch(next_contract):
            return prepare_switch("place", cfg, candidate, contract, contract.owned, limits,
                np.zeros(31), np.ones(31), np.ones(31), Reset,
                lambda _: (next_contract, contract.owned, None, limits), lambda _: Target)

        prepared = switch(contract)
        self.assertEqual(prepared.config["recording_policy_id"], "place")
        other = SimpleNamespace(**(vars(contract) | {"action_indices": contract.action_indices[3:]}))
        with self.assertRaisesRegex(ValueError, "action_indices"):
            switch(other)


if __name__ == "__main__":
    unittest.main()
