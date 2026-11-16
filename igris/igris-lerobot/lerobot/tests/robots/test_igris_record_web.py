"""HTTP controls and real dataset round trip with synthetic robot inputs, no DDS."""

import copy
import http.client
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import draccus
import numpy as np
import pandas as pd

from lerobot.datasets.igris_schema import MOTOR_NAMES, POSITION_NAMES, TORQUE_NAMES
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.record_phases import PHASE_KEY, PHASE_LABELS
from lerobot.robots.igris_c.igris_c import joint_names
from lerobot.robots.igris_c.record_handoff import write_packet
from lerobot.robots.igris_c.record_web import DEFAULT_CUMULATIVE_REPO, DEFAULT_OUTPUT_DIR, RecordWebControl
from lerobot.scripts.lerobot_record import RecordConfig, record
from lerobot.teleoperators.igris_c.igris_c import IgrisCTeleop

ROOT = Path.cwd()
STAGED = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(STAGED / "examples/igris"))
SPEC = importlib.util.spec_from_file_location(
    "record_web_runner", STAGED / "examples/igris/run_record_web.py"
)
RUNNER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUNNER)


def wait_for(predicate, seconds=15):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("timed out waiting for test state")


def request(web, method, path, data=None, **headers):
    connection = http.client.HTTPConnection("127.0.0.1", web.server.server_port, timeout=3)
    try:
        connection.request(method, path, body=None if data is None else json.dumps(data), headers=headers)
        response = connection.getresponse()
        return response.status, response.read()
    finally:
        connection.close()


def test_worktree_launcher_reuses_environment_and_keeps_checkout_assets(tmp_path):
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    ros2 = tmp_path / "ros2"
    ros2.mkdir()
    (ros2 / "run.sh").write_text('export PYTHONPATH="$PWD/src"\nexec "$@"\n')
    fake_python = tmp_path / "bin/python"
    fake_python.parent.mkdir()
    fake_python.write_text('#!/bin/bash\nprintf "%s\\n" "$PWD" "$PYTHONPATH" "$@"\n')
    fake_python.chmod(0o755)
    result = subprocess.run(
        ["bash", str(STAGED / "examples/igris/record_web.sh"), "--web-port", "8131"],
        env=os.environ
        | {
            "PATH": f"{fake_python.parent}:{os.environ['PATH']}",
            "IGRIS_RUNTIME_LEROBOT": str(runtime),
            "IGRIS_DDS_INTERFACE": "test",
        },
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.splitlines() == [
        str(STAGED),
        f"{STAGED}/src:{STAGED}/src",
        str(STAGED / "examples/igris/run_record_web.py"),
        "--config_path",
        str(STAGED / "examples/igris/record_robot_local.yaml"),
        "--open-browser",
        "--web-port",
        "8131",
    ]


class FakeRobot:
    name = "igris_c"
    is_connected = False

    def __init__(self, cfg):
        self.config = cfg
        self.cameras = {"head_cam": object(), "tactile_left_heatmap": object()}
        self.action_features = {f"{name}.pos": float for name in joint_names()}
        self.observation_features = self.action_features | {
            "head_cam": (32, 48, 3),
            "tactile_left_heatmap": (32, 48, 3),
            "tactile_left_raw": (256,),
            "joint_tau_est_Nm": (31,),
            "motor_tau_est_Nm": (31,),
        }
        self.ticks = 0
        self.disconnects = 0
        self.sent_actions = []

    def connect(self):
        self.is_connected = True

    def disconnect(self):
        self.disconnects += 1
        self.is_connected = False

    def get_observation(self):
        self.ticks += 1
        return {k: index + float(self.ticks) / 100 for index, k in enumerate(self.action_features)} | {
            "head_cam": np.full((32, 48, 3), (180, 20, 40), np.uint8),
            "tactile_left_heatmap": np.full((32, 48, 3), (20, 100, 180), np.uint8),
            "tactile_left_raw": np.full(256, 0.3, np.float32),
            "joint_tau_est_Nm": np.arange(31, dtype=np.float32),
            "motor_tau_est_Nm": np.arange(31, dtype=np.float32) + 100,
        }

    def send_action(self, action):
        self.sent_actions.append(action.copy())
        return action


class FakeTeleop(IgrisCTeleop):
    def connect(self):
        self._latest = (np.arange(31) / 100 + 0.25).tolist()
        self._connected = True


class WebTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = draccus.parse(
            RecordConfig, config_path=ROOT / "examples/igris/record_robot_local.yaml", args=[]
        )

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.cfg = copy.deepcopy(self.config)
        self.cfg.dataset.push_to_hub = True
        self.cfg.dataset.episode_time_s = 30
        self.web = RecordWebControl(self.cfg, self.folder.name, port=0)
        self.addCleanup(self.web.close)
        self.headers = {"X-Record-Token": self.web.token, "Content-Type": "application/json"}
        self.start = {
            "action": "start",
            "name": "test_record",
            "num_episodes": 2,
            "instruction": "Pick up the box. 상자를 옮기세요.",
        }

    def send(self, data):
        status, body = request(self.web, "POST", "/command", data, **self.headers)
        self.assertEqual(status, 200, body)
        return json.loads(body)

    def test_page_is_idle_and_rejects_csrf_invalid_paths_and_duplicate_start(self):
        status, page = request(self.web, "GET", "/")
        self.assertEqual(status, 200)
        self.assertIn("Record Studio", page.decode())
        self.assertNotIn("<video", page.decode())
        self.assertNotIn("<img", page.decode())
        self.assertNotIn("pose-execute", page.decode())
        self.assertEqual(self.web.snapshot()["phase"], "idle")
        self.assertTrue(self.web.requests.empty())
        self.assertFalse(self.web.snapshot()["hardware_executed"])
        for headers in (
            {},
            {"X-Record-Token": "wrong"},
            self.headers | {"Origin": "http://evil.example"},
            self.headers | {"Host": "evil.example"},
        ):
            self.assertEqual(request(self.web, "POST", "/command", self.start, **headers)[0], 403)
        for changes in (
            {"name": "../escape"},
            {"name": "eval_test"},
            {"name": "bad--name"},
            {"num_episodes": True},
            {"num_episodes": 0},
            {"num_episodes": 1.1},
            {"instruction": " "},
            {"instruction": "x" * 2001},
        ):
            self.assertEqual(
                request(self.web, "POST", "/command", self.start | changes, **self.headers)[0], 400
            )
        self.send(self.start)
        cfg = self.web.requests.get_nowait()
        self.assertFalse(cfg.dataset.push_to_hub, "the web runner owns the post-finalize upload")
        self.assertTrue(cfg.dataset.private)
        self.assertEqual(self.web.snapshot()["upload_phase"], "pending")
        self.assertEqual(self.web.snapshot()["hub_repo_id"], DEFAULT_CUMULATIVE_REPO)
        self.assertNotEqual(cfg.dataset.repo_id, DEFAULT_CUMULATIVE_REPO)
        self.assertFalse(cfg.display_data)
        self.assertFalse(cfg.robot.allow_control)
        self.assertEqual(cfg.robot.type, "igris_c")
        self.assertTrue(cfg.teleop.require_lowcmd)
        self.assertTrue(cfg.igris_warehouse_schema)
        self.assertTrue(self.web.snapshot()["igris_warehouse_schema"])
        self.assertTrue(cfg.dataset.no_stamp)
        self.assertEqual(cfg.dataset.single_task, self.start["instruction"])
        self.assertEqual(Path(cfg.dataset.root).parent, Path(self.folder.name))
        self.assertFalse(self.config.dataset.push_to_hub, "standalone recording defaults to local storage")
        self.assertEqual(request(self.web, "POST", "/command", self.start, **self.headers)[0], 409)

    def test_round_trip_next_reset_and_episode_count_without_web_previews(self):
        from lerobot.robots.igris_c.record_poses import RecordPoses

        self.send(self.start)
        cfg = self.web.requests.get_nowait()
        robot, teleop = FakeRobot(cfg.robot), FakeTeleop(cfg.teleop)
        errors = []
        uploads = []

        def upload(source_root, repo_id, **kwargs):
            self.assertEqual(source_root, cfg.dataset.root)
            self.assertTrue((source_root / "meta/info.json").is_file())
            self.assertFalse(robot.is_connected)
            self.assertFalse(teleop.is_connected)
            self.assertTrue(self.web.pose_stop.is_set())
            status = json.loads(request(self.web, "GET", "/status")[1])
            self.assertEqual(status["phase"], "uploading")
            self.assertEqual(status["actions"], [])
            self.assertEqual(request(self.web, "POST", "/command", self.start, **self.headers)[0], 409)
            uploads.append((repo_id, kwargs))
            return {"revision": "commit123", "total_episodes": 202, "total_frames": 9000}

        def run():
            try:
                with (
                    patch("lerobot.scripts.lerobot_record.make_robot_from_config", return_value=robot),
                    patch(
                        "lerobot.scripts.lerobot_record.make_teleoperator_from_config", return_value=teleop
                    ),
                    patch(
                        "lerobot.scripts.lerobot_record.init_keyboard_listener",
                        side_effect=AssertionError("no keyboard"),
                    ),
                    patch.object(LeRobotDataset, "push_to_hub", side_effect=AssertionError("session push")),
                ):
                    dataset = record(cfg, web_control=self.web)
                    self.assertTrue(dataset._is_finalized)
                    with patch.dict(
                        sys.modules, {"lerobot.datasets.cumulative": SimpleNamespace(append_dataset=upload)}
                    ):
                        self.web.upload_dataset(dataset, cfg.dataset)
                self.web.finish()
            except BaseException as exc:
                errors.append(exc)
                self.web.finish(str(exc))

        worker = threading.Thread(target=run, daemon=True)
        worker.start()
        try:
            wait_for(lambda: self.web.snapshot()["frames"] >= 4 or errors)
            self.assertFalse(errors, errors)
            with self.assertRaises(RuntimeError):
                self.web.command({"action": "init_pose"})
            self.assertNotIn("observation", self.web.snapshot())
            self.assertEqual(request(self.web, "GET", "/observation/1/0.jpg")[0], 404)
            self.send({"action": "reset"})
            wait_for(lambda: self.web.snapshot()["phase"] == "ready" or errors)
            self.assertEqual(self.web.snapshot()["saved_episodes"], 0)
            self.assertEqual(self.web.snapshot()["discarded_episodes"], 1)
            ready_frames = self.web.snapshot()["frames"]
            ticks = robot.ticks
            time.sleep(0.2)
            self.assertGreater(robot.ticks, ticks, "sensor reads continue while ready")
            self.assertEqual(self.web.snapshot()["frames"], ready_frames)
            self.send({"action": "next"})
            wait_for(
                lambda: self.web.snapshot()["phase"] == "recording"
                and self.web.snapshot()["frames"] >= 4
                or errors
            )
            self.web.poses = RecordPoses(ROOT / "examples/igris/record_poses.json")
            self.web.state["pose_steps"] = self.web.poses.descriptors()

            def wait_frames():
                start_frame = self.web.snapshot()["frames"]
                wait_for(lambda: self.web.snapshot()["frames"] >= start_frame + 3 or errors)
                self.assertFalse(errors, errors)

            mailbox = Path(self.folder.name) / "status.json"

            def automatic_phases(action, stopped, update):
                update(phase_handoff={"directory": self.folder.name, "id": action, "lease": "test"})
                if action == "post_grasp_place":
                    update(pose_segment=1)
                    wait_frames()
                    update(pose_segment=2)
                    wait_frames()
                write_packet(
                    mailbox,
                    {
                        "at": time.monotonic(),
                        "active": True,
                        "phase": "enabled",
                        "session_status": "TOW3_BLENDING",
                        "reply": {"id": action, "lease": "test", "ok": True, "phase": "enabled"},
                    },
                )

            self.web.init_pose = SimpleNamespace(move=automatic_phases)
            for action, before, after in (("pre_pick", 1, 2), ("post_grasp_place", 4, 5)):
                self.send({"action": "pose", "pose": action})
                self.web.pose_thread.join(5)
                self.assertEqual(self.web.snapshot()["init_phase"], "complete")
                wait_frames()
                self.assertEqual(self.web.snapshot()["record_phase"], before)
                state = json.loads(mailbox.read_text())
                write_packet(
                    mailbox, state | {"at": time.monotonic(), "session_status": "TOW3_CONTINUOUS_TRACKING"}
                )
                wait_for(lambda expected=after: self.web.snapshot()["record_phase"] == expected or errors)
                wait_frames()

            def automatic_move(action, stopped, update):
                teleop._extract_lowcmd(SimpleNamespace(motors=[SimpleNamespace(q=0.75)] * 31))
                start_frame = self.web.snapshot()["frames"]
                wait_for(lambda: self.web.snapshot()["frames"] >= start_frame + 4)

            self.web.init_pose = SimpleNamespace(move=automatic_move)
            self.send({"action": "pose", "pose": "return_home"})
            self.web.pose_thread.join(5)
            self.assertEqual(self.web.snapshot()["init_phase"], "complete")
            teleop._extract_lowcmd(SimpleNamespace(motors=[SimpleNamespace(q=0.4)] * 31))
            start_frame = self.web.snapshot()["frames"]
            wait_for(lambda: self.web.snapshot()["frames"] >= start_frame + 4)
            self.send({"action": "next"})
            wait_for(lambda: self.web.snapshot()["phase"] == "ready" or errors)
            self.assertEqual(self.web.snapshot()["saved_episodes"], 1)
            self.send({"action": "next"})
            wait_for(
                lambda: self.web.snapshot()["phase"] == "recording"
                and self.web.snapshot()["frames"] >= 4
                or errors
            )
            self.send({"action": "next"})
            worker.join(20)
            self.assertFalse(worker.is_alive())
            self.assertFalse(errors, errors)
            self.assertEqual(self.web.snapshot()["phase"], "complete")
            self.assertEqual(self.web.snapshot()["saved_episodes"], 2)
            self.assertEqual(self.web.snapshot()["record_phase"], 1)
            self.assertEqual(uploads, [(DEFAULT_CUMULATIVE_REPO, {"private": True})])
            self.assertEqual(self.web.snapshot()["upload_phase"], "complete")
            self.assertEqual(
                self.web.snapshot()["hub_url"], f"https://huggingface.co/datasets/{DEFAULT_CUMULATIVE_REPO}"
            )
            self.assertEqual(self.web.snapshot()["hub_revision"], "commit123")
            self.assertEqual(self.web.snapshot()["hub_total_episodes"], 202)
            self.assertFalse(robot.is_connected)
            self.assertFalse(teleop.is_connected)
            dataset = LeRobotDataset(cfg.dataset.repo_id, root=cfg.dataset.root, video_backend="pyav")
            self.assertEqual(dataset.num_episodes, 2)
            row = dataset[0]
            self.assertEqual(row["task"], self.start["instruction"])
            self.assertEqual(row[PHASE_KEY].item(), 1)
            self.assertEqual(dataset.features[PHASE_KEY]["info"]["phase_labels"], PHASE_LABELS)
            axes = np.array([0, 1, 2, *range(15, 29)])
            self.assertEqual(tuple(row["observation.state"].shape), (17,))
            self.assertEqual(tuple(row["action"].shape), (17,))
            self.assertTrue(np.allclose(row["action"].numpy(), axes / 100 + 0.25))
            state = row["observation.state"].numpy()
            self.assertTrue(np.allclose(state - state[0], axes))
            for key in ("observation.state", "action"):
                self.assertEqual(tuple(dataset.features[key]["names"]), POSITION_NAMES)
                self.assertEqual(len(dataset.meta.stats[key]["mean"]), 17)
            self.assertTrue(all(len(action) == 31 for action in robot.sent_actions))
            first_episode = [dataset[i] for i in range(len(dataset)) if int(dataset[i]["episode_index"]) == 0]
            phases = [frame[PHASE_KEY].item() for frame in first_episode]
            self.assertEqual(sorted(set(phases)), [1, 2, 3, 4, 5, 6])
            self.assertEqual(phases, sorted(phases))
            self.assertTrue(
                all(dataset[i][PHASE_KEY].item() == 1 for i in range(len(first_episode), len(dataset)))
            )
            actions = np.stack([frame["action"].numpy() for frame in first_episode])
            for expected in (axes / 100 + 0.25, 0.75, 0.4):
                self.assertTrue(np.any(np.all(np.isclose(actions, expected), axis=1)))
            self.assertEqual(tuple(row["observation.images.head_cam"].shape), (3, 32, 48))
            self.assertEqual(tuple(row["observation.images.tactile_left_heatmap"].shape), (3, 32, 48))
            for key, offset in (("joint_tau_est_Nm", 0), ("motor_tau_est_Nm", 100)):
                np.testing.assert_array_equal(row[f"observation.{key}"], axes + offset)
                self.assertEqual(len(dataset.meta.stats[f"observation.{key}"]["mean"]), 17)
                expected_names = MOTOR_NAMES if key == "motor_tau_est_Nm" else TORQUE_NAMES
                self.assertEqual(tuple(dataset.features[f"observation.{key}"]["names"]), expected_names)
            self.assertNotIn("observation.tactile_left_raw", dataset.features)
            self.assertNotIn("observation.tactile_left_raw", dataset.meta.stats)
            self.assertNotIn("observation.tactile_left_raw", row)
            for folder in ("data", "meta/episodes"):
                for shard in Path(cfg.dataset.root).joinpath(folder).rglob("*.parquet"):
                    self.assertFalse(any("tactile_left_raw" in key for key in pd.read_parquet(shard).columns))
            self.assertTrue(list(Path(cfg.dataset.root).rglob("*.mp4")))
        finally:
            self.web.stop()
            worker.join(20)

    def test_phase_handover_requires_fresh_matching_tracking_and_ignores_old_episode(self):
        self.web._begin_phase("recording")
        generation = self.web.episode_generation
        handoff = {"directory": self.folder.name, "id": "pre_pick", "lease": "test"}
        self.web.update(episode_generation=generation, phase_handoff=handoff)
        valid = {
            "at": time.monotonic(),
            "active": True,
            "phase": "enabled",
            "session_status": "TOW3_CONTINUOUS_TRACKING",
            "reply": {"id": "pre_pick", "lease": "test", "ok": True, "phase": "enabled"},
        }
        for change in (
            {"at": time.monotonic() - 3},
            {"active": False},
            {"phase": "wait_c"},
            {"session_status": "TOW3_BLENDING"},
            {"reply": "invalid"},
            {"reply": valid["reply"] | {"id": "previous"}},
            {"reply": valid["reply"] | {"lease": "other"}},
            {"reply": valid["reply"] | {"ok": False}},
        ):
            write_packet(Path(self.folder.name) / "status.json", valid | change)
            self.assertEqual(self.web.frame_annotations()[PHASE_KEY].item(), 1)
        write_packet(Path(self.folder.name) / "status.json", valid)
        self.assertEqual(self.web.frame_annotations()[PHASE_KEY].item(), 2)
        self.web._begin_phase("recording")
        self.web.update(episode_generation=generation, phase_handoff=handoff, pose_segment=2)
        self.assertEqual(self.web.frame_annotations()[PHASE_KEY].item(), 1)
        self.assertIsNone(self.web.phase_handoff)
        self.web.update(phase_handoff=handoff, init_phase="error")
        self.assertEqual(self.web.frame_annotations()[PHASE_KEY].item(), 1)

    def test_home_phase_latches_until_next_episode(self):
        from lerobot.robots.igris_c.record_poses import RecordPoses

        self.web.poses = RecordPoses(ROOT / "examples/igris/record_poses.json")
        self.web.state["pose_steps"] = self.web.poses.descriptors()
        self.web.init_pose = SimpleNamespace(move=lambda action, stopped, update: update(pose_segment=2))
        self.web._begin_phase("recording")
        for action in ("return_home", "pre_pick", "post_grasp_place"):
            self.send({"action": "pose", "pose": action})
            self.web.pose_thread.join(2)
            self.assertEqual(self.web.frame_annotations()[PHASE_KEY].item(), 6)
        self.web._begin_phase("recording")
        self.assertEqual(self.web.frame_annotations()[PHASE_KEY].item(), 1)

    def test_explicit_hub_visibility_is_preserved(self):
        for private in (False, True):
            self.cfg.dataset.private = private
            self.send(self.start)
            cfg = self.web.requests.get_nowait()
            self.assertEqual(cfg.dataset.private, private)
            self.assertEqual(self.web.snapshot()["hub_private"], private)
            self.web.finish()

    def test_default_config_keeps_nonempty_datasets_local(self):
        self.assertFalse(self.config.dataset.push_to_hub)
        self.cfg.dataset.push_to_hub = False
        for target in (DEFAULT_CUMULATIVE_REPO, ""):
            with self.subTest(cumulative_repo_id=target):
                self.web.cumulative_repo_id = target
                self.send(self.start)
                cfg = self.web.requests.get_nowait()
                self.assertEqual(self.web.snapshot()["upload_phase"], "skipped")
                dataset = Mock(num_episodes=1)
                append = Mock()
                with patch.dict(
                    sys.modules, {"lerobot.datasets.cumulative": SimpleNamespace(append_dataset=append)}
                ):
                    self.web.upload_dataset(dataset, cfg.dataset)
                append.assert_not_called()
                dataset.push_to_hub.assert_not_called()
                self.web.finish()
                self.assertEqual(self.web.snapshot()["phase"], "complete")
                self.assertEqual(self.web.snapshot()["upload_phase"], "skipped")
                self.assertIsNone(self.web.snapshot()["hub_url"])
                self.assertNotIn("retry_upload", self.web.snapshot()["actions"])

    def test_missing_t5_drive_rejects_start_without_queuing_recording(self):
        self.web.output = DEFAULT_OUTPUT_DIR
        with patch.object(Path, "is_mount", return_value=False):
            status, body = request(self.web, "POST", "/command", self.start, **self.headers)
        self.assertEqual(status, 409)
        self.assertIn("T5_EVO is not mounted", body.decode())
        self.assertTrue(self.web.requests.empty())
        self.assertEqual(self.web.snapshot()["phase"], "idle")

    def test_mounted_t5_drive_queues_dataset_under_external_root(self):
        self.web.output = DEFAULT_OUTPUT_DIR
        with patch.object(Path, "is_mount", return_value=True):
            self.web.command(self.start)
        config = self.web.requests.get_nowait()
        self.assertEqual(config.dataset.root.parent, DEFAULT_OUTPUT_DIR)
        self.assertFalse(config.dataset.push_to_hub)

    def test_empty_dataset_skips_upload(self):
        dataset = Mock(num_episodes=0)
        self.web.upload_dataset(dataset, self.cfg.dataset)
        self.web.finish()
        dataset.push_to_hub.assert_not_called()
        self.assertEqual(self.web.snapshot()["upload_phase"], "skipped")
        self.assertIsNone(self.web.snapshot()["hub_url"])

    def test_upload_failure_preserves_local_files_and_next_start_clears_status(self):
        self.send(self.start)
        cfg = self.web.requests.get_nowait()
        cfg.dataset.root.mkdir()
        saved = cfg.dataset.root / "saved.parquet"
        saved.write_bytes(b"preserved local episode")
        dataset = Mock(num_episodes=1, repo_id=cfg.dataset.repo_id, root=cfg.dataset.root)
        append = Mock(side_effect=OSError("Hub unavailable"))
        with (
            patch.dict(sys.modules, {"lerobot.datasets.cumulative": SimpleNamespace(append_dataset=append)}),
            self.assertRaisesRegex(OSError, "Hub unavailable"),
        ):
            self.web.upload_dataset(dataset, cfg.dataset)
        self.web.finish("OSError: Hub unavailable")
        self.assertEqual(saved.read_bytes(), b"preserved local episode")
        self.assertEqual(self.web.snapshot()["upload_phase"], "error")
        self.assertEqual(self.web.snapshot()["phase"], "error")
        self.assertIsNone(self.web.snapshot()["hub_url"])
        self.assertIn("retry_upload", self.web.snapshot()["actions"])
        dataset.push_to_hub.assert_not_called()
        self.send(self.start)
        self.assertEqual(self.web.snapshot()["upload_phase"], "pending")
        self.assertIsNone(self.web.snapshot()["error"])
        self.assertNotIn("retry_upload", self.web.snapshot()["actions"])

    def test_failed_commit_can_retry_without_recording_or_pushing_a_session_repo(self):
        self.send(self.start)
        cfg = self.web.requests.get_nowait()
        cfg.dataset.root.mkdir()
        saved = cfg.dataset.root / "saved.parquet"
        saved.write_bytes(b"preserved")
        dataset = Mock(num_episodes=1, repo_id=cfg.dataset.repo_id, root=cfg.dataset.root)
        receipt = {"revision": "retry123", "total_episodes": 201, "total_frames": 8000}
        append = Mock(side_effect=[OSError("offline"), OSError("offline"), receipt])
        with patch.dict(sys.modules, {"lerobot.datasets.cumulative": SimpleNamespace(append_dataset=append)}):
            with self.assertRaisesRegex(OSError, "offline"):
                self.web.upload_dataset(dataset, cfg.dataset)
            self.web.finish("OSError: offline")
            for expected in ("error", "complete"):
                self.send({"action": "retry_upload"})
                self.web.upload_thread.join(5)
                self.assertFalse(self.web.upload_thread.is_alive())
                self.assertEqual(self.web.snapshot()["upload_phase"], expected)
        self.assertEqual(append.call_count, 3)
        for call in append.call_args_list:
            self.assertEqual(call.args, (cfg.dataset.root, DEFAULT_CUMULATIVE_REPO))
        self.assertEqual(saved.read_bytes(), b"preserved")
        self.assertTrue(self.web.requests.empty())
        dataset.push_to_hub.assert_not_called()
        self.assertEqual(self.web.snapshot()["hub_revision"], "retry123")
        self.assertEqual(self.web.snapshot()["hub_total_episodes"], 201)
        self.assertIsNone(self.web.snapshot()["error"])
        self.assertNotIn("retry_upload", self.web.snapshot()["actions"])

    def test_empty_cumulative_target_explicitly_enables_legacy_session_push(self):
        web = RecordWebControl(self.cfg, self.folder.name, port=0, cumulative_repo_id="")
        self.addCleanup(web.close)
        dataset = Mock(num_episodes=1, repo_id="test/session")
        web.upload_dataset(dataset, self.cfg.dataset)
        dataset.push_to_hub.assert_called_once_with(
            tags=self.cfg.dataset.tags, private=self.cfg.dataset.private
        )
        self.assertEqual(web.snapshot()["hub_url"], "https://huggingface.co/datasets/test/session")

    def test_runner_uploads_only_after_successful_record_and_finalize(self):
        for failure in (None, OSError("finalize failed")):
            with self.subTest(failure=failure):
                web, dataset = Mock(), Mock()
                web.closed.is_set.side_effect = [False, True]
                web.requests.get.return_value = self.cfg
                with (
                    patch.object(RUNNER, "RecordWebControl", return_value=web) as constructor,
                    patch.object(RUNNER, "InitPose"),
                    patch.object(RUNNER.signal, "signal"),
                    patch.object(RUNNER, "record", return_value=dataset, side_effect=failure),
                ):
                    RUNNER.main(["--web-port", "0"])
                self.assertEqual(constructor.call_args.args[1], DEFAULT_OUTPUT_DIR)
                self.assertEqual(constructor.call_args.kwargs["cumulative_repo_id"], DEFAULT_CUMULATIVE_REPO)
                if failure:
                    web.upload_dataset.assert_not_called()
                    web.finish.assert_called_once_with("OSError: finalize failed")
                else:
                    web.upload_dataset.assert_called_once_with(dataset, self.cfg.dataset)
                    web.finish.assert_called_once_with()
                web.close.assert_called_once()

    def test_standalone_warehouse_record_commits_only_after_successful_cleanup(self):
        from lerobot.datasets.cumulative import DEFAULT_REPO_ID

        for failure in (False, True):
            with self.subTest(failure=failure):
                cfg = copy.deepcopy(self.cfg)
                cfg.dataset.push_to_hub = True
                cfg.dataset.root = Path(self.folder.name) / f"standalone_{failure}"
                cfg.dataset.num_episodes = 2 if failure else 1
                cfg.dataset.episode_time_s = 0.1
                cfg.dataset.reset_time_s = 0
                cfg.display_data = cfg.play_sounds = False
                robot, teleop = FakeRobot(cfg.robot), FakeTeleop(cfg.teleop)
                observe = robot.get_observation

                def observation(failure=failure, robot=robot, observe=observe):
                    if failure and robot.ticks >= 2:
                        raise OSError("sensor failed after saved episode")
                    return observe()

                robot.get_observation = observation

                def upload(source_root, repo_id, cfg=cfg, robot=robot, teleop=teleop, **kwargs):
                    self.assertEqual(source_root, cfg.dataset.root)
                    self.assertEqual(repo_id, DEFAULT_REPO_ID)
                    self.assertEqual(kwargs, {"private": True})
                    self.assertFalse(robot.is_connected)
                    self.assertFalse(teleop.is_connected)
                    info = json.loads((source_root / "meta/info.json").read_text())
                    self.assertEqual(info["features"]["action"]["shape"], [17])
                    self.assertNotIn("observation.tactile_left_raw", info["features"])
                    return {"revision": "standalone123", "total_episodes": 201, "total_frames": 8000}

                with (
                    patch("lerobot.scripts.lerobot_record.make_robot_from_config", return_value=robot),
                    patch(
                        "lerobot.scripts.lerobot_record.make_teleoperator_from_config", return_value=teleop
                    ),
                    patch(
                        "lerobot.scripts.lerobot_record.init_keyboard_listener",
                        return_value=(
                            None,
                            {"exit_early": False, "stop_recording": False, "rerecord_episode": False},
                        ),
                    ),
                    patch("lerobot.datasets.cumulative.append_dataset", side_effect=upload) as append,
                    patch.object(LeRobotDataset, "push_to_hub", side_effect=AssertionError("session push")),
                ):
                    if failure:
                        with self.assertRaisesRegex(OSError, "sensor failed"):
                            record(cfg)
                        append.assert_not_called()
                        info = json.loads((cfg.dataset.root / "meta/info.json").read_text())
                        self.assertEqual(info["total_episodes"], 1)
                    else:
                        dataset = record(cfg)
                        self.assertTrue(dataset._is_finalized)
                        append.assert_called_once()
                self.assertFalse(robot.is_connected)
                self.assertFalse(teleop.is_connected)

    def test_warehouse_schema_requires_passive_full_torque_recording(self):
        for field, value in (("allow_control", True), ("record_joint_torque", False)):
            cfg = copy.deepcopy(self.cfg)
            setattr(cfg.robot, field, value)
            with self.assertRaisesRegex(ValueError, "igris_warehouse_schema"):
                cfg.__post_init__()

    def test_stop_and_automatic_end_do_not_save_empty_or_ready_frames(self):
        for action in ("stop", "reset", None):
            with self.subTest(action=action):
                self.web.events.update(stop_recording=False)
                self.web.update(saved_episodes=0)
                dataset = SimpleNamespace(
                    root="unused",
                    repo_id="test/x",
                    save_episode=Mock(),
                    clear_episode_buffer=Mock(),
                    has_pending_frames=lambda action=action: action is not None,
                )
                timer = Mock()
                cfg = copy.deepcopy(self.cfg)
                cfg.dataset.num_episodes = 1

                def loop(action=action, **kwargs):
                    if "dataset" in kwargs:
                        if action:
                            self.web.command({"action": action})
                    else:
                        self.web.command({"action": "stop"})

                self.web.record_episodes(loop, dataset, cfg, timer)
                self.assertEqual(dataset.save_episode.call_count, int(action == "stop"))
                self.assertEqual(dataset.clear_episode_buffer.call_count, int(action == "reset"))
                self.assertEqual(self.web.snapshot()["saved_episodes"], int(action == "stop"))

    def test_pose_blocks_start_and_next_until_worker_returns(self):
        entered, release = threading.Event(), threading.Event()

        def pose(stopped, update):
            entered.set()
            release.wait(3)

        self.web.init_pose = pose
        self.send({"action": "init_pose"})
        self.assertTrue(entered.wait(1))
        self.assertEqual(self.web.snapshot()["actions"], ["stop"])
        self.assertEqual(request(self.web, "POST", "/command", self.start, **self.headers)[0], 409)
        self.send({"action": "stop"})
        self.assertTrue(self.web.pose_stop.is_set())
        release.set()
        self.web.pose_thread.join(3)

    def test_partial_connect_and_finalize_failure_release_both_devices(self):
        self.send(self.start)
        cfg = self.web.requests.get_nowait()
        robot, teleop = FakeRobot(cfg.robot), FakeTeleop(cfg.teleop)
        teleop.connect = Mock(side_effect=RuntimeError("no LowCmd"))
        teleop.disconnect = Mock()
        dataset = Mock()
        dataset.finalize.side_effect = OSError("disk full")
        with (
            patch("lerobot.scripts.lerobot_record.make_robot_from_config", return_value=robot),
            patch("lerobot.scripts.lerobot_record.make_teleoperator_from_config", return_value=teleop),
            patch("lerobot.scripts.lerobot_record.LeRobotDataset.create", return_value=dataset),
            self.assertRaisesRegex(OSError, "disk full"),
        ):
            record(cfg, web_control=self.web)
        self.assertEqual(robot.disconnects, 1)
        teleop.disconnect.assert_called_once()

    def test_named_pose_can_run_during_recording_and_stop_without_ending_episode(self):
        from lerobot.robots.igris_c.record_poses import RecordPoses

        self.web.poses = RecordPoses(ROOT / "examples/igris/record_poses.json")
        self.web.state["pose_steps"] = self.web.poses.descriptors()
        entered, release = threading.Event(), threading.Event()

        def move(action, stopped, update):
            self.assertEqual(action, "post_grasp_place")
            entered.set()
            release.wait(3)

        self.web.init_pose = SimpleNamespace(move=move)
        self.web.update(phase="recording")
        self.send({"action": "pose", "pose": "post_grasp_place"})
        self.assertTrue(entered.wait(1))
        self.assertEqual(self.web.snapshot()["phase"], "recording")
        self.assertNotIn("next", self.web.snapshot()["actions"])
        self.assertEqual(
            request(self.web, "POST", "/command", {"action": "pose", "pose": "return_home"}, **self.headers)[
                0
            ],
            409,
        )
        self.send({"action": "pose_stop"})
        self.assertTrue(self.web.pose_stop.is_set())
        self.assertFalse(self.web.events["stop_recording"])
        release.set()
        self.web.pose_thread.join(3)
        self.assertIn("next", self.web.snapshot()["actions"])
        for removed in ("home", "post_grasp", "place"):
            self.assertEqual(
                request(self.web, "POST", "/command", {"action": "pose", "pose": removed}, **self.headers)[0],
                400,
            )
        self.assertEqual(
            request(self.web, "POST", "/command", {"action": "pose", "pose": "../bad"}, **self.headers)[0],
            400,
        )

    def test_preview_only_disables_every_robot_and_record_action(self):
        self.web.preview_only = True
        self.assertEqual(self.web.snapshot()["actions"], [])
        for data in (self.start, {"action": "init_pose"}):
            self.assertEqual(request(self.web, "POST", "/command", data, **self.headers)[0], 409)
        self.assertEqual(request(self.web, "GET", "/pose-preview/../../etc/passwd")[0], 404)

    def test_unsafe_or_umi_config_is_rejected(self):
        cfg = copy.deepcopy(self.cfg)
        cfg.robot.allow_control = True
        with self.assertRaises(ValueError):
            RecordWebControl(cfg, self.folder.name, port=0)
        cfg.robot.allow_control = False
        cfg.teleop.require_lowcmd = False
        with self.assertRaises(ValueError):
            RecordWebControl(cfg, self.folder.name, port=0)


class InitPoseTests(unittest.TestCase):
    def test_three_pose_goals_preserve_unselected_axes_and_order_turns(self):
        from lerobot.robots.igris_c.record_poses import RecordPoses

        poses = RecordPoses(ROOT / "examples/igris/record_poses.json")
        self.assertEqual(
            [item["id"] for item in poses.descriptors()], ["pre_pick", "post_grasp_place", "return_home"]
        )
        q = np.arange(31, dtype=float) / 100
        for action in ("return_home", "pre_pick", "post_grasp_place", "return_home"):
            goals = poses.goals(action, q)
            for goal in goals:
                np.testing.assert_array_equal(
                    goal[[1, 2, *range(3, 15), 29, 30]], q[[1, 2, *range(3, 15), 29, 30]]
                )
            if action == "pre_pick":
                np.testing.assert_array_equal(goals[0][15:29], q[15:29])
                self.assertEqual(goals[0][0], 0.844)
            else:
                self.assertEqual(len(goals), 2)
                self.assertEqual(goals[0][0], q[0])
                arms = poses.home if action == "return_home" else poses.post
                for goal in goals:
                    np.testing.assert_array_equal(goal[15:29], arms)
                self.assertEqual(goals[1][0], 0 if action == "return_home" else -1.266)
            q = goals[-1]
        q[15] += 0.5
        with self.assertRaisesRegex(ValueError, "먼저"):
            poses.goals("pre_pick", q)
        with self.assertRaises(ValueError):
            poses.goals("unknown", q)

    def test_return_yaw_waits_for_arm_arrival_and_all_segments_preflight_before_writer(self):
        self.check_arm_then_yaw("return_home")

    def test_post_grasp_then_place_allows_arm_contact_but_requires_waist_arrival(self):
        self.check_arm_then_yaw("post_grasp_place")

    def check_arm_then_yaw(self, action):
        from lerobot.robots.igris_c.record_poses import RecordPoses

        cases = ("track", "stalled", "unsafe_later_goal")
        if action == "post_grasp_place":
            cases = ("track", "contact", "yaw_stalled", "unsafe_later_goal")
        for case in cases:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as folder:
                track = case in ("track", "contact")
                poses = RecordPoses(ROOT / "examples/igris/record_poses.json")
                move = RUNNER.InitPose(ROOT / "examples/igris/act_inference_1kg40.yaml", folder, poses)
                move.cfg["stop_file"] = str(Path(folder) / "stop")
                handoff = MagicMock()
                handoff.__enter__.return_value = handoff
                q = np.zeros(31)
                q[15:29] = poses.post if action == "return_home" else poses.home
                q[0] = -1.266 if action == "return_home" else 0.844
                initial = q.copy()
                if case == "unsafe_later_goal":
                    goals = poses.goals(action, q)
                    goals[1][0] = 100.0
                    poses.goals = Mock(return_value=goals)
                clock = [100.0]
                stopped = Mock()
                stopped.is_set.return_value = False
                stopped.wait.side_effect = lambda seconds, clock=clock: clock.__setitem__(
                    0, clock[0] + seconds
                )
                dds = Mock()
                dds.snapshot.side_effect = lambda q=q, initial=initial: {
                    "joint_q": q.copy(),
                    "web": {
                        "command": {"position": initial.copy(), "kp": np.full(31, 10.0), "kd": np.ones(31)}
                    },
                }
                commands = []

                def write(
                    message, commands=commands, track=track, q=q, case=case, initial=initial, poses=poses
                ):
                    commands.append(message.q.copy())
                    if track or case == "yaw_stalled":
                        q[:] = message.q
                    if case in ("contact", "yaw_stalled"):
                        # Recorded box contact left a 0.26389-rad shoulder-yaw offset.
                        q[17] = max(q[17], poses.post[2] + 0.26389)
                    if case == "yaw_stalled":
                        q[0] = initial[0]

                dds.writer.write.side_effect = write
                with (
                    patch.object(RUNNER, "DirectDDS", return_value=dds),
                    patch.object(RUNNER, "ViserTowHandoff", return_value=handoff),
                    patch.object(
                        RUNNER,
                        "lowcmd",
                        side_effect=lambda types, q, *args: SimpleNamespace(
                            q=q.copy(), serialize=lambda: b"mock"
                        ),
                    ),
                    patch.object(RUNNER.time, "monotonic", side_effect=lambda clock=clock: clock[0]),
                ):
                    if case == "unsafe_later_goal":
                        with self.assertRaises(ValueError):
                            move.move(action, stopped, lambda **values: None)
                    elif track:
                        move.move(action, stopped, lambda **values: None)
                    else:
                        with self.assertRaises(TimeoutError):
                            move.move(action, stopped, lambda **values: None)
                dds.close.assert_called_once()
                result = json.loads(next(Path(folder).rglob("result.json")).read_text())
                if case == "unsafe_later_goal":
                    dds.arm.assert_not_called()
                    dds.writer.write.assert_not_called()
                    continue
                self.assertGreaterEqual(result["timing_s"]["first_command"], 3.0)
                dds.connect.assert_called_once()
                dds.arm.assert_called_once_with(True)
                commands = np.asarray(commands)
                changed_yaw = np.flatnonzero(abs(commands[:, 0] - initial[0]) > 1e-8)
                if track or action == "post_grasp_place":
                    self.assertGreater(len(changed_yaw), 0)
                    arms = poses.home if action == "return_home" else poses.post
                    np.testing.assert_allclose(
                        commands[changed_yaw[0] :, 15:29],
                        np.tile(arms, (len(commands) - changed_yaw[0], 1)),
                        atol=1e-10,
                    )
                    self.assertAlmostEqual(commands[-1, 0], 0.0 if action == "return_home" else -1.266)
                else:
                    self.assertEqual(len(changed_yaw), 0)
                if action == "post_grasp_place":
                    arm_end = result["segments"][0]["events"][-1]
                    self.assertEqual(arm_end["completion_criterion"], "trajectory_complete")
                    self.assertEqual(arm_end["arrival_axes"], [])
                    self.assertEqual(result["segments"][1]["events"][0]["at"], arm_end["at"])
                    if case == "yaw_stalled":
                        self.assertIn("waist_yaw", result["error"])
                    else:
                        self.assertIsNone(result["error"])
                        self.assertEqual(result["segments"][1]["events"][-1]["arrival_axes"], [0, 1, 2])
                    if case == "contact":
                        self.assertGreater(abs(q[17] - poses.post[2]), 0.2)

    def test_return_trajectory_arrival_and_writer_release_with_ideal_feedback(self):
        with tempfile.TemporaryDirectory() as folder:
            move = RUNNER.InitPose(ROOT / "examples/igris/act_inference_1kg40.yaml", folder)
            move.cfg["stop_file"] = str(Path(folder) / "stop")
            move.cfg["sender_gap_gate"] = True
            move.cfg["tracking_error_gate"] = True
            pose = json.loads(Path(move.cfg["pregrasp_pose"]).read_text())
            q = np.zeros(31)
            q[RUNNER.UPPER_BODY] = pose["positions"]
            q[15] += 0.1
            initial = q.copy()
            clock = [100.0]
            stopped = Mock()
            stopped.is_set.return_value = False
            stopped.wait.side_effect = lambda seconds: clock.__setitem__(0, clock[0] + seconds)
            dds = Mock()
            dds.snapshot.side_effect = lambda: {
                "joint_q": q.copy(),
                "web": {"command": {"position": initial.copy(), "kp": np.full(31, 10.0), "kd": np.ones(31)}},
            }
            commands = []

            def write(message):
                q[:] = message.q
                commands.append(q.copy())

            dds.writer.write.side_effect = write
            handoff = MagicMock()
            handoff.__enter__.return_value = handoff

            def resume_after_close(*errors):
                dds.close.assert_called_once()
                self.assertEqual(errors, (None, None, None))
                return False

            handoff.__exit__.side_effect = resume_after_close

            def message(types, q, kp, kd, seq, frame):
                return SimpleNamespace(q=q.copy(), serialize=lambda: b"mock")

            with (
                patch.object(RUNNER, "DirectDDS", return_value=dds),
                patch.object(RUNNER, "lowcmd", side_effect=message),
                patch.object(RUNNER, "ViserTowHandoff", return_value=handoff),
                patch.object(RUNNER.time, "monotonic", side_effect=lambda: clock[0]),
            ):
                move(stopped, lambda **values: None)
            dds.arm.assert_called_once_with(True)
            dds.close.assert_called_once()
            self.assertGreater(len(commands), 300)
            self.assertTrue(np.allclose(commands[-1][RUNNER.UPPER_BODY], pose["positions"]))
            unowned = [i for i in range(31) if i not in RUNNER.UPPER_BODY]
            self.assertTrue(np.allclose(np.asarray(commands)[:, unowned], initial[unowned]))
            result = json.loads(next(Path(folder).rglob("result.json")).read_text())
            self.assertIsNone(result["error"])
            self.assertEqual(result["dds_writes"], len(commands))
            self.assertEqual(result["events"][-1]["phase"], "waiting")
            self.assertGreaterEqual(result["timing_s"]["preflight_complete"], 3.0)
            self.assertGreaterEqual(result["timing_s"]["moving"], 3.5)

    def test_standalone_keeps_direct_dds_recent_writer_rejection(self):
        with tempfile.TemporaryDirectory() as folder:
            move = RUNNER.InitPose(ROOT / "examples/igris/act_inference_1kg40.yaml", folder)
            move.cfg["stop_file"] = str(Path(folder) / "stop")
            q = np.zeros(31)
            q[RUNNER.UPPER_BODY] = json.loads(Path(move.cfg["pregrasp_pose"]).read_text())["positions"]
            clock = [100.0]
            stopped = Mock()
            stopped.is_set.return_value = False
            stopped.wait.side_effect = lambda seconds: clock.__setitem__(0, clock[0] + seconds)
            dds = Mock()
            probe = RUNNER.DirectDDS(move.cfg)

            def snapshot():
                if clock[0] >= 100.2:
                    probe.foreign_at = clock[0]
                return {
                    "joint_q": q.copy(),
                    "web": {"command": {"position": q.copy(), "kp": np.full(31, 10.0), "kd": np.ones(31)}},
                }

            dds.snapshot.side_effect = snapshot
            probe.snapshot = snapshot
            dds.arm.side_effect = probe.arm
            handoff = MagicMock()
            handoff.__enter__.return_value = handoff
            with (
                patch.object(RUNNER, "DirectDDS", return_value=dds),
                patch.object(RUNNER, "ViserTowHandoff", return_value=handoff),
                patch.object(RUNNER, "lowcmd"),
                patch.object(RUNNER.time, "monotonic", side_effect=lambda: clock[0]),
                self.assertRaisesRegex(RuntimeError, "quiet for three seconds"),
            ):
                move(stopped, lambda **values: None)
            dds.arm.assert_called_once_with(True)
            dds.writer.write.assert_not_called()
            dds.close.assert_called_once()
            result = json.loads(next(Path(folder).rglob("result.json")).read_text())
            self.assertFalse(result["hardware_executed"])
            self.assertNotIn("first_command", result["timing_s"])

    def test_viser_path_sends_goals_without_creating_a_second_writer(self):
        from lerobot.robots.igris_c.record_poses import RecordPoses

        with tempfile.TemporaryDirectory() as folder:
            poses = RecordPoses(ROOT / "examples/igris/record_poses.json")
            move = RUNNER.InitPose(
                ROOT / "examples/igris/act_inference_1kg40.yaml", folder, poses=poses, handoff_root=folder
            )
            for action, automatic in (
                ("pre_pick", True),
                ("post_grasp_place", True),
                ("return_home", False),
                (None, False),
            ):
                with (
                    self.subTest(action=action),
                    patch.object(RUNNER, "ViserTowHandoff") as handoff,
                    patch.object(RUNNER, "DirectDDS") as dds,
                    patch.object(move, "_execute") as execute,
                ):
                    if action is None:
                        move(threading.Event(), Mock())
                    else:
                        move.move(action, threading.Event(), Mock())
                    self.assertEqual(handoff.call_args.kwargs, {"auto_resume": automatic})
                    dds.assert_not_called()
                    execute.assert_not_called()
                    worker = handoff.return_value.__enter__.return_value
                    worker.execute.assert_called_once()
                    request = worker.execute.call_args.args[0]
                    self.assertEqual(request["action"], action or "init_pose")
                    self.assertEqual(request["start_tolerance"], 0.2)
                    self.assertEqual(move.cfg["start_tolerance"], 0.4)
                    self.assertNotIn("initial_q", request)
                    self.assertEqual(request["limits"], {"velocity": 3.5, "acceleration": 3.0, "jerk": 100.0})
                    if action:
                        self.assertEqual(request["segments"], poses.motion_request(action)["segments"])

    def test_viser_arrival_preserves_stricter_config_tolerance(self):
        with tempfile.TemporaryDirectory() as folder:
            move = RUNNER.InitPose(
                ROOT / "examples/igris/act_inference_1kg40.yaml", folder, handoff_root=folder
            )
            for tolerance in (0.1, 0.2, 0.4):
                with self.subTest(tolerance=tolerance), patch.object(RUNNER, "ViserTowHandoff") as handoff:
                    move.cfg["start_tolerance"] = tolerance
                    move(threading.Event(), Mock())
                    worker = handoff.return_value.__enter__.return_value
                    request = worker.execute.call_args.args[0]
                    self.assertEqual(request["start_tolerance"], min(tolerance, 0.2))
                    self.assertEqual(move.cfg["start_tolerance"], tolerance)

    def test_failed_viser_handoff_never_constructs_dds(self):
        with tempfile.TemporaryDirectory() as folder:
            move = RUNNER.InitPose(
                ROOT / "examples/igris/act_inference_1kg40.yaml", folder, handoff_root=folder
            )
            with patch.object(RUNNER, "DirectDDS") as dds, self.assertRaises(RuntimeError):
                move(threading.Event(), lambda **values: None)
            dds.assert_not_called()

    def test_cancel_and_foreign_writer_failure_never_arm(self):
        with tempfile.TemporaryDirectory() as folder:
            move = RUNNER.InitPose(ROOT / "examples/igris/act_inference_1kg40.yaml", folder)
            for cancel in (True, False):
                stopped = threading.Event()
                if cancel:
                    stopped.set()
                fake_dds = Mock()
                fake_dds.snapshot.side_effect = RuntimeError("foreign writer")
                with (
                    patch.object(RUNNER, "DirectDDS", return_value=fake_dds),
                    self.assertRaises((InterruptedError, RuntimeError)),
                ):
                    move(stopped, lambda **values: None)
                fake_dds.arm.assert_not_called()
                fake_dds.close.assert_called_once()
            results = [json.loads(p.read_text()) for p in Path(folder).rglob("result.json")]
            self.assertEqual(len(results), 2)
            self.assertTrue(all(not r["hardware_executed"] and r["dds_writes"] == 0 for r in results))


if __name__ == "__main__":
    unittest.main()
