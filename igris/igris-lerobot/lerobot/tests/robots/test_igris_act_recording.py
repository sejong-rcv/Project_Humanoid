"""Local video/dataset round trips only. No cameras or DDS participant."""

import json
import multiprocessing as mp
import os
import signal
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from lerobot.robots.igris_c.act_direct import inference_worker, write_feedback
from lerobot.robots.igris_c.act_policy import PolicyContract
from lerobot.robots.igris_c.act_recording import RolloutRecorder, recording_features, recording_frame
from lerobot.robots.igris_c.act_runtime import observe
from lerobot.robots.igris_c.act_server import validate_observation
from lerobot.robots.igris_c.direct_dds import DirectDDS

AXES = (0, 1, 2, *range(15, 29))
CONTRACT = SimpleNamespace(
    state_indices=AXES, action_indices=AXES, owned=AXES, fps=15.0, images={"head_cam": (32, 32, 3)}
)


def frame(seq=0, command_at=10.0, joint_tau_est=None):
    return recording_frame(
        CONTRACT,
        {
            "observation.state": np.zeros(17, np.float32),
            "observation.images.head_cam": np.full((32, 32, 3), 30 + seq, np.uint8),
        },
        np.full(17, 0.5),
        [*np.arange(31) / 100, command_at],
        stamp=10.001 + seq / 15,
        started=10.01 + seq / 15,
        finished=10.03 + seq / 15,
        seq=seq,
        task="test rollout",
        joint_tau_est=joint_tau_est,
    )


def policy_contract():
    return PolicyContract(
        {
            "type": "act",
            "n_obs_steps": 1,
            "n_action_steps": 1,
            "input_features": {
                "observation.state": {"type": "STATE", "shape": (17,)},
                "observation.images.head_cam": {"type": "VISUAL", "shape": (3, 32, 32)},
            },
            "output_features": {"action": {"shape": (17,)}},
        },
        {"fps": 15, "features": recording_features(CONTRACT)},
    )


def config():
    return {
        "record_dataset": True,
        "display_data": False,
        "dataset_repo_id": "test/rollout",
        "checkpoint": "/unused/checkpoint",
        "input_mode": "sample",
        "output_mode": "shadow",
    }


class ActRecordingTests(unittest.TestCase):
    def test_attention_overlay_round_trip_and_original_camera_preserved(self):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        cfg = config() | {"head_cam_attention": True, "tactile_attention": True}
        contract = SimpleNamespace(
            **(
                vars(CONTRACT)
                | {
                    "images": CONTRACT.images
                    | {"tactile_left_heatmap": (80, 320, 3), "tactile_right_heatmap": (80, 320, 3)}
                }
            )
        )
        maps = {
            "head_cam": np.array([[0.01, 0.04], [0.10, 0.20]], dtype=np.float32),
            "tactile_left_heatmap": np.array([[0.01, 0.03]], dtype=np.float32),
            "tactile_right_heatmap": np.array([[0.2, 0.1]], dtype=np.float32),
        }
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            recorder = RolloutRecorder(mp.get_context("spawn"), cfg, contract, output)
            try:
                recorder.wait_ready()
                for seq in range(3):
                    recorder.frames.put(
                        frame(seq)
                        | {
                            "_attention_maps": maps,
                            "observation.images.tactile_left_heatmap": np.full((80, 320, 3), 40, np.uint8),
                            "observation.images.tactile_right_heatmap": np.full((80, 320, 3), 60, np.uint8),
                        }
                    )
            finally:
                result = recorder.close()
            self.assertIsNone(result["error"])
            self.assertEqual(result["saved_episodes"], 1)
            dataset = LeRobotDataset("test/rollout", root=output / "dataset", video_backend="pyav")
            self.assertIn("observation.images.head_cam_attention", dataset.features)
            row = dataset[0]
            self.assertEqual(tuple(row["observation.images.head_cam_attention"].shape), (3, 32, 32))
            self.assertGreater(
                (row["observation.images.head_cam_attention"] - row["observation.images.head_cam"])
                .abs()
                .max(),
                0.05,
            )
            self.assertAlmostEqual(row["observation.head_cam_attention_mass"].item(), 0.35, places=5)
            self.assertNotIn("_attention_maps", dataset.features)
            for name, mass in (("tactile_left_heatmap", 0.04), ("tactile_right_heatmap", 0.3)):
                self.assertEqual(tuple(row[f"observation.images.{name}_attention"].shape), (3, 80, 320))
                self.assertAlmostEqual(row[f"observation.{name}_attention_mass"].item(), mass, places=5)
            self.assertFalse(
                np.array_equal(
                    row["observation.images.tactile_left_heatmap_attention"],
                    row["observation.images.tactile_right_heatmap_attention"],
                )
            )
            provenance = json.loads((output / "dataset/rollout_provenance.json").read_text())
            self.assertIn("first action", provenance["image_attention"])
            self.assertEqual(provenance["attention_images"], list(maps))

    def test_attention_stays_with_its_frame_when_stale_inference_resets_ensemble(self):
        ctx = mp.get_context("spawn")
        command = ctx.Array("d", 32)
        write_feedback(command, np.zeros(31), time.monotonic())
        calls, frames, messages = [], [], []
        grid = np.array([[0.1, 0.2]], np.float32)
        inference = Mock(contract=CONTRACT, server_pid=0, attention_maps={})

        def reset():
            inference.attention_maps = {}

        def predict(_observation):
            calls.append(1)
            inference.attention_maps = {"head_cam": grid.copy()}
            if len(calls) == 9:
                time.sleep(0.16)  # The ninth call is the first recorded frame, after warmup.
            return np.zeros(17)

        inference.side_effect = predict
        inference.reset.side_effect = reset
        with tempfile.TemporaryDirectory() as tmp:
            sample = Path(tmp) / "sample.npz"
            np.savez(
                sample,
                **{
                    "observation.state": np.zeros(17, np.float32),
                    "observation.images.head_cam": np.zeros((32, 32, 3), np.uint8),
                },
            )
            cfg = config() | {
                "inference_server": "/unused",
                "sample": str(sample),
                "dataset_task": "test",
                "head_cam_attention": True,
                "policy_stale_behavior": "hold",
            }
            with (
                patch("lerobot.robots.igris_c.act_server.RemoteActInference", return_value=inference),
                patch("signal.signal"),
            ):
                inference_worker(
                    cfg,
                    ctx.Array("d", 63),
                    SimpleNamespace(send=messages.append, close=lambda: None),
                    Mock(wait=Mock(side_effect=[False, True])),
                    SimpleNamespace(put_nowait=frames.append, close=lambda: None, join_thread=lambda: None),
                    command,
                )
        self.assertEqual([m[0] for m in messages], ["action"], messages)
        self.assertEqual(inference.attention_maps, {})
        self.assertIn("_attention_maps", frames[0])
        np.testing.assert_array_equal(frames[0]["_attention_maps"]["head_cam"], grid)

    def test_live_torque_reaches_dataset_without_changing_policy_input(self):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        contract = policy_contract()
        q = np.arange(31) / 100
        tau = (np.arange(31) - 20) / 4
        sample = SimpleNamespace(
            sample_info=SimpleNamespace(valid_data=True),
            header=SimpleNamespace(seq=1, sec=1, nanosec=0),
            joint_state=[SimpleNamespace(q=pos, tau_est=t) for pos, t in zip(q, tau, strict=True)],
            motor_state=[SimpleNamespace(tau_est=-999)] * 31,
        )
        dds = DirectDDS({})
        dds.readers = {
            "lowstate": SimpleNamespace(take=lambda **_: [sample]),
            "lowcmd": SimpleNamespace(take=lambda **_: [], get_matched_publications=lambda: []),
        }
        dds.poll()
        ctx = mp.get_context("spawn")
        shared, command = ctx.Array("d", 63), ctx.Array("d", 32)
        write_feedback(shared, dds.state["joint_q"], dds.state["low_at"], dds.state["joint_tau_est"])
        write_feedback(command, q, time.monotonic())
        camera = Mock()
        camera.async_read_with_timestamp.side_effect = lambda **_: (
            np.zeros((32, 32, 3), np.uint8),
            time.monotonic(),
        )
        calls = []

        def predict(observation):
            validate_observation(observation, contract)  # Actual resident-server input validation.
            calls.append(observation["observation.state"].copy())
            # A later LowState must not replace torque associated with this observation.
            if len(calls) == 9:
                write_feedback(shared, q + 1, time.monotonic(), tau + 100)
            return np.full(17, 0.5)

        inference = Mock(contract=contract, server_pid=0, side_effect=predict)
        frames, messages = [], []
        cfg = config() | {
            "input_mode": "live",
            "inference_server": "/unused",
            "sensors": None,
            "cameras": {},
            "tactile": {},
            "dataset_task": "test rollout",
        }
        with (
            patch("lerobot.robots.igris_c.act_server.RemoteActInference", return_value=inference),
            patch(
                "lerobot.robots.igris_c.act_runtime.make_sensors",
                return_value=({"head_cam": camera}, {}, None),
            ),
            patch("signal.signal"),
        ):
            inference_worker(
                cfg,
                shared,
                SimpleNamespace(send=messages.append, close=lambda: None),
                Mock(wait=Mock(side_effect=[False, True])),
                SimpleNamespace(put_nowait=frames.append, close=lambda: None, join_thread=lambda: None),
                command,
            )
        self.assertEqual([message[0] for message in messages], ["action"], messages)
        self.assertEqual(len(calls), 9)
        self.assertTrue(all(value.shape == (17,) for value in calls))
        self.assertEqual(len(frames), 1)
        value = frames[0]
        self.assertEqual(value["observation.state"].shape, (21,))
        self.assertEqual(value["observation.state"].dtype, np.float32)
        np.testing.assert_allclose(value["observation.state"][:17], q[list(AXES)])
        np.testing.assert_array_equal(value["observation.state"][17:], [-1.0, -0.75, 0.75, 1.0])
        np.testing.assert_allclose(value["action"], q[list(AXES)])
        np.testing.assert_array_equal(value["complementary_info.policy_action"], np.full(17, 0.5))
        self.assertIsNone(dds.writer)

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            recorder = RolloutRecorder(ctx, cfg, contract, output)
            try:
                recorder.wait_ready()
                recorder.frames.put(value)
            finally:
                result = recorder.close()
            self.assertIsNone(result["error"])
            self.assertEqual(result["saved_episodes"], 1)
            dataset = LeRobotDataset("test/rollout", root=output / "dataset", video_backend="pyav")
            np.testing.assert_array_equal(dataset[0]["observation.state"].numpy(), value["observation.state"])
            self.assertEqual(
                dataset.features["observation.state"]["names"][-4:],
                [
                    "left_shoulder_roll.tau_est_Nm",
                    "left_shoulder_yaw.tau_est_Nm",
                    "right_shoulder_roll.tau_est_Nm",
                    "right_shoulder_yaw.tau_est_Nm",
                ],
            )
            provenance = json.loads((output / "dataset/rollout_provenance.json").read_text())
            self.assertIn("LowState.joint_state[].tau_est", provenance["state"])

    def test_recording_rejects_missing_invalid_and_stale_torque(self):
        contract = policy_contract()
        camera = SimpleNamespace(async_read_with_timestamp=lambda **_: (np.zeros((32, 32, 3), np.uint8), 1.0))
        state = {"joint_q": np.zeros(31), "ages_s": {"lowstate": 0.0}}
        backend = SimpleNamespace(snapshot=lambda: state, clock=lambda: 1.0)
        for invalid in (None, np.zeros(30), np.full(31, np.nan), np.full(31, np.inf)):
            with self.subTest(invalid=invalid):
                state["joint_tau_est"] = invalid
                with self.assertRaisesRegex(ValueError, "joint_tau_est"):
                    observe(backend, {"head_cam": camera}, {}, contract, include_joint_torque=True)
        state["joint_tau_est"] = np.zeros(31)
        state["ages_s"]["lowstate"] = 0.2
        with self.assertRaises(TimeoutError):
            observe(backend, {"head_cam": camera}, {}, contract, include_joint_torque=True)
        with self.assertRaisesRegex(ValueError, "joint_tau_est"):
            frame(joint_tau_est=np.full(31, np.nan))

    def test_actual_command_mapping_is_distinct_from_policy_prediction(self):
        features = recording_features(CONTRACT)
        value = frame()
        np.testing.assert_allclose(value["action"], np.arange(31)[list(AXES)] / 100)
        np.testing.assert_array_equal(value["complementary_info.policy_action"], np.full(17, 0.5))
        self.assertEqual(features["action"]["names"][3], "left_shoulder_pitch.pos")
        self.assertEqual(value["complementary_info.monotonic_s"].dtype, np.float64)
        self.assertEqual(features["observation.state"]["shape"], (17,))
        self.assertEqual(value["observation.state"].shape, (17,))
        self.assertIsNone(frame(command_at=0))

    def test_save_and_load_video_episode_even_when_ctrl_c_reaches_child(self):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            recorder = RolloutRecorder(mp.get_context("spawn"), config(), CONTRACT, output)
            try:
                recorder.wait_ready()
                recorder.frames.put(frame(0))
                os.kill(recorder.process.pid, signal.SIGINT)
                for seq in range(1, 5):
                    recorder.frames.put(frame(seq))
            finally:
                result = recorder.close()
            self.assertIsNone(result["error"])
            self.assertEqual(result["frames"], 5)
            self.assertEqual(result["saved_episodes"], 1)
            self.assertEqual(result["encoder_dropped_frames"], 0)
            dataset = LeRobotDataset("test/rollout", root=output / "dataset", video_backend="pyav")
            self.assertEqual(len(dataset), 5)
            self.assertEqual(dataset.num_episodes, 1)
            for index in (0, 4):
                row = dataset[index]
                self.assertEqual(tuple(row["observation.images.head_cam"].shape), (3, 32, 32))
                np.testing.assert_allclose(row["action"].numpy(), frame(index)["action"])
                self.assertEqual(row["complementary_info.policy_seq"].item(), index)
                self.assertAlmostEqual(row["timestamp"].item(), index / 15, places=6)
            provenance = json.loads((output / "dataset/rollout_provenance.json").read_text())
            self.assertEqual(provenance["output_mode"], "shadow")

    def test_preflight_failure_saves_no_episode_and_never_overwrites(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            recorder = RolloutRecorder(mp.get_context("spawn"), config(), CONTRACT, output)
            try:
                recorder.wait_ready()
            finally:
                result = recorder.close()
            self.assertEqual(result["saved_episodes"], 0)
            info = (output / "dataset/meta/info.json").read_bytes()
            recorder = RolloutRecorder(mp.get_context("spawn"), config(), CONTRACT, output)
            try:
                with self.assertRaises(RuntimeError):
                    recorder.wait_ready()
            finally:
                result = recorder.close()
            self.assertIn("FileExistsError", result["error"])
            self.assertEqual((output / "dataset/meta/info.json").read_bytes(), info)

    def test_rerun_accepts_observations_and_both_actions_without_opening_devices(self):
        import rerun as rr

        from lerobot.utils.visualization_utils import log_visualization_data

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rollout.rrd"
            rr.init("act_recording_test")
            rr.save(path)
            value = frame()
            log_visualization_data(
                "rerun",
                observation={k: v for k, v in value.items() if k.startswith("observation.")},
                action={"sent_pjs": value["action"], "policy_pjs": value["complementary_info.policy_action"]},
                compress_images=True,
            )
            rr.rerun_shutdown()
            self.assertGreater(path.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
