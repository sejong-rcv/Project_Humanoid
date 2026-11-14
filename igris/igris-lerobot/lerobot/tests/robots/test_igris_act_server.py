"""Resident-model protocol tests using local pipes; no model download or robot I/O."""

import io
import multiprocessing as mp
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from lerobot.robots.igris_c import act_server


class ResidentInference(unittest.TestCase):
    def setUp(self):
        self.contract = SimpleNamespace(
            owned=(0, 1),
            state_indices=(0, 1),
            images={"head_cam": (2, 2, 3), "tactile_left_heatmap": (2, 2, 3)},
        )
        self.identity = {"weights": "one"}
        self.lock = threading.Lock()
        self.clients, self.threads = [], []
        contract = self.contract

        class Inference:
            def __init__(self):
                self.contract = contract
                self.total_calls = 0
                self.steps = 0

            def reset(self):
                self.steps = 0

            def __call__(self, observation):
                self.steps += 1
                self.total_calls += 1
                self.last_observation = observation
                return np.array([observation["observation.state"][0], self.steps])

        self.inference = Inference()
        self.observation = {
            "observation.state": np.array([0.2, 0.3], np.float32),
            "observation.images.head_cam": np.zeros((2, 2, 3), np.uint8),
            "observation.images.tactile_left_heatmap": np.zeros((2, 2, 3), np.uint8),
        }

    def tearDown(self):
        for client in self.clients:
            client.close()
        for thread in self.threads:
            thread.join(2)
            self.assertFalse(thread.is_alive(), "server session failed to release on disconnect")

    def connect(self, identity=None, **cfg):
        local, remote = mp.Pipe()
        thread = threading.Thread(
            target=act_server.handle_client,
            args=(remote, self.inference, self.identity, self.lock),
            daemon=True,
        )
        self.threads.append(thread)
        thread.start()
        with (
            patch.object(act_server, "model_spec", return_value=(identity or self.identity, {}, {})),
            patch.object(act_server, "PolicyContract", return_value=self.contract),
            patch.object(act_server, "Client", return_value=local),
        ):
            client = act_server.RemoteActInference({"inference_server": "/unused.sock", **cfg})
        self.clients.append(client)
        return client

    def test_attention_round_trip_and_reset_never_reuses_previous_map(self):
        self.identity["head_cam_attention"] = True
        self.identity["tactile_attention"] = True
        self.inference.attention_maps = {
            "head_cam": np.array([[0.1, 0.2], [0.05, 0.15]], dtype=np.float32),
            "tactile_left_heatmap": np.array([[0.1, 0.2]], dtype=np.float32),
        }
        client = self.connect(head_cam_attention=True, tactile_attention=True)
        np.testing.assert_allclose(client(self.observation), [0.2, 1])
        for key, value in self.inference.attention_maps.items():
            np.testing.assert_array_equal(client.attention_maps[key], value)
        client.reset()
        self.assertEqual(client.attention_maps, {})
        self.inference.attention_maps["head_cam"] = np.array([[float("nan")]], dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "attention"):
            client(self.observation)

    def test_model_reused_but_ensemble_reset_between_sessions(self):
        client = self.connect()
        np.testing.assert_allclose(client(self.observation), [0.2, 1])
        np.testing.assert_allclose(client(self.observation), [0.2, 2])
        client.reset()
        np.testing.assert_allclose(client(self.observation), [0.2, 1])
        client.close()
        self.threads[-1].join(2)
        second = self.connect()
        np.testing.assert_allclose(second(self.observation), [0.2, 1])
        self.assertEqual(self.inference.total_calls, 4)

    def test_joint_torque_env_round_trip_and_client_server_validation(self):
        self.contract.joint_tau_indices = tuple(range(17))
        tau = np.arange(17, dtype=np.float32) - 10
        self.observation["observation.environment_state"] = tau
        client = self.connect()
        client(self.observation)
        np.testing.assert_array_equal(self.inference.last_observation["observation.environment_state"], tau)
        with self.assertRaisesRegex(ValueError, "features differ"):
            client({k: v for k, v in self.observation.items() if k != "observation.environment_state"})
        bad = self.observation | {"observation.environment_state": np.full(17, np.nan)}
        with self.assertRaisesRegex(ValueError, "environment_state"):
            client(bad)
        with io.BytesIO() as buffer:
            np.savez(buffer, **bad)
            act_server.send_json(client.connection, {"op": "infer"})
            client.connection.send_bytes(buffer.getvalue())
        with self.assertRaisesRegex(RuntimeError, "environment_state"):
            client._reply()
        self.assertEqual(self.inference.total_calls, 1)

    def test_busy_and_different_model_rejected_without_resetting_owner(self):
        client = self.connect()
        client(self.observation)
        with self.assertRaisesRegex(RuntimeError, "busy"):
            self.connect()
        with self.assertRaisesRegex(RuntimeError, "differs"):
            self.connect({"weights": "other"})
        np.testing.assert_allclose(client(self.observation), [0.2, 2])

    def test_server_validates_payload_even_if_client_validation_bypassed(self):
        client = self.connect()
        bad = self.observation | {"observation.state": np.array([np.nan, 0])}
        with io.BytesIO() as buffer:
            np.savez(buffer, **bad)
            act_server.send_json(client.connection, {"op": "infer"})
            client.connection.send_bytes(buffer.getvalue())
        with self.assertRaisesRegex(RuntimeError, "invalid observation"):
            client._reply()
        self.assertEqual(self.inference.total_calls, 0)

    def test_identity_detects_normalization_ensemble_or_attention_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_text('{"temporal_ensemble_coeff": 0.01}')
            (root / "normalizer.safetensors").write_bytes(b"one")
            info = root / "info.json"
            info.write_text("{}")
            cfg = {"checkpoint": tmp, "dataset_info": str(info), "device": "cpu"}
            original, _, _ = act_server.model_spec(cfg)
            (root / "normalizer.safetensors").write_bytes(b"two")
            changed, _, _ = act_server.model_spec(cfg)
            self.assertNotEqual(original, changed)
            changed, _, _ = act_server.model_spec(cfg | {"temporal_ensemble_coeff": 0.02})
            self.assertEqual(changed["temporal_ensemble_coeff"], 0.02)
            attended, _, _ = act_server.model_spec(cfg | {"head_cam_attention": True})
            self.assertTrue(attended["head_cam_attention"])
            plain, _, _ = act_server.model_spec(cfg)
            self.assertNotEqual(plain, attended)
            with self.assertRaisesRegex(ValueError, "head_cam_attention"):
                act_server.model_spec(cfg | {"head_cam_attention": "true"})
            tactile, _, _ = act_server.model_spec(cfg | {"tactile_attention": True})
            self.assertTrue(tactile["tactile_attention"])
            self.assertNotEqual(plain, tactile)
            with self.assertRaisesRegex(ValueError, "tactile_attention"):
                act_server.model_spec(cfg | {"tactile_attention": "true"})


if __name__ == "__main__":
    unittest.main()
