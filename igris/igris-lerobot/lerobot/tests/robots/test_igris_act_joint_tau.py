"""Named measured-torque ACT input contract; fake sensors/IPC, no robot I/O."""

import copy
import multiprocessing as mp
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from lerobot.robots.igris_c.act_direct import inference_worker, write_feedback
from lerobot.robots.igris_c.act_policy import OWNED, PolicyContract
from lerobot.robots.igris_c.act_recording import recording_features
from lerobot.robots.igris_c.act_runtime import observe
from lerobot.robots.igris_c.act_server import serve, validate_observation
from lerobot.robots.igris_c.direct_dds import DirectDDS
from lerobot.robots.igris_c.igris_c import joint_names


def schema(axes=OWNED):
    names = joint_names()
    tau_names = [names[i] for i in axes]
    cfg = {
        "type": "act",
        "n_obs_steps": 1,
        "n_action_steps": 1,
        "input_features": {
            "observation.state": {"type": "STATE", "shape": [17]},
            "observation.environment_state": {"type": "ENV", "shape": [17]},
            "observation.images.head_cam": {"type": "VISUAL", "shape": [3, 8, 12]},
        },
        "output_features": {"action": {"type": "ACTION", "shape": [17]}},
    }
    info = {
        "fps": 15,
        "features": {
            **{
                key: {"shape": [17], "names": [names[i] + ".pos" for i in OWNED]}
                for key in ("observation.state", "action")
            },
            **{
                key: {"shape": [17], "names": tau_names}
                for key in ("observation.environment_state", "observation.joint_tau_est_Nm")
            },
            "observation.images.head_cam": {"shape": [8, 12, 3]},
        },
        "joint_tau_input": {
            "source_feature": "observation.joint_tau_est_Nm",
            "policy_feature": "observation.environment_state",
            "shape": [17],
            "names": tau_names,
            "units": "Nm",
            "motor_tau_used": False,
        },
    }
    return cfg, info


class JointTauInputTests(unittest.TestCase):
    def test_named_torque_order_is_independent_of_position_order(self):
        contract = PolicyContract(*schema(tuple(reversed(OWNED))))
        obs = contract.observation(
            np.arange(31),
            {"head_cam": (np.zeros((8, 12, 3), np.uint8), 1)},
            now=1,
            state_at=1,
            joint_tau_est=np.arange(31) + 100,
        )
        np.testing.assert_array_equal(obs["observation.state"], OWNED)
        np.testing.assert_array_equal(obs["observation.environment_state"], np.array(OWNED[::-1]) + 100)
        validate_observation(obs, contract)
        self.assertEqual(
            recording_features(contract)["observation.environment_state"]["names"],
            [joint_names()[i] for i in OWNED[::-1]],
        )

    def test_ambiguous_motor_unknown_or_mismatched_torque_schema_rejected(self):
        for field, value in (
            ("source_feature", "observation.motor_tau_est_Nm"),
            ("units", "A"),
            ("motor_tau_used", True),
            ("shape", [31]),
            ("names", ["unknown"] * 17),
            ("names", [joint_names()[0]] * 17),
        ):
            cfg, info = copy.deepcopy(schema())
            info["joint_tau_input"][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                PolicyContract(cfg, info)
        cfg, info = copy.deepcopy(schema())
        del info["joint_tau_input"]
        with self.assertRaises(ValueError):
            PolicyContract(cfg, info)
        cfg, info = copy.deepcopy(schema())
        info["features"]["observation.joint_tau_est_Nm"]["names"] = list(
            reversed(info["joint_tau_input"]["names"])
        )
        with self.assertRaises(ValueError):
            PolicyContract(cfg, info)

    def test_live_missing_nonfinite_or_stale_torque_never_reaches_inference(self):
        contract = PolicyContract(*schema())
        camera = SimpleNamespace(async_read_with_timestamp=lambda **_: (np.zeros((8, 12, 3), np.uint8), 1))
        state = {"joint_q": np.zeros(31), "ages_s": {"lowstate": 0.0}, "motor_tau_est": np.zeros(31)}
        backend = SimpleNamespace(snapshot=lambda: state, clock=lambda: 1.0)
        for invalid in (None, np.zeros(17), np.full(31, np.nan), np.full(31, np.inf)):
            state["joint_tau_est"] = invalid
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "joint_tau_est"):
                observe(backend, {"head_cam": camera}, {}, contract)
        state["joint_tau_est"] = np.zeros(31)
        state["ages_s"]["lowstate"] = 0.2
        with self.assertRaises(TimeoutError):
            observe(backend, {"head_cam": camera}, {}, contract)

    def test_live_and_sample_workers_preserve_env_and_recording_schema(self):
        contract = PolicyContract(*schema())
        q, tau = np.arange(31) / 100, np.arange(31) - 20
        sample = SimpleNamespace(
            sample_info=SimpleNamespace(valid_data=True),
            header=SimpleNamespace(seq=1, sec=1, nanosec=0),
            joint_state=[SimpleNamespace(q=p, tau_est=t) for p, t in zip(q, tau, strict=True)],
            motor_state=[SimpleNamespace(tau_est=-999)] * 31,
        )
        dds = DirectDDS({})
        dds.readers = {
            "lowstate": SimpleNamespace(take=lambda **_: [sample]),
            "lowcmd": SimpleNamespace(take=lambda **_: [], get_matched_publications=lambda: []),
        }
        dds.poll()
        for mode in ("live", "sample"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                ctx = mp.get_context("spawn")
                shared, command = ctx.Array("d", 63), ctx.Array("d", 32)
                write_feedback(shared, dds.state["joint_q"], time.monotonic(), dds.state["joint_tau_est"])
                write_feedback(command, q, time.monotonic())
                camera = Mock()
                camera.async_read_with_timestamp.side_effect = lambda **_: (
                    np.zeros((8, 12, 3), np.uint8),
                    time.monotonic(),
                )
                observation = {
                    "observation.state": q[list(OWNED)].astype(np.float32),
                    "observation.environment_state": tau[list(OWNED)].astype(np.float32),
                    "observation.images.head_cam": np.zeros((8, 12, 3), np.uint8),
                }
                sample_path = Path(tmp) / "sample.npz"
                np.savez(sample_path, **observation)

                def predict(obs, observation=observation):
                    validate_observation(obs, contract)
                    for key, expected in observation.items():
                        np.testing.assert_array_equal(obs[key], expected)
                    return np.zeros(17)

                inference = Mock(contract=contract, server_pid=0, side_effect=predict)
                messages, frames = [], []
                with (
                    patch("lerobot.robots.igris_c.act_server.RemoteActInference", return_value=inference),
                    patch(
                        "lerobot.robots.igris_c.act_runtime.make_sensors",
                        return_value=({"head_cam": camera}, {}, None),
                    ),
                    patch("signal.signal"),
                ):
                    inference_worker(
                        {
                            "input_mode": mode,
                            "inference_server": "/unused",
                            "sample": str(sample_path),
                            "sensors": None,
                            "dataset_task": "test",
                        },
                        shared,
                        SimpleNamespace(send=messages.append, close=lambda: None),
                        Mock(wait=Mock(side_effect=[False, True])),
                        SimpleNamespace(
                            put_nowait=frames.append, close=lambda: None, join_thread=lambda: None
                        ),
                        command,
                    )
                self.assertEqual([m[0] for m in messages], ["action"], messages)
                self.assertEqual(inference.call_count, 9)
                features = recording_features(contract, shoulder_torque=mode == "live")
                self.assertEqual(set(frames[0]) - {"task"}, set(features))
                np.testing.assert_array_equal(
                    frames[0]["observation.environment_state"], observation["observation.environment_state"]
                )
        self.assertIsNone(dds.writer)

    def test_resident_warmup_includes_env_before_socket_is_exposed(self):
        contract = PolicyContract(*schema())
        inference = Mock(contract=contract)

        def predict(observation):
            validate_observation(observation, contract)
            np.testing.assert_array_equal(observation["observation.environment_state"], np.zeros(17))
            return np.zeros(17)

        inference.side_effect = predict
        with tempfile.TemporaryDirectory() as tmp:
            identity = {
                "checkpoint": tmp,
                "device": "cpu",
                "temporal_ensemble_coeff": 0.01,
                "head_cam_attention": False,
                "tactile_attention": False,
            }
            with (
                patch.dict(
                    sys.modules,
                    {
                        "torch": SimpleNamespace(
                            set_num_threads=lambda _: None, set_num_interop_threads=lambda _: None
                        )
                    },
                ),
                patch("lerobot.robots.igris_c.act_server.model_spec", return_value=(identity, {}, {})),
                patch("lerobot.robots.igris_c.act_server.ActInference", return_value=inference),
                patch(
                    "lerobot.robots.igris_c.act_server.Listener", side_effect=RuntimeError("warmup complete")
                ),
                self.assertRaisesRegex(RuntimeError, "warmup complete"),
            ):
                serve({"inference_server": str(Path(tmp) / "test.sock")})
        self.assertEqual(inference.call_count, 8)
        inference.reset.assert_called_once()


if __name__ == "__main__":
    unittest.main()
