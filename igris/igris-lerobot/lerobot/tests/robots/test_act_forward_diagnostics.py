"""Actual ACT queue/ensemble and local-pipe evidence, without robot or GPU IO."""

import multiprocessing as mp
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from lerobot.policies.act.modeling_act import ACTPolicy, ACTTemporalEnsembler
from lerobot.robots.igris_c import act_server
from lerobot.robots.igris_c.act_runtime import ActInference


class TinyACTModel(torch.nn.Module):
    """Predict a known two-step chunk using the supplied current observation."""

    def __init__(self):
        super().__init__()
        self.fail = False

    def forward(self, batch):
        if self.fail:
            raise RuntimeError("model forward failed")
        state = batch["observation.state"]
        return torch.stack((state, state + 10), dim=1), None


def make_inference(*, steps=2, ensemble=None, tracking=True):
    """Keep real ACT action selection; avoid downloading or constructing weights."""
    policy = ACTPolicy.__new__(ACTPolicy)
    torch.nn.Module.__init__(policy)
    policy.config = SimpleNamespace(
        temporal_ensemble_coeff=ensemble, n_action_steps=steps, chunk_size=2,
        image_features={}, use_amp=False,
    )
    policy.model = TinyACTModel()
    if ensemble is not None:
        policy.temporal_ensembler = ACTTemporalEnsembler(ensemble, 2)
    inference = ActInference.__new__(ActInference)
    inference.policy = policy
    inference.contract = SimpleNamespace(
        policy_type="act", action=lambda value: value, state_indices=(0, 1),
        owned=(0, 1), images={},
    )
    inference.device = torch.device("cpu")
    inference.task = None
    inference.pre = lambda value: value
    inference.post = lambda value: value
    inference.attention_capture = None
    inference.attention_maps = {}
    if tracking:
        inference._install_forward_diagnostics()
    else:
        inference._forward_hooks = []
    inference.reset()
    return inference


def observation(value):
    return {"observation.state": np.asarray(value, dtype=np.float32)}


class ForwardEvidence(unittest.TestCase):
    def test_real_act_queue_does_not_mislabel_cached_action_as_new_forward(self):
        inference = make_inference()
        np.testing.assert_allclose(inference(observation([1, 2])), [1, 2])
        first = inference.last_diagnostics.copy()
        self.assertEqual(first["output_source"], "fresh_forward")
        self.assertEqual(first["forward_count"], 1)
        self.assertEqual(first["forwards_this_call"], 1)
        self.assertGreater(first["forward_completed_at"], 0)
        self.assertGreaterEqual(first["forward_duration_s"], 0)
        np.testing.assert_allclose(inference(observation([90, 91])), [11, 12])
        cached = inference.last_diagnostics
        self.assertEqual(cached["output_source"], "cached_action_chunk")
        self.assertEqual(cached["forwards_this_call"], 0)
        self.assertEqual(cached["forward_count"], 1)
        self.assertEqual(cached["forward_completed_at"], first["forward_completed_at"])
        np.testing.assert_allclose(inference(observation([3, 4])), [3, 4])
        self.assertEqual(inference.last_diagnostics["forward_count"], 2)
        self.assertEqual(inference.last_diagnostics["output_source"], "fresh_forward")

    def test_identical_fresh_outputs_still_count_separate_forwards(self):
        inference = make_inference(steps=1)
        a = inference(observation([1, 2]))
        b = inference(observation([1, 2]))
        np.testing.assert_array_equal(a, b)
        self.assertEqual(inference.last_diagnostics["forward_count"], 2)
        self.assertEqual(inference.last_diagnostics["forwards_this_call"], 1)
        self.assertEqual(inference.last_diagnostics["output_source"], "fresh_forward")

    def test_temporal_ensemble_keeps_numerics_and_runs_new_forward_every_call(self):
        tracked = make_inference(steps=1, ensemble=.01)
        baseline = make_inference(steps=1, ensemble=.01, tracking=False)
        for count, state in enumerate(([1, 2], [3, 4], [5, 6]), 1):
            np.testing.assert_array_equal(tracked(observation(state)), baseline(observation(state)))
            self.assertEqual(tracked.last_diagnostics["forward_count"], count)
            self.assertEqual(tracked.last_diagnostics["forwards_this_call"], 1)
            self.assertEqual(tracked.last_diagnostics["temporal_ensemble_coeff"], .01)

    def test_reset_discards_previous_session_counts_and_cached_actions(self):
        inference = make_inference()
        inference(observation([1, 2]))
        inference.reset()
        self.assertEqual(inference.last_diagnostics, {})
        np.testing.assert_allclose(inference(observation([9, 8])), [9, 8])
        self.assertEqual(inference.last_diagnostics["forward_count"], 1)

    def test_failed_forward_does_not_publish_or_increment_completion_evidence(self):
        inference = make_inference(steps=1)
        inference(observation([1, 2]))
        inference.policy.model.fail = True
        with self.assertRaisesRegex(RuntimeError, "model forward failed"):
            inference(observation([3, 4]))
        self.assertEqual(inference.last_diagnostics, {})
        inference.policy.model.fail = False
        inference(observation([3, 4]))
        self.assertEqual(inference.last_diagnostics["forward_count"], 2)

    def test_uninstrumented_policy_is_unknown_rather_than_cached(self):
        inference = make_inference(tracking=False)
        inference(observation([1, 2]))
        self.assertEqual(inference.last_diagnostics["output_source"], "unknown")
        self.assertIsNone(inference.last_diagnostics["forward_completed_at"])
        act_server.validate_inference_diagnostics(inference.last_diagnostics)


class ResidentForwardEvidence(unittest.TestCase):
    def test_real_forward_and_queue_evidence_survive_local_ipc_and_reset(self):
        inference = make_inference()
        local, remote = mp.Pipe()
        identity = {"test_weights": "local"}
        thread = threading.Thread(
            target=act_server.handle_client,
            args=(remote, inference, identity, threading.Lock()), daemon=True,
        )
        thread.start()
        client = None
        try:
            with (
                patch.object(act_server, "model_spec", return_value=(identity, {}, {})),
                patch.object(act_server, "PolicyContract", return_value=inference.contract),
                patch.object(act_server, "Client", return_value=local),
            ):
                client = act_server.RemoteActInference({"inference_server": "/unused"})
            client(observation([1, 2]))
            self.assertEqual(client.last_diagnostics, inference.last_diagnostics)
            self.assertEqual(client.last_diagnostics["output_source"], "fresh_forward")
            client(observation([3, 4]))
            self.assertEqual(client.last_diagnostics["output_source"], "cached_action_chunk")
            client.reset()
            self.assertEqual(client.last_diagnostics, {})
            client(observation([5, 6]))
            self.assertEqual(client.last_diagnostics["forward_count"], 1)
        finally:
            (client.close if client is not None else local.close)()
            thread.join(2)
        self.assertFalse(thread.is_alive())

    def test_old_server_without_optional_diagnostics_clears_previous_metadata(self):
        inference = make_inference()
        client = act_server.RemoteActInference.__new__(act_server.RemoteActInference)
        client.contract = inference.contract
        client.attention_names = []
        client.connection = Mock()
        client._reply = Mock(return_value={"ok": True, "action": [1, 2]})
        client.last_diagnostics = {"old": "evidence"}
        np.testing.assert_array_equal(client(observation([1, 2])), [1, 2])
        self.assertEqual(client.last_diagnostics, {})

    def test_malformed_nonfinite_and_inconsistent_diagnostics_are_rejected(self):
        inference = make_inference(steps=1)
        inference(observation([1, 2]))
        valid = inference.last_diagnostics
        cases = [None, []]
        for key, value in (("forward_duration_s", float("nan")),
                           ("forward_completed_at", float("inf")),
                           ("forward_count", True), ("forwards_this_call", -1),
                           ("forwards_this_call", 3), ("n_action_steps", 0),
                           ("output_source", "cached_action_chunk")):
            cases.append(valid | {key: value})
        # Absence is permitted for old servers, but malformed supplied metadata is not.
        self.assertEqual(act_server.validate_inference_diagnostics(cases.pop(0)), {})
        for value in cases:
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "inference diagnostics"):
                act_server.validate_inference_diagnostics(value)


if __name__ == "__main__":
    unittest.main()
