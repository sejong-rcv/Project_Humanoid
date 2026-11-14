"""First-training-pose mapping and sequencing, with no robot connection."""

import hashlib
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "examples/igris"))
import run_act_from_start as sequence  # noqa: E402

AXES = (0, 1, 2, *range(15, 29))
CONTRACT = SimpleNamespace(state_indices=tuple(reversed(AXES)))


def fixture(root):
    sample = root / "sample.npz"
    np.savez(sample, **{"observation.state": np.arange(17, dtype=float) / 100})
    info = root / "dataset_info.json"
    info.write_text("{}")
    training = root / "train_config.json"
    training.write_text(json.dumps({"dataset": {"repo_id": "local/train", "episodes": [0, 2]}}))

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    receipt = {
        "sample": {"sha256": digest(sample), "episode": 0, "frame": 0},
        "dataset_info_sha256": digest(info),
        "checkpoint_sha256": {"train_config.json": digest(training)},
    }
    (root / "source_receipt.json").write_text(json.dumps(receipt))
    return {
        "sample": str(sample),
        "dataset_info": str(info),
        "checkpoint": str(root),
        "output_dir": str(root / "new_run"),
        "input_mode": "live",
        "output_mode": "dds",
    }


class ActFromStartTests(unittest.TestCase):
    def test_pose_uses_named_observation_order_and_marks_unobserved_axes(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = fixture(Path(tmp))
            pose = sequence.first_training_pose(cfg, CONTRACT, AXES)
            np.testing.assert_array_equal(
                np.asarray(pose["joint_q"])[list(CONTRACT.state_indices)],
                np.arange(17) / 100,
            )
            self.assertEqual(pose["moved_axes"], list(AXES))
            self.assertEqual(pose["source"]["feature"], "observation.state")
            self.assertEqual(pose["source"]["episode"], 0)
            self.assertNotIn(3, pose["valid_axes"])
            with self.assertRaisesRegex(ValueError, "every selected"):
                sequence.first_training_pose(cfg, CONTRACT, (*AXES, 3))

    def test_provenance_mismatch_and_nonfirst_frame_are_rejected(self):
        for field, value in (("sha256", "wrong"), ("episode", 1), ("frame", 11)):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                cfg = fixture(root)
                receipt = json.loads((root / "source_receipt.json").read_text())
                receipt["sample"][field] = value
                (root / "source_receipt.json").write_text(json.dumps(receipt))
                with self.assertRaises(ValueError):
                    sequence.first_training_pose(cfg, CONTRACT, AXES)

    def test_rollout_only_follows_successful_approach_and_keeps_original_flags(self):
        for failure in (None, RuntimeError("arrival failed"), KeyboardInterrupt("operator")):
            with self.subTest(failure=type(failure).__name__), tempfile.TemporaryDirectory() as tmp:
                cfg = fixture(Path(tmp))
                order = []

                def approach(argv, order=order, failure=failure):
                    order.append("approach")
                    self.assertIn("--no-record-dataset", argv)
                    self.assertIn("--no-display-data", argv)
                    self.assertEqual(argv[argv.index("--move-seconds") + 1], "8")
                    if failure:
                        raise failure

                def rollout(argv, order=order, cfg=cfg):
                    order.append("rollout")
                    self.assertNotIn("--no-record-dataset", argv)
                    self.assertEqual(argv[-1], str(Path(cfg["output_dir"]) / "rollout"))
                    return {"finished": True}

                with (
                    patch.object(sequence.sender, "arguments", return_value=cfg),
                    patch.object(sequence.sender, "load_contract", return_value=(CONTRACT, AXES, {}, None)),
                    patch.object(sequence.move, "main", side_effect=approach),
                    patch.object(sequence.sender, "main", side_effect=rollout),
                    redirect_stdout(io.StringIO()),
                ):
                    if failure:
                        with self.assertRaises(type(failure)):
                            sequence.main([])
                        self.assertEqual(order, ["approach"])
                    else:
                        self.assertEqual(sequence.main([]), {"finished": True})
                        self.assertEqual(order, ["approach", "rollout"])

    def test_offline_start_cannot_authorize_live_motion(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = fixture(Path(tmp))
            with (
                patch.object(sequence.sender, "arguments", return_value=cfg),
                patch.object(sequence.move, "main") as move,
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                sequence.main(["--initial-state", "/saved/offline.json"])
            move.assert_not_called()


if __name__ == "__main__":
    unittest.main()
