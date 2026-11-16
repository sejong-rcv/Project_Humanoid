"""Boundary-correction configuration validation without robot or model I/O."""

import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("boundary_config_runner", ROOT / "examples/igris/run_act_direct.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
BASE = {"checkpoint": "/model", "dataset_info": "/info", "sample": "/sample", "output_dir": "/new"}


class BoundaryConfig(unittest.TestCase):
    def accepted(self, argv, **kwargs):
        with redirect_stderr(io.StringIO()):
            try:
                return runner.arguments(argv, **kwargs)
            except SystemExit as exc:
                self.fail(f"valid correction budget was rejected: {exc}")

    def test_cli_accepts_a_bounded_correction_budget(self):
        cfg = self.accepted(["--max-projection-correction-rad", "0.005"], defaults=BASE)
        self.assertEqual(cfg["max_projection_correction_rad"], 0.005)

    def test_saved_budget_survives_yaml_and_cli_can_override_it(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.json"
            path.write_text(json.dumps(BASE | {"max_projection_correction_rad": 0.007}))
            cfg = self.accepted(["--config", str(path)])
            self.assertEqual(cfg["max_projection_correction_rad"], 0.007)
            override = self.accepted(["--config", str(path), "--max-projection-correction-rad", "0.003"])
            self.assertEqual(override["max_projection_correction_rad"], 0.003)

    def test_invalid_budget_is_rejected_before_any_runtime_work(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.json"
            for value in (True, False, 0, -0.01, float("nan"), float("inf"), "not-a-number", None):
                with self.subTest(value=value):
                    path.write_text(json.dumps(BASE | {"max_projection_correction_rad": value}))
                    with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                        runner.arguments(["--config", str(path)])


if __name__ == "__main__":
    unittest.main()
