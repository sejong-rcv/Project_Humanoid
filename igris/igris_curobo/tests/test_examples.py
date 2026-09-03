from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import unittest

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)


class ExampleTest(unittest.TestCase):
    def test_absolute_example_executes_successfully(self) -> None:
        environment = os.environ.copy()
        environment["PYTHONPATH"] = "src"
        completed = subprocess.run(
            [sys.executable, str(Path("examples") / "solve_absolute.py")],
            check=False,
            capture_output=True,
            text=True,
            env=environment,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("success=True", completed.stdout)


if __name__ == "__main__":
    unittest.main()
