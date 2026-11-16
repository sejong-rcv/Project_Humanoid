from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import unittest


class ExampleTest(unittest.TestCase):
    def test_only_supported_examples_are_shipped(self) -> None:
        self.assertEqual(
            {path.name for path in Path("examples").glob("*.py")},
            {
                "object_centric_qp_minimal.py",
                "solve_absolute.py",
                "solve_delta.py",
            },
        )

    def test_absolute_and_delta_examples_execute_successfully(self) -> None:
        environment = os.environ.copy()
        environment["PYTHONPATH"] = "src"
        for name in (
            "object_centric_qp_minimal.py",
            "solve_absolute.py",
            "solve_delta.py",
        ):
            with self.subTest(name=name):
                completed = subprocess.run(
                    [sys.executable, str(Path("examples") / name)],
                    check=False,
                    capture_output=True,
                    text=True,
                    env=environment,
                )
                self.assertEqual(completed.returncode, 0, completed.stderr)
                self.assertIn("success=True", completed.stdout)


if __name__ == "__main__":
    unittest.main()
