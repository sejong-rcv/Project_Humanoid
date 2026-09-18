from __future__ import annotations

from pathlib import Path
import sys
import unittest


def main() -> int:
    """Run the repository test suite independently of the current directory."""

    project_root = Path(__file__).resolve().parent.parent
    tests_directory = project_root / "tests"
    if not tests_directory.is_dir():
        print(f"error: test directory not found: {tests_directory}", file=sys.stderr)
        return 2
    suite = unittest.defaultTestLoader.discover(str(tests_directory))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
