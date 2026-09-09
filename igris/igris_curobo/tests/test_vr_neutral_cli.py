from __future__ import annotations

import os
import subprocess
import sys
import unittest


def _run(function: str, *arguments: str) -> subprocess.CompletedProcess[str]:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = "src"
    code = f"from igris_ik.cli import {function}; {function}()"
    return subprocess.run(
        [sys.executable, "-c", code, *arguments],
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )


class VRNeutralCliTest(unittest.TestCase):
    def test_preview_help_is_transport_and_viser_independent(self) -> None:
        completed = _run("vr_neutral_viser", "--help")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("--robot-source", completed.stdout)
        self.assertIn("--endpoint", completed.stdout)
        self.assertNotIn("--enable-lowcmd", completed.stdout)
        self.assertIn("read-only", completed.stdout.lower())

    def test_virtual_bridge_help_names_trusted_pickle_and_ninety_hz(self) -> None:
        completed = _run("vr_virtual_bridge", "--help")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("trajectory", completed.stdout)
        self.assertIn("trusted", completed.stdout.lower())
        self.assertIn("default: 90", completed.stdout)

    def test_non_100_target_rate_is_rejected_before_optional_imports(self) -> None:
        completed = _run("vr_neutral_viser", "--target-rate-hz", "90")
        self.assertEqual(completed.returncode, 2)
        self.assertIn("must be 100", completed.stderr)

    def test_non_standing_universe_is_rejected(self) -> None:
        completed = _run("vr_neutral_viser", "--tracking-universe", "seated")
        self.assertEqual(completed.returncode, 2)
        self.assertIn("standing", completed.stderr)

    def test_stale_timeout_must_be_below_fault_timeout(self) -> None:
        completed = _run(
            "vr_neutral_viser",
            "--source-stale-ms",
            "150",
            "--source-timeout-ms",
            "150",
        )
        self.assertEqual(completed.returncode, 2)
        self.assertIn("below", completed.stderr)

    def test_robot_source_is_the_bridge_state_stream_not_the_native_sdk(self) -> None:
        completed = _run("vr_neutral_viser", "--help")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("{nominal,bridge}", completed.stdout)
        self.assertIn("--state", completed.stdout)
        self.assertIn("tcp://172.17.0.2:5560", completed.stdout)
        for removed in ("--domain-id", "--namespace", "--lowcmd-topic", "--lowstate-topic"):
            self.assertNotIn(removed, completed.stdout)

    def test_unknown_robot_source_is_rejected(self) -> None:
        completed = _run("vr_neutral_viser", "--robot-source", "sdk")
        self.assertEqual(completed.returncode, 2)
        self.assertIn("--robot-source", completed.stderr)


if __name__ == "__main__":
    unittest.main()
