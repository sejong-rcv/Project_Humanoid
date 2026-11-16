from __future__ import annotations

import os
import subprocess
import sys
import unittest


def _run(function: str, *arguments: str) -> subprocess.CompletedProcess[str]:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = "src"
    code = f"from igris_pyroki.cli import {function}; {function}()"
    return subprocess.run(
        [sys.executable, "-c", code, *arguments],
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )


class VRNeutralCliTest(unittest.TestCase):
    def test_preview_help_is_sdk_zmq_and_viser_independent(self) -> None:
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
        completed = _run(
            "vr_neutral_viser", "--tracking-universe", "seated"
        )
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

    def test_sdk_source_help_uses_domain_and_namespace_defaults(self) -> None:
        completed = _run("vr_neutral_viser", "--help")
        self.assertIn("--domain-id", completed.stdout)
        self.assertIn("default: 0", completed.stdout)
        self.assertIn("--namespace", completed.stdout)
        self.assertIn("default: igris_c_IG17", completed.stdout)
        self.assertIn("--lowcmd-topic", completed.stdout)
        self.assertIn("--lowstate-topic", completed.stdout)


if __name__ == "__main__":
    unittest.main()
