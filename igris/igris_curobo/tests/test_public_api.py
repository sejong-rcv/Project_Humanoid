from __future__ import annotations

import os
import subprocess
import sys
import unittest


class PublicApiTest(unittest.TestCase):
    def test_root_exports_contract_without_optional_runtime_imports(self) -> None:
        import igris_ik

        expected = {
            "FixedWaistWorkspace",
            "GmrTrajectory",
            "GmrUpperBodyReplay",
            "IKConfig",
            "IKDiagnostics",
            "IKResult",
            "Pose",
            "RobotConfiguration",
            "UpperBodyIK",
            "UpperBodyTargets",
        }
        self.assertEqual(set(igris_ik.__all__), expected)
        for name in expected:
            self.assertTrue(hasattr(igris_ik, name), name)
        environment = os.environ.copy()
        environment["PYTHONPATH"] = "src"
        code = (
            "import sys, igris_ik; "
            "assert 'torch' not in sys.modules; "
            "assert 'curobo' not in sys.modules; "
            "assert 'mujoco' not in sys.modules; "
            "assert 'viser' not in sys.modules"
        )
        subprocess.run([sys.executable, "-c", code], check=True, env=environment)


if __name__ == "__main__":
    unittest.main()
