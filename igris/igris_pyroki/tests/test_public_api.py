from __future__ import annotations

import os
import subprocess
import sys
import unittest


class PublicApiTest(unittest.TestCase):
    def test_root_exports_contract_without_optional_runtime_imports(self) -> None:
        import igris_pyroki

        expected = {
            "BimanualIK",
            "FixedWaistWorkspace",
            "HandPoses",
            "IKResult",
            "Pose",
            "PoseDelta",
            "RobotConfiguration",
            "SolverConfig",
            "GmrTrajectory",
            "GmrUpperBodyReplay",
            "UpperBodyDiagnostics",
            "RealtimeUpperBodyIK",
            "RealtimeUpperBodySolverConfig",
            "UpperBodyIK",
            "UpperBodyIKResult",
            "UpperBodyPoses",
            "UpperBodySolverConfig",
        }
        self.assertEqual(set(igris_pyroki.__all__), expected)
        environment = os.environ.copy()
        environment["PYTHONPATH"] = "src"
        code = (
            "import sys, igris_pyroki; "
            "assert 'mujoco' not in sys.modules; "
            "assert 'viser' not in sys.modules"
        )
        subprocess.run([sys.executable, "-c", code], check=True, env=environment)


if __name__ == "__main__":
    unittest.main()
