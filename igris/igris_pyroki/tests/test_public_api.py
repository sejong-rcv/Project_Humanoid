from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tomllib
import unittest


class PublicApiTest(unittest.TestCase):
    def test_robot_extra_requires_viser_api_used_by_workspace_visuals(self) -> None:
        project = tomllib.loads(
            (Path(__file__).parents[1] / "pyproject.toml").read_text()
        )["project"]

        self.assertIn("viser>=1.1.0,<2", project["optional-dependencies"]["robot"])

    def test_root_exports_contract_without_optional_runtime_imports(self) -> None:
        import igris_pyroki

        expected = {
            "BimanualPalmResiduals",
            "BimanualIK",
            "FixedWaistWorkspace",
            "FrictionClampFrame",
            "GraspApproachConfig",
            "GraspApproachController",
            "GraspApproachResult",
            "GraspAlignment",
            "GraspAlignmentConfig",
            "GraspAlignmentSample",
            "GraspEligibility",
            "GraspReadiness",
            "HandPoses",
            "IKResult",
            "GraspLockRecord",
            "LiveGraspDiagnostics",
            "LiveGraspFault",
            "LiveGraspInput",
            "LiveGraspMode",
            "LiveGraspResult",
            "LiveGraspTeleopSession",
            "OperatorClosureError",
            "PalmContactConfig",
            "PalmContactModel",
            "PalmResidual",
            "Pose",
            "PoseDelta",
            "ObjectCentricBimanualIK",
            "ObjectCentricDiagnostics",
            "ObjectCentricIKResult",
            "ObjectPoseSample",
            "ObjectTeleopFault",
            "ObjectTeleopState",
            "ObjectTrackingError",
            "RobotConfiguration",
            "RigidBimanualGrasp",
            "SolverConfig",
            "GmrTrajectory",
            "GmrUpperBodyReplay",
            "UpperBodyDiagnostics",
            "RealtimeUpperBodyIK",
            "RealtimeUpperBodySolverConfig",
            "RealtimeBimanualIK",
            "RealtimeBimanualSolverConfig",
            "RcvFrictionClampFrames",
            "UpperBodyIK",
            "UpperBodyIKResult",
            "UpperBodyPoses",
            "UpperBodySolverConfig",
            "WaistAssistConfig",
            "WaistAssistDiagnostics",
            "WaistAssistIKResult",
            "WaistAssistedBimanualIK",
            "VirtualObjectFusion",
            "VirtualObjectFusionConfig",
            "VirtualObjectFusionResult",
            "VirtualObjectLock",
            "VrControllerSample",
            "friction_clamp_frame_from_landmarks",
            "rcv_friction_clamp_frames",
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

    def test_live_grasp_root_exports_do_not_import_viewer_or_dds(self) -> None:
        environment = os.environ.copy()
        environment["PYTHONPATH"] = "src"
        code = (
            "import sys; "
            "from igris_pyroki import (LiveGraspTeleopSession, "
            "VirtualObjectFusion, PalmContactModel); "
            "assert LiveGraspTeleopSession; assert VirtualObjectFusion; "
            "assert PalmContactModel; "
            "assert 'viser' not in sys.modules; "
            "assert 'cyclonedds' not in sys.modules"
        )
        subprocess.run([sys.executable, "-c", code], check=True, env=environment)

    def test_live_grasp_cli_help_is_transport_free(self) -> None:
        environment = os.environ.copy()
        environment["PYTHONPATH"] = "src"
        code = "from igris_pyroki.cli import live_grasp_viser; live_grasp_viser()"
        completed = subprocess.run(
            [sys.executable, "-c", code, "--help"],
            check=False,
            capture_output=True,
            text=True,
            env=environment,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("--port", completed.stdout)
        self.assertIn("--no-browser", completed.stdout)
        self.assertIn("--box-dimensions-m", completed.stdout)
        self.assertIn("DDS-free", completed.stdout)
        self.assertNotIn("cyclonedds", completed.stderr.lower())

    def test_robot_trajectory_api_is_sdk_and_viser_independent(self) -> None:
        environment = os.environ.copy()
        environment["PYTHONPATH"] = "src"
        code = (
            "import sys; "
            "from igris_pyroki.robot import ("
            "ProfileSpec, TrajectoryLimits, BimanualTrajectoryPlanner, "
            "TrajectoryExecutor, BimanualMotionController, ExperimentRecorder); "
            "assert 'igris_c_sdk' not in sys.modules; "
            "assert 'viser' not in sys.modules"
        )
        subprocess.run([sys.executable, "-c", code], check=True, env=environment)


if __name__ == "__main__":
    unittest.main()
