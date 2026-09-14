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
            "BoxSkillPhase",
            "BoxSkillPlan",
            "BoxSkillSession",
            "VirtualBoxGrasp",
            "BackgroundApproachPlanner",
            "BackgroundApproachSnapshot",
            "CertifiedApproachSegment",
            "CertifiedApproachTrajectory",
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
            "GroundAlignedWristSolution",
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
            "PalmApproachRoute",
            "PalmApproachSolution",
            "PalmFacingDiagnostics",
            "PalmFacingSolution",
            "PalmTwistSolution",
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
            "WristAxisAlignmentIK",
            "WristOrientationIK",
            "WristOrientationSolverConfig",
            "friction_clamp_frame_from_landmarks",
            "palm_center_poses",
            "palm_approach_hand_root_targets",
            "palm_gap_m",
            "palm_facing_diagnostics",
            "palm_facing_hand_root_targets",
            "palm_twist_hand_root_targets",
            "rcv_friction_clamp_frames",
            "solve_facing_palms",
            "solve_ground_aligned_facing_palms",
            "solve_ground_aligned_wrists",
            "solve_collision_aware_palm_approach",
            "solve_minimum_motion_palm_approach",
            "solve_parallel_palm_twist",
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

    def test_ground_alignment_function_is_available_from_root(self) -> None:
        from igris_pyroki import (
            BackgroundApproachPlanner,
            BackgroundApproachSnapshot,
            CertifiedApproachSegment,
            CertifiedApproachTrajectory,
            GroundAlignedWristSolution,
            PalmApproachRoute,
            PalmApproachSolution,
            PalmFacingSolution,
            PalmTwistSolution,
            WristAxisAlignmentIK,
            WristOrientationIK,
            WristOrientationSolverConfig,
            palm_center_poses,
            palm_approach_hand_root_targets,
            palm_gap_m,
            palm_twist_hand_root_targets,
            solve_facing_palms,
            solve_ground_aligned_facing_palms,
            solve_ground_aligned_wrists,
            solve_collision_aware_palm_approach,
            solve_minimum_motion_palm_approach,
            solve_parallel_palm_twist,
        )

        self.assertTrue(GroundAlignedWristSolution)
        self.assertTrue(BackgroundApproachPlanner)
        self.assertTrue(BackgroundApproachSnapshot)
        self.assertTrue(CertifiedApproachSegment)
        self.assertTrue(CertifiedApproachTrajectory)
        self.assertTrue(PalmApproachRoute)
        self.assertTrue(PalmApproachSolution)
        self.assertTrue(PalmFacingSolution)
        self.assertTrue(PalmTwistSolution)
        self.assertTrue(WristAxisAlignmentIK)
        self.assertTrue(WristOrientationIK)
        self.assertTrue(WristOrientationSolverConfig)
        self.assertTrue(palm_center_poses)
        self.assertTrue(palm_approach_hand_root_targets)
        self.assertTrue(palm_gap_m)
        self.assertTrue(palm_twist_hand_root_targets)
        self.assertTrue(solve_facing_palms)
        self.assertTrue(solve_ground_aligned_facing_palms)
        self.assertTrue(solve_ground_aligned_wrists)
        self.assertTrue(solve_collision_aware_palm_approach)
        self.assertTrue(solve_minimum_motion_palm_approach)
        self.assertTrue(solve_parallel_palm_twist)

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
