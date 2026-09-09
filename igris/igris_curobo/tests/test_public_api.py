from __future__ import annotations

import os
import subprocess
import sys
import tomllib
import unittest
from pathlib import Path


_PROJECT_ROOT = Path(__file__).resolve().parents[1]

# The names the PyRoki port has to keep answering to, plus the cuRobo-only ones.
_PORTED_EXPORTS = {
    "BimanualIK",
    "BimanualPalmResiduals",
    "FrictionClampFrame",
    "GraspAlignment",
    "GraspAlignmentConfig",
    "GraspAlignmentSample",
    "GraspApproachConfig",
    "GraspApproachController",
    "GraspApproachResult",
    "GraspEligibility",
    "GraspLockRecord",
    "GraspReadiness",
    "GroundAlignedWristSolution",
    "HandIK",
    "HandIKConfig",
    "HandIKDiagnostics",
    "HandPoses",
    "JOINT_SETS",
    "LiveGraspDiagnostics",
    "LiveGraspFault",
    "LiveGraspInput",
    "LiveGraspMode",
    "LiveGraspResult",
    "LiveGraspTeleopSession",
    "ObjectCentricBimanualIK",
    "ObjectCentricDiagnostics",
    "ObjectCentricIKResult",
    "ObjectPoseSample",
    "ObjectTeleopFault",
    "ObjectTeleopState",
    "ObjectTrackingError",
    "OperatorClosureError",
    "PalmApproachSolution",
    "PalmContactConfig",
    "PalmContactModel",
    "PalmFacingDiagnostics",
    "PalmFacingSolution",
    "PalmFacingTargetResult",
    "PalmResidual",
    "PalmTwistSolution",
    "PoseDelta",
    "RcvFrictionClampFrames",
    "RealtimeBimanualIK",
    "RigidBimanualGrasp",
    "UpperBodyPoses",
    "VirtualObjectFusion",
    "VirtualObjectFusionConfig",
    "VirtualObjectFusionResult",
    "VirtualObjectLock",
    "VrControllerSample",
    "WaistAssistConfig",
    "WaistAssistDiagnostics",
    "WaistAssistedBimanualIK",
    "WristAxisAlignmentIK",
    "WristOrientationIK",
    "apply_palm_facing",
    "friction_clamp_frame_from_landmarks",
    "ground_normal_hand_root_targets",
    "palm_approach_hand_root_targets",
    "palm_center_poses",
    "palm_facing_diagnostics",
    "palm_facing_hand_root_targets",
    "palm_gap_m",
    "palm_twist_hand_root_targets",
    "rcv_friction_clamp_frames",
    "solve_facing_palms",
    "solve_ground_aligned_facing_palms",
    "solve_ground_aligned_wrists",
    "solve_minimum_motion_palm_approach",
    "solve_parallel_palm_twist",
}

_EXISTING_EXPORTS = {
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

_CONSOLE_SCRIPTS = {
    # 12 pre-port entry points
    "igris-gmr-viser",
    "igris-gmr-mujoco",
    "igris-gmr-video",
    "igris-gmr-comparison-video",
    "igris-gmr-reference-video",
    "igris-vr-realtime-benchmark",
    "igris-vr-zmq-track",
    "igris-vr-zmq-fake-publisher",
    "igris-vr-test-trajectory",
    "igris-fake-robot",
    "igris-robot-monitor",
    "igris-vr-teleop-sim",
    # 5 added by the PyRoki port
    "igris-arm-trajectory",
    "igris-live-grasp-viser",
    "igris-vr-virtual-bridge",
    "igris-vr-neutral-viser",
    "igris-real-palm-align-viser",
}


def _fresh_process(code: str) -> None:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = "src"
    subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        cwd=_PROJECT_ROOT,
        env=environment,
    )


class PublicApiTest(unittest.TestCase):
    def test_root_exports_contract_without_optional_runtime_imports(self) -> None:
        import igris_ik

        expected = _EXISTING_EXPORTS | _PORTED_EXPORTS
        self.assertLessEqual(expected, set(igris_ik.__all__))
        for name in igris_ik.__all__:
            self.assertTrue(hasattr(igris_ik, name), name)
        _fresh_process(
            "import sys, igris_ik; "
            "assert 'torch' not in sys.modules; "
            "assert 'curobo' not in sys.modules; "
            "assert 'mujoco' not in sys.modules; "
            "assert 'zmq' not in sys.modules; "
            "assert 'viser' not in sys.modules"
        )

    def test_all_is_sorted_and_unique(self) -> None:
        import igris_ik

        self.assertEqual(len(igris_ik.__all__), len(set(igris_ik.__all__)))
        self.assertEqual(list(igris_ik.__all__), sorted(igris_ik.__all__))

    def test_robot_package_does_not_import_viser(self) -> None:
        _fresh_process(
            "import sys, igris_ik.robot; "
            "assert 'viser' not in sys.modules; "
            "assert 'mujoco' not in sys.modules"
        )

    def test_console_scripts_are_declared(self) -> None:
        with (_PROJECT_ROOT / "pyproject.toml").open("rb") as handle:
            pyproject = tomllib.load(handle)
        scripts = pyproject["project"]["scripts"]
        self.assertEqual(len(_CONSOLE_SCRIPTS), 17)
        self.assertLessEqual(_CONSOLE_SCRIPTS, set(scripts))
        self.assertEqual(pyproject["project"]["version"], "0.5.0")


if __name__ == "__main__":
    unittest.main()
