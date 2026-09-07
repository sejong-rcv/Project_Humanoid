"""cuRobo-backed upper-body IK for IGRIS-C: hands (6D) + head (yaw/pitch)."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

from igris_ik.configuration import RobotConfiguration
from igris_ik.geometry import HandPoses, Pose, PoseDelta, UpperBodyPoses, UpperBodyTargets
from igris_ik.result import (
    HandIKDiagnostics,
    IKDiagnostics,
    IKResult,
    WaistAssistDiagnostics,
)
from igris_ik.workspace import FixedWaistWorkspace

if TYPE_CHECKING:
    from igris_ik.gmr import GmrTrajectory, GmrUpperBodyReplay
    from igris_ik.grasp_alignment import (
        GraspAlignment,
        GraspAlignmentConfig,
        GraspAlignmentSample,
    )
    from igris_ik.grasp_approach import (
        GraspApproachConfig,
        GraspApproachController,
        GraspApproachResult,
        GraspEligibility,
        GraspReadiness,
    )
    from igris_ik.hand_ground_alignment import (
        GroundAlignedWristSolution,
        solve_ground_aligned_wrists,
    )
    from igris_ik.hand_ik import (
        JOINT_SETS,
        BimanualIK,
        HandIK,
        HandIKConfig,
        RealtimeBimanualIK,
        WristAxisAlignmentIK,
        WristOrientationIK,
    )
    from igris_ik.ik import UpperBodyIK
    from igris_ik.ik_config import IKConfig
    from igris_ik.live_grasp import (
        LiveGraspDiagnostics,
        LiveGraspFault,
        LiveGraspInput,
        LiveGraspMode,
        LiveGraspResult,
        LiveGraspTeleopSession,
    )
    from igris_ik.object_control import (
        ObjectCentricBimanualIK,
        ObjectCentricDiagnostics,
        ObjectCentricIKResult,
        ObjectTrackingError,
    )
    from igris_ik.object_pose import (
        GraspLockRecord,
        ObjectPoseSample,
        ObjectTeleopFault,
        ObjectTeleopState,
        RigidBimanualGrasp,
    )
    from igris_ik.palm_alignment import ground_normal_hand_root_targets
    from igris_ik.palm_approach import (
        PalmApproachSolution,
        palm_approach_hand_root_targets,
        palm_gap_m,
        solve_minimum_motion_palm_approach,
    )
    from igris_ik.palm_contact import (
        BimanualPalmResiduals,
        FrictionClampFrame,
        PalmContactConfig,
        PalmContactModel,
        PalmResidual,
        RcvFrictionClampFrames,
        friction_clamp_frame_from_landmarks,
        rcv_friction_clamp_frames,
    )
    from igris_ik.palm_facing import (
        PalmFacingDiagnostics,
        PalmFacingSolution,
        palm_center_poses,
        palm_facing_diagnostics,
        palm_facing_hand_root_targets,
        solve_facing_palms,
        solve_ground_aligned_facing_palms,
    )
    from igris_ik.palm_twist import (
        PalmTwistSolution,
        palm_twist_hand_root_targets,
        solve_parallel_palm_twist,
    )
    from igris_ik.vr_object_fusion import (
        OperatorClosureError,
        VirtualObjectFusion,
        VirtualObjectFusionConfig,
        VirtualObjectFusionResult,
        VirtualObjectLock,
        VrControllerSample,
    )
    from igris_ik.waist_assist import (
        PalmFacingTargetResult,
        WaistAssistConfig,
        WaistAssistedBimanualIK,
        apply_palm_facing,
    )

# Public name -> the submodule that defines it. Everything here is imported on first use
# only: the solver modules pull torch/cuRobo, and `import igris_ik` must stay cheap.
_LAZY_MODULES: dict[str, str] = {
    name: module
    for module, names in {
        "gmr": ("GmrTrajectory", "GmrUpperBodyReplay"),
        "grasp_alignment": (
            "GraspAlignment",
            "GraspAlignmentConfig",
            "GraspAlignmentSample",
        ),
        "grasp_approach": (
            "GraspApproachConfig",
            "GraspApproachController",
            "GraspApproachResult",
            "GraspEligibility",
            "GraspReadiness",
        ),
        "hand_ground_alignment": (
            "GroundAlignedWristSolution",
            "solve_ground_aligned_wrists",
        ),
        "hand_ik": (
            "BimanualIK",
            "HandIK",
            "HandIKConfig",
            "JOINT_SETS",
            "RealtimeBimanualIK",
            "WristAxisAlignmentIK",
            "WristOrientationIK",
        ),
        "ik": ("UpperBodyIK",),
        "ik_config": ("IKConfig",),
        "live_grasp": (
            "LiveGraspDiagnostics",
            "LiveGraspFault",
            "LiveGraspInput",
            "LiveGraspMode",
            "LiveGraspResult",
            "LiveGraspTeleopSession",
        ),
        "object_control": (
            "ObjectCentricBimanualIK",
            "ObjectCentricDiagnostics",
            "ObjectCentricIKResult",
            "ObjectTrackingError",
        ),
        "object_pose": (
            "GraspLockRecord",
            "ObjectPoseSample",
            "ObjectTeleopFault",
            "ObjectTeleopState",
            "RigidBimanualGrasp",
        ),
        "palm_alignment": ("ground_normal_hand_root_targets",),
        "palm_approach": (
            "PalmApproachSolution",
            "palm_approach_hand_root_targets",
            "palm_gap_m",
            "solve_minimum_motion_palm_approach",
        ),
        "palm_contact": (
            "BimanualPalmResiduals",
            "FrictionClampFrame",
            "PalmContactConfig",
            "PalmContactModel",
            "PalmResidual",
            "RcvFrictionClampFrames",
            "friction_clamp_frame_from_landmarks",
            "rcv_friction_clamp_frames",
        ),
        "palm_facing": (
            "PalmFacingDiagnostics",
            "PalmFacingSolution",
            "palm_center_poses",
            "palm_facing_diagnostics",
            "palm_facing_hand_root_targets",
            "solve_facing_palms",
            "solve_ground_aligned_facing_palms",
        ),
        "palm_twist": (
            "PalmTwistSolution",
            "palm_twist_hand_root_targets",
            "solve_parallel_palm_twist",
        ),
        "vr_object_fusion": (
            "OperatorClosureError",
            "VirtualObjectFusion",
            "VirtualObjectFusionConfig",
            "VirtualObjectFusionResult",
            "VirtualObjectLock",
            "VrControllerSample",
        ),
        "waist_assist": (
            "PalmFacingTargetResult",
            "WaistAssistConfig",
            "WaistAssistedBimanualIK",
            "apply_palm_facing",
        ),
    }.items()
    for name in names
}

__all__ = sorted(
    _LAZY_MODULES.keys()
    | {
        "FixedWaistWorkspace",
        "HandIKDiagnostics",
        "HandPoses",
        "IKDiagnostics",
        "IKResult",
        "Pose",
        "PoseDelta",
        "RobotConfiguration",
        "UpperBodyPoses",
        "UpperBodyTargets",
        "WaistAssistDiagnostics",
    }
)


def __getattr__(name: str) -> Any:
    """Import a solver, palm-pipeline, grasp, or GMR module only when its name is used."""
    module = _LAZY_MODULES.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(f"igris_ik.{module}"), name)
