"""Independent bimanual and three-pose upper-body IK for IGRIS-C."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.geometry import HandPoses, Pose, PoseDelta, UpperBodyPoses
from igris_pyroki.result import (
    IKResult,
    UpperBodyDiagnostics,
    UpperBodyIKResult,
    WaistAssistDiagnostics,
    WaistAssistIKResult,
)
from igris_pyroki.workspace import FixedWaistWorkspace
from igris_pyroki.box_skills import (
    BoxSkillPhase, BoxSkillPlan, BoxSkillSession, VirtualBoxGrasp,
)

if TYPE_CHECKING:
    from igris_pyroki.background_approach import (
        BackgroundApproachPlanner,
        BackgroundApproachSnapshot,
        CertifiedApproachSegment,
        CertifiedApproachTrajectory,
    )
    from igris_pyroki.grasp_alignment import (
        GraspAlignment,
        GraspAlignmentConfig,
        GraspAlignmentSample,
    )
    from igris_pyroki.grasp_approach import (
        GraspApproachConfig,
        GraspApproachController,
        GraspApproachResult,
        GraspEligibility,
        GraspReadiness,
    )
    from igris_pyroki.hand_ground_alignment import (
        GroundAlignedWristSolution,
        solve_ground_aligned_wrists,
    )
    from igris_pyroki.live_grasp import (
        LiveGraspDiagnostics,
        LiveGraspFault,
        LiveGraspInput,
        LiveGraspMode,
        LiveGraspResult,
        LiveGraspTeleopSession,
    )
    from igris_pyroki.palm_contact import (
        BimanualPalmResiduals,
        FrictionClampFrame,
        PalmContactConfig,
        PalmContactModel,
        PalmResidual,
        RcvFrictionClampFrames,
        friction_clamp_frame_from_landmarks,
        rcv_friction_clamp_frames,
    )
    from igris_pyroki.palm_approach import (
        PalmApproachRoute,
        PalmApproachSolution,
        palm_approach_hand_root_targets,
        palm_gap_m,
        solve_collision_aware_palm_approach,
        solve_minimum_motion_palm_approach,
    )
    from igris_pyroki.palm_facing import (
        PalmFacingDiagnostics,
        PalmFacingSolution,
        palm_center_poses,
        palm_facing_diagnostics,
        palm_facing_hand_root_targets,
        solve_facing_palms,
        solve_ground_aligned_facing_palms,
    )
    from igris_pyroki.palm_twist import (
        PalmTwistSolution,
        palm_twist_hand_root_targets,
        solve_parallel_palm_twist,
    )
    from igris_pyroki.vr_object_fusion import (
        OperatorClosureError,
        VirtualObjectFusion,
        VirtualObjectFusionConfig,
        VirtualObjectFusionResult,
        VirtualObjectLock,
        VrControllerSample,
    )
    from igris_pyroki.gmr import GmrTrajectory
    from igris_pyroki.solver import (
        BimanualIK,
        RealtimeBimanualIK,
        RealtimeBimanualSolverConfig,
        SolverConfig,
    )
    from igris_pyroki.upper_body import (
        RealtimeUpperBodyIK,
        RealtimeUpperBodySolverConfig,
        UpperBodyIK,
        UpperBodySolverConfig,
    )
    from igris_pyroki.waist_assist import WaistAssistConfig, WaistAssistedBimanualIK
    from igris_pyroki.wrist_orientation import (
        WristAxisAlignmentIK,
        WristOrientationIK,
        WristOrientationSolverConfig,
    )
    from igris_pyroki.object_control import (
        ObjectCentricBimanualIK,
        ObjectCentricDiagnostics,
        ObjectCentricIKResult,
        ObjectTrackingError,
    )
    from igris_pyroki.object_pose import (
        GraspLockRecord,
        ObjectPoseSample,
        ObjectTeleopFault,
        ObjectTeleopState,
        RigidBimanualGrasp,
    )

__all__ = [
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
    "GraspLockRecord",
    "IKResult",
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
    "UpperBodyIK",
    "RealtimeUpperBodyIK",
    "RealtimeUpperBodySolverConfig",
    "RealtimeBimanualIK",
    "RealtimeBimanualSolverConfig",
    "RcvFrictionClampFrames",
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
]


def __getattr__(name: str) -> Any:
    if name in {
        "BackgroundApproachPlanner",
        "BackgroundApproachSnapshot",
        "CertifiedApproachSegment",
        "CertifiedApproachTrajectory",
    }:
        from igris_pyroki.background_approach import (
            BackgroundApproachPlanner,
            BackgroundApproachSnapshot,
            CertifiedApproachSegment,
            CertifiedApproachTrajectory,
        )

        return {
            "BackgroundApproachPlanner": BackgroundApproachPlanner,
            "BackgroundApproachSnapshot": BackgroundApproachSnapshot,
            "CertifiedApproachSegment": CertifiedApproachSegment,
            "CertifiedApproachTrajectory": CertifiedApproachTrajectory,
        }[name]
    if name in {
        "PalmTwistSolution",
        "palm_twist_hand_root_targets",
        "solve_parallel_palm_twist",
    }:
        from igris_pyroki.palm_twist import (
            PalmTwistSolution,
            palm_twist_hand_root_targets,
            solve_parallel_palm_twist,
        )

        return {
            "PalmTwistSolution": PalmTwistSolution,
            "palm_twist_hand_root_targets": palm_twist_hand_root_targets,
            "solve_parallel_palm_twist": solve_parallel_palm_twist,
        }[name]
    if name in {
        "PalmApproachRoute",
        "PalmApproachSolution",
        "palm_approach_hand_root_targets",
        "palm_gap_m",
        "solve_collision_aware_palm_approach",
        "solve_minimum_motion_palm_approach",
    }:
        from igris_pyroki.palm_approach import (
            PalmApproachRoute,
            PalmApproachSolution,
            palm_approach_hand_root_targets,
            palm_gap_m,
            solve_collision_aware_palm_approach,
            solve_minimum_motion_palm_approach,
        )

        return {
            "PalmApproachRoute": PalmApproachRoute,
            "PalmApproachSolution": PalmApproachSolution,
            "palm_approach_hand_root_targets": palm_approach_hand_root_targets,
            "palm_gap_m": palm_gap_m,
            "solve_collision_aware_palm_approach": (
                solve_collision_aware_palm_approach
            ),
            "solve_minimum_motion_palm_approach": (
                solve_minimum_motion_palm_approach
            ),
        }[name]
    if name in {
        "PalmFacingDiagnostics",
        "PalmFacingSolution",
        "palm_center_poses",
        "palm_facing_diagnostics",
        "palm_facing_hand_root_targets",
        "solve_facing_palms",
        "solve_ground_aligned_facing_palms",
    }:
        from igris_pyroki.palm_facing import (
            PalmFacingDiagnostics,
            PalmFacingSolution,
            palm_center_poses,
            palm_facing_diagnostics,
            palm_facing_hand_root_targets,
            solve_facing_palms,
            solve_ground_aligned_facing_palms,
        )

        return {
            "PalmFacingDiagnostics": PalmFacingDiagnostics,
            "PalmFacingSolution": PalmFacingSolution,
            "palm_center_poses": palm_center_poses,
            "palm_facing_diagnostics": palm_facing_diagnostics,
            "palm_facing_hand_root_targets": palm_facing_hand_root_targets,
            "solve_facing_palms": solve_facing_palms,
            "solve_ground_aligned_facing_palms": (
                solve_ground_aligned_facing_palms
            ),
        }[name]
    if name in {
        "GroundAlignedWristSolution",
        "solve_ground_aligned_wrists",
    }:
        from igris_pyroki.hand_ground_alignment import (
            GroundAlignedWristSolution,
            solve_ground_aligned_wrists,
        )

        return {
            "GroundAlignedWristSolution": GroundAlignedWristSolution,
            "solve_ground_aligned_wrists": solve_ground_aligned_wrists,
        }[name]
    if name in {
        "WristAxisAlignmentIK",
        "WristOrientationIK",
        "WristOrientationSolverConfig",
    }:
        from igris_pyroki.wrist_orientation import (
            WristAxisAlignmentIK,
            WristOrientationIK,
            WristOrientationSolverConfig,
        )

        return {
            "WristAxisAlignmentIK": WristAxisAlignmentIK,
            "WristOrientationIK": WristOrientationIK,
            "WristOrientationSolverConfig": WristOrientationSolverConfig,
        }[name]
    if name in {
        "GraspAlignment",
        "GraspAlignmentConfig",
        "GraspAlignmentSample",
    }:
        from igris_pyroki.grasp_alignment import (
            GraspAlignment,
            GraspAlignmentConfig,
            GraspAlignmentSample,
        )

        return {
            "GraspAlignment": GraspAlignment,
            "GraspAlignmentConfig": GraspAlignmentConfig,
            "GraspAlignmentSample": GraspAlignmentSample,
        }[name]
    if name in {
        "BimanualPalmResiduals",
        "FrictionClampFrame",
        "PalmContactConfig",
        "PalmContactModel",
        "PalmResidual",
        "RcvFrictionClampFrames",
        "friction_clamp_frame_from_landmarks",
        "rcv_friction_clamp_frames",
    }:
        from igris_pyroki.palm_contact import (
            BimanualPalmResiduals,
            FrictionClampFrame,
            PalmContactConfig,
            PalmContactModel,
            PalmResidual,
            RcvFrictionClampFrames,
            friction_clamp_frame_from_landmarks,
            rcv_friction_clamp_frames,
        )

        return {
            "BimanualPalmResiduals": BimanualPalmResiduals,
            "FrictionClampFrame": FrictionClampFrame,
            "PalmContactConfig": PalmContactConfig,
            "PalmContactModel": PalmContactModel,
            "PalmResidual": PalmResidual,
            "RcvFrictionClampFrames": RcvFrictionClampFrames,
            "friction_clamp_frame_from_landmarks": (
                friction_clamp_frame_from_landmarks
            ),
            "rcv_friction_clamp_frames": rcv_friction_clamp_frames,
        }[name]
    if name in {
        "GraspApproachConfig",
        "GraspApproachController",
        "GraspApproachResult",
        "GraspEligibility",
        "GraspReadiness",
    }:
        from igris_pyroki.grasp_approach import (
            GraspApproachConfig,
            GraspApproachController,
            GraspApproachResult,
            GraspEligibility,
            GraspReadiness,
        )

        return {
            "GraspApproachConfig": GraspApproachConfig,
            "GraspApproachController": GraspApproachController,
            "GraspApproachResult": GraspApproachResult,
            "GraspEligibility": GraspEligibility,
            "GraspReadiness": GraspReadiness,
        }[name]
    if name in {
        "OperatorClosureError",
        "VirtualObjectFusion",
        "VirtualObjectFusionConfig",
        "VirtualObjectFusionResult",
        "VirtualObjectLock",
        "VrControllerSample",
    }:
        from igris_pyroki.vr_object_fusion import (
            OperatorClosureError,
            VirtualObjectFusion,
            VirtualObjectFusionConfig,
            VirtualObjectFusionResult,
            VirtualObjectLock,
            VrControllerSample,
        )

        return {
            "OperatorClosureError": OperatorClosureError,
            "VirtualObjectFusion": VirtualObjectFusion,
            "VirtualObjectFusionConfig": VirtualObjectFusionConfig,
            "VirtualObjectFusionResult": VirtualObjectFusionResult,
            "VirtualObjectLock": VirtualObjectLock,
            "VrControllerSample": VrControllerSample,
        }[name]
    if name in {
        "LiveGraspDiagnostics",
        "LiveGraspFault",
        "LiveGraspInput",
        "LiveGraspMode",
        "LiveGraspResult",
        "LiveGraspTeleopSession",
    }:
        from igris_pyroki.live_grasp import (
            LiveGraspDiagnostics,
            LiveGraspFault,
            LiveGraspInput,
            LiveGraspMode,
            LiveGraspResult,
            LiveGraspTeleopSession,
        )

        return {
            "LiveGraspDiagnostics": LiveGraspDiagnostics,
            "LiveGraspFault": LiveGraspFault,
            "LiveGraspInput": LiveGraspInput,
            "LiveGraspMode": LiveGraspMode,
            "LiveGraspResult": LiveGraspResult,
            "LiveGraspTeleopSession": LiveGraspTeleopSession,
        }[name]
    if name in {
        "BimanualIK",
        "RealtimeBimanualIK",
        "RealtimeBimanualSolverConfig",
        "SolverConfig",
    }:
        from igris_pyroki.solver import (
            BimanualIK,
            RealtimeBimanualIK,
            RealtimeBimanualSolverConfig,
            SolverConfig,
        )

        return {
            "BimanualIK": BimanualIK,
            "RealtimeBimanualIK": RealtimeBimanualIK,
            "RealtimeBimanualSolverConfig": RealtimeBimanualSolverConfig,
            "SolverConfig": SolverConfig,
        }[name]
    if name in {"WaistAssistConfig", "WaistAssistedBimanualIK"}:
        from igris_pyroki.waist_assist import (
            WaistAssistConfig,
            WaistAssistedBimanualIK,
        )

        return {
            "WaistAssistConfig": WaistAssistConfig,
            "WaistAssistedBimanualIK": WaistAssistedBimanualIK,
        }[name]
    if name in {
        "GraspLockRecord",
        "ObjectPoseSample",
        "ObjectTeleopFault",
        "ObjectTeleopState",
        "RigidBimanualGrasp",
    }:
        from igris_pyroki.object_pose import (
            GraspLockRecord,
            ObjectPoseSample,
            ObjectTeleopFault,
            ObjectTeleopState,
            RigidBimanualGrasp,
        )

        return {
            "GraspLockRecord": GraspLockRecord,
            "ObjectPoseSample": ObjectPoseSample,
            "ObjectTeleopFault": ObjectTeleopFault,
            "ObjectTeleopState": ObjectTeleopState,
            "RigidBimanualGrasp": RigidBimanualGrasp,
        }[name]
    if name in {
        "ObjectCentricBimanualIK",
        "ObjectCentricDiagnostics",
        "ObjectCentricIKResult",
        "ObjectTrackingError",
    }:
        from igris_pyroki.object_control import (
            ObjectCentricBimanualIK,
            ObjectCentricDiagnostics,
            ObjectCentricIKResult,
            ObjectTrackingError,
        )

        return {
            "ObjectCentricBimanualIK": ObjectCentricBimanualIK,
            "ObjectCentricDiagnostics": ObjectCentricDiagnostics,
            "ObjectCentricIKResult": ObjectCentricIKResult,
            "ObjectTrackingError": ObjectTrackingError,
        }[name]
    if name in {
        "RealtimeUpperBodyIK",
        "RealtimeUpperBodySolverConfig",
        "UpperBodyIK",
        "UpperBodySolverConfig",
    }:
        from igris_pyroki.upper_body import (
            RealtimeUpperBodyIK,
            RealtimeUpperBodySolverConfig,
            UpperBodyIK,
            UpperBodySolverConfig,
        )

        return {
            "RealtimeUpperBodyIK": RealtimeUpperBodyIK,
            "RealtimeUpperBodySolverConfig": RealtimeUpperBodySolverConfig,
            "UpperBodyIK": UpperBodyIK,
            "UpperBodySolverConfig": UpperBodySolverConfig,
        }[name]
    if name == "GmrTrajectory":
        from igris_pyroki.gmr import GmrTrajectory

        return GmrTrajectory
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
