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

if TYPE_CHECKING:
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
    from igris_pyroki.vr_object_fusion import (
        OperatorClosureError,
        VirtualObjectFusion,
        VirtualObjectFusionConfig,
        VirtualObjectFusionResult,
        VirtualObjectLock,
        VrControllerSample,
    )
    from igris_pyroki.gmr import GmrTrajectory, GmrUpperBodyReplay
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
    "friction_clamp_frame_from_landmarks",
    "rcv_friction_clamp_frames",
]


def __getattr__(name: str) -> Any:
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
    if name in {"GmrTrajectory", "GmrUpperBodyReplay"}:
        from igris_pyroki.gmr import GmrTrajectory, GmrUpperBodyReplay

        return {
            "GmrTrajectory": GmrTrajectory,
            "GmrUpperBodyReplay": GmrUpperBodyReplay,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
