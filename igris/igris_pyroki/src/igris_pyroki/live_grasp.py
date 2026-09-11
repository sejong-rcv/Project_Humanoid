"""Live hand-to-object teleoperation ownership and zero-jump transitions."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math

from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.geometry import HandPoses, Pose
from igris_pyroki.grasp_alignment import GraspAlignment
from igris_pyroki.grasp_approach import (
    GraspApproachController,
    GraspEligibility,
    GraspReadiness,
)
from igris_pyroki.object_control import (
    ObjectCentricBimanualIK,
    ObjectCentricDiagnostics,
)
from igris_pyroki.object_pose import ObjectPoseSample, RigidBimanualGrasp
from igris_pyroki.palm_contact import (
    BimanualPalmResiduals,
    PalmContactModel,
)
from igris_pyroki._rigid import compose_pose, inverse_pose, relative_pose
from igris_pyroki.vr_object_fusion import (
    OperatorClosureError,
    VirtualObjectFusion,
    VrControllerSample,
)


class LiveGraspMode(str, Enum):
    HAND_TELEOP = "HAND_TELEOP"
    GRASP_ALIGN = "GRASP_ALIGN"
    OBJECT_TELEOP = "OBJECT_TELEOP"
    FAULT_LOCKED = "FAULT_LOCKED"


class LiveGraspFault(RuntimeError):
    def __init__(self, reason: str) -> None:
        if not isinstance(reason, str) or not reason:
            raise ValueError("reason must be a non-empty string")
        self.reason = reason
        super().__init__(reason)


@dataclass(frozen=True)
class LiveGraspInput:
    vr: VrControllerSample
    measured_object: ObjectPoseSample

    def __post_init__(self) -> None:
        if not isinstance(self.vr, VrControllerSample):
            raise ValueError("vr must be a VrControllerSample")
        if not isinstance(self.measured_object, ObjectPoseSample):
            raise ValueError("measured_object must be an ObjectPoseSample")


@dataclass(frozen=True)
class LiveGraspDiagnostics:
    lock_blockers: tuple[str, ...]
    command_reasons: tuple[str, ...]
    palm_residuals: BimanualPalmResiduals
    operator_closure: OperatorClosureError | None
    object_diagnostics: ObjectCentricDiagnostics | None
    grasp_readiness: GraspReadiness = GraspReadiness.FAR
    warnings: tuple[str, ...] = ()
    hard_reasons: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in (
            "lock_blockers",
            "command_reasons",
            "warnings",
            "hard_reasons",
        ):
            values = tuple(str(value) for value in getattr(self, name))
            if any(not value for value in values):
                raise ValueError(f"{name} must contain non-empty strings")
            object.__setattr__(self, name, values)
        if not isinstance(self.palm_residuals, BimanualPalmResiduals):
            raise ValueError("palm_residuals must be BimanualPalmResiduals")
        if self.operator_closure is not None and not isinstance(
            self.operator_closure, OperatorClosureError
        ):
            raise ValueError("operator_closure must be OperatorClosureError or None")
        if self.object_diagnostics is not None and not isinstance(
            self.object_diagnostics, ObjectCentricDiagnostics
        ):
            raise ValueError(
                "object_diagnostics must be ObjectCentricDiagnostics or None"
            )
        if not isinstance(self.grasp_readiness, GraspReadiness):
            raise ValueError("grasp_readiness must be a GraspReadiness value")


@dataclass(frozen=True)
class LiveGraspResult:
    configuration: RobotConfiguration
    mode: LiveGraspMode
    success: bool
    desired_object: Pose | None
    raw_wrist_targets: HandPoses | None
    assisted_wrist_targets: HandPoses | None
    diagnostics: LiveGraspDiagnostics
    candidate_valid: bool = True
    quality_ok: bool = True
    alignment_progress: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.configuration, RobotConfiguration):
            raise ValueError("configuration must be a RobotConfiguration")
        if not isinstance(self.mode, LiveGraspMode):
            raise ValueError("mode must be a LiveGraspMode")
        if type(self.success) is not bool:
            raise ValueError("success must be bool")
        if type(self.candidate_valid) is not bool or type(self.quality_ok) is not bool:
            raise ValueError("candidate_valid and quality_ok must be bool")
        if self.alignment_progress is not None:
            progress = float(self.alignment_progress)
            if not math.isfinite(progress) or not 0.0 <= progress <= 1.0:
                raise ValueError("alignment_progress must be None or in [0, 1]")
            object.__setattr__(self, "alignment_progress", progress)
        if self.desired_object is not None and not isinstance(
            self.desired_object, Pose
        ):
            raise ValueError("desired_object must be Pose or None")
        for name in ("raw_wrist_targets", "assisted_wrist_targets"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, HandPoses):
                raise ValueError(f"{name} must be HandPoses or None")
        if not isinstance(self.diagnostics, LiveGraspDiagnostics):
            raise ValueError("diagnostics must be LiveGraspDiagnostics")

    @property
    def q_sdk(self):
        return self.configuration.q_sdk


class LiveGraspTeleopSession:
    """Switch atomically between independent hands and one rigid object."""

    _ALIGNMENT_PREFLIGHT_STEPS = 10

    _ADVISORY_IK_REASONS = {
        "hand_position_residual",
        "hand_orientation_residual",
    }

    _HARD_SOURCE_REASONS = {
        "invalid_vr_sample",
        "invalid_object_pose",
        "vr_source_stale",
        "object_source_stale",
        "vr_session_changed",
        "object_source_changed",
        "vr_sequence_not_progressing",
        "object_sequence_not_progressing",
    }

    def __init__(
        self,
        ik,
        contact: PalmContactModel,
        approach: GraspApproachController,
        virtual_object: VirtualObjectFusion,
        *,
        marker_object: Pose = Pose(
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]
        ),
        max_source_age_s: float = 0.15,
    ) -> None:
        for name in ("forward", "solve", "reset", "config"):
            if not hasattr(ik, name):
                raise ValueError(f"ik must provide {name}")
        if not isinstance(contact, PalmContactModel):
            raise ValueError("contact must be a PalmContactModel")
        if not isinstance(approach, GraspApproachController):
            raise ValueError("approach must be a GraspApproachController")
        if approach.contact is not contact:
            raise ValueError("approach must use the supplied contact model")
        if not isinstance(virtual_object, VirtualObjectFusion):
            raise ValueError("virtual_object must be a VirtualObjectFusion")
        if not isinstance(marker_object, Pose):
            raise ValueError("marker_object must be a Pose")
        source_age = float(max_source_age_s)
        if not math.isfinite(source_age) or source_age <= 0.0:
            raise ValueError("max_source_age_s must be finite and positive")
        self.ik = ik
        self.contact = contact
        self.approach = approach
        self.virtual_object = virtual_object
        self.virtual_object.advisory_closure = True
        self.max_source_age_s = source_age
        self.grasp_assist_enabled = False
        self.alignment = GraspAlignment()
        self.object_controller = ObjectCentricBimanualIK(
            ik,
            RigidBimanualGrasp(marker_object),
            advisory_residuals=True,
        )
        self.mode = LiveGraspMode.HAND_TELEOP
        self._accepted_configuration: RobotConfiguration | None = None
        self._controller_reference: HandPoses | None = None
        self._wrist_reference: HandPoses | None = None
        self._latest_input: LiveGraspInput | None = None
        self._last_result: LiveGraspResult | None = None
        self._vr_session_id: str | None = None
        self._object_source: str | None = None
        self._last_vr_sequence: int | None = None
        self._last_object_sequence: int | None = None
        self._robot_object_at_lock: Pose | None = None
        self._last_desired_object: Pose | None = None
        self._object_command_sequence = 0
        self._alignment_failure_reason: str | None = None

    @classmethod
    def _classify_ik_reasons(
        cls, reasons: tuple[str, ...]
    ) -> tuple[tuple[str, ...], tuple[str, ...]]:
        warnings = tuple(
            reason for reason in reasons if reason in cls._ADVISORY_IK_REASONS
        )
        hard = tuple(
            reason for reason in reasons if reason not in cls._ADVISORY_IK_REASONS
        )
        return warnings, hard

    @staticmethod
    def _chest_controllers(value: VrControllerSample) -> HandPoses:
        return HandPoses(
            relative_pose(value.poses.torso, value.poses.left),
            relative_pose(value.poses.torso, value.poses.right),
        )

    def _measured_object_pose(self, value: ObjectPoseSample) -> Pose:
        return self.object_controller.grasp.object_pose(value)

    def _recenter(
        self, value: LiveGraspInput, configuration: RobotConfiguration
    ) -> None:
        self._controller_reference = self._chest_controllers(value.vr)
        self._wrist_reference = self.ik.forward(configuration)

    def _raw_wrists(self, value: VrControllerSample) -> HandPoses:
        if self._controller_reference is None or self._wrist_reference is None:
            raise LiveGraspFault("session_not_initialized")
        current = self._chest_controllers(value)
        return HandPoses(
            compose_pose(
                self._wrist_reference.left,
                relative_pose(self._controller_reference.left, current.left),
            ),
            compose_pose(
                self._wrist_reference.right,
                relative_pose(self._controller_reference.right, current.right),
            ),
        )

    def _basic_source_reason(self, value: LiveGraspInput) -> str | None:
        if not value.vr.valid:
            return "invalid_vr_sample"
        if not value.measured_object.valid:
            return "invalid_object_pose"
        if (
            value.vr.received_at_s - value.vr.source_timestamp_s
            > self.max_source_age_s
        ):
            return "vr_source_stale"
        if (
            value.measured_object.received_at_s
            - value.measured_object.source_timestamp_s
            > self.max_source_age_s
        ):
            return "object_source_stale"
        return None

    def _ordered_source_reason(self, value: LiveGraspInput) -> str | None:
        basic = self._basic_source_reason(value)
        if basic is not None:
            return basic
        if self._vr_session_id is not None and value.vr.session_id != self._vr_session_id:
            return "vr_session_changed"
        if self._object_source is not None and value.measured_object.source != self._object_source:
            return "object_source_changed"
        if self._last_vr_sequence is not None and value.vr.sequence <= self._last_vr_sequence:
            return "vr_sequence_not_progressing"
        if (
            self._last_object_sequence is not None
            and value.measured_object.sequence <= self._last_object_sequence
        ):
            return "object_sequence_not_progressing"
        return None

    def _consume_source(self, value: LiveGraspInput) -> None:
        self._latest_input = value
        self._vr_session_id = value.vr.session_id
        self._object_source = value.measured_object.source
        self._last_vr_sequence = value.vr.sequence
        self._last_object_sequence = value.measured_object.sequence

    def _diagnostics(
        self,
        *,
        blockers: tuple[str, ...],
        reasons: tuple[str, ...],
        residuals: BimanualPalmResiduals,
        operator_closure: OperatorClosureError | None = None,
        object_diagnostics: ObjectCentricDiagnostics | None = None,
        grasp_readiness: GraspReadiness = GraspReadiness.FAR,
        warnings: tuple[str, ...] = (),
        hard_reasons: tuple[str, ...] = (),
    ) -> LiveGraspDiagnostics:
        return LiveGraspDiagnostics(
            lock_blockers=blockers,
            command_reasons=reasons,
            palm_residuals=residuals,
            operator_closure=operator_closure,
            object_diagnostics=object_diagnostics,
            grasp_readiness=grasp_readiness,
            warnings=warnings,
            hard_reasons=hard_reasons,
        )

    def _eligibility(
        self,
        configuration: RobotConfiguration,
        world_object: Pose,
        *,
        candidate_valid: bool,
        collision_free: bool,
        reasons: tuple[str, ...],
    ) -> GraspEligibility:
        return self.approach.eligibility(
            self.ik.forward(configuration),
            world_object,
            ik_success=candidate_valid,
            sources_valid=True,
            collision_free=collision_free,
            joint_limits_ok=not any(
                reason in {"joint_limit", "joint_limits"} for reason in reasons
            ),
        )

    def initialize(
        self, value: LiveGraspInput, configuration: RobotConfiguration
    ) -> LiveGraspResult:
        if not isinstance(value, LiveGraspInput):
            raise ValueError("value must be a LiveGraspInput")
        if not isinstance(configuration, RobotConfiguration):
            raise ValueError("configuration must be a RobotConfiguration")
        reason = self._basic_source_reason(value)
        if reason is not None:
            raise LiveGraspFault(reason)
        self.object_controller.unlock()
        self.virtual_object.unlock()
        self.alignment.clear()
        self._alignment_failure_reason = None
        self._accepted_configuration = configuration
        self._consume_source(value)
        self._recenter(value, configuration)
        self.mode = LiveGraspMode.HAND_TELEOP
        world_object = self._measured_object_pose(value.measured_object)
        wrists = self.ik.forward(configuration)
        residuals = self.contact.residuals(
            self.contact.palms_from_wrists(wrists), world_object
        )
        readiness = self.approach.eligibility(
            wrists,
            world_object,
            ik_success=True,
            sources_valid=True,
            collision_free=True,
            joint_limits_ok=True,
        ).readiness
        result = LiveGraspResult(
            configuration=configuration,
            mode=self.mode,
            success=True,
            desired_object=None,
            raw_wrist_targets=wrists,
            assisted_wrist_targets=wrists,
            diagnostics=self._diagnostics(
                blockers=("grasp_not_evaluated",),
                reasons=(),
                residuals=residuals,
                grasp_readiness=readiness,
            ),
        )
        self._last_result = result
        return result

    def _require_initialized(self) -> RobotConfiguration:
        if self._accepted_configuration is None or self._last_result is None:
            raise LiveGraspFault("session_not_initialized")
        return self._accepted_configuration

    def _fault_result(self, reason: str) -> LiveGraspResult:
        configuration = self._require_initialized()
        assert self._last_result is not None
        self.mode = LiveGraspMode.FAULT_LOCKED
        self.alignment.clear()
        previous = self._last_result.diagnostics
        result = LiveGraspResult(
            configuration=configuration,
            mode=self.mode,
            success=False,
            desired_object=self._last_desired_object,
            raw_wrist_targets=None,
            assisted_wrist_targets=None,
            diagnostics=self._diagnostics(
                blockers=previous.lock_blockers,
                reasons=(reason,),
                residuals=previous.palm_residuals,
                operator_closure=previous.operator_closure,
                object_diagnostics=previous.object_diagnostics,
                grasp_readiness=previous.grasp_readiness,
                hard_reasons=(reason,),
            ),
            candidate_valid=False,
            quality_ok=False,
        )
        self._last_result = result
        return result

    def _update_hand(self, value: LiveGraspInput) -> LiveGraspResult:
        configuration = self._require_initialized()
        world_object = self._measured_object_pose(value.measured_object)
        raw_wrists = self._raw_wrists(value.vr)
        attempt = self.ik.solve(
            configuration,
            raw_wrists,
            palm_facing_weight=0.0,
        )
        warnings, hard_reasons = self._classify_ik_reasons(tuple(attempt.reasons))
        if self._alignment_failure_reason is not None:
            warnings = tuple((*warnings, self._alignment_failure_reason))
        candidate_valid = attempt.collision_free and not hard_reasons
        if candidate_valid:
            self._accepted_configuration = attempt.configuration
        solved_configuration = (
            attempt.configuration if candidate_valid else configuration
        )
        eligibility = self._eligibility(
            solved_configuration,
            world_object,
            candidate_valid=candidate_valid,
            collision_free=attempt.collision_free,
            reasons=tuple(attempt.reasons),
        )
        self.mode = LiveGraspMode.HAND_TELEOP
        result = LiveGraspResult(
            configuration=self._accepted_configuration,
            mode=self.mode,
            success=candidate_valid,
            desired_object=None,
            raw_wrist_targets=raw_wrists,
            assisted_wrist_targets=raw_wrists,
            diagnostics=self._diagnostics(
                blockers=eligibility.blockers,
                reasons=hard_reasons,
                residuals=eligibility.residuals,
                grasp_readiness=eligibility.readiness,
                warnings=warnings,
                hard_reasons=hard_reasons,
            ),
            candidate_valid=candidate_valid,
            quality_ok=not warnings,
        )
        self._last_result = result
        return result

    @property
    def can_lock(self) -> bool:
        return (
            self.mode is LiveGraspMode.HAND_TELEOP
            and self._last_result is not None
            and self._last_result.candidate_valid
        )

    def _cancel_alignment(self, reason: str) -> LiveGraspResult:
        configuration = self._require_initialized()
        assert self._latest_input is not None
        self.alignment.clear()
        self._recenter(self._latest_input, configuration)
        self.mode = LiveGraspMode.HAND_TELEOP
        world_object = self._measured_object_pose(
            self._latest_input.measured_object
        )
        eligibility = self._eligibility(
            configuration,
            world_object,
            candidate_valid=False,
            collision_free=False,
            reasons=(reason,),
        )
        hard_reason = f"grasp_alignment_failed:{reason}"
        self._alignment_failure_reason = hard_reason
        result = LiveGraspResult(
            configuration=configuration,
            mode=self.mode,
            success=False,
            desired_object=None,
            raw_wrist_targets=self.ik.forward(configuration),
            assisted_wrist_targets=self.ik.forward(configuration),
            diagnostics=self._diagnostics(
                blockers=eligibility.blockers,
                reasons=(hard_reason,),
                residuals=eligibility.residuals,
                grasp_readiness=eligibility.readiness,
                hard_reasons=(hard_reason,),
            ),
            candidate_valid=False,
            quality_ok=False,
        )
        self._last_result = result
        return result

    def _preflight_alignment(
        self,
        configuration: RobotConfiguration,
        start_wrists: HandPoses,
        pregrasp_wrists: HandPoses,
        contact_wrists: HandPoses,
    ) -> str | None:
        """Return the first hard IK reason along the pending alignment path."""
        preview = GraspAlignment(self.alignment.config)
        preview.start(
            0.0,
            start_wrists,
            contact_wrists,
            pregrasp_wrists=pregrasp_wrists,
        )
        candidate = configuration
        try:
            for step in range(1, self._ALIGNMENT_PREFLIGHT_STEPS + 1):
                timestamp = (
                    self.alignment.config.duration_s
                    * step
                    / self._ALIGNMENT_PREFLIGHT_STEPS
                )
                sample = preview.sample(timestamp)
                attempt = self.ik.solve(
                    candidate,
                    sample.targets,
                    palm_facing_weight=0.0,
                )
                _, hard_reasons = self._classify_ik_reasons(
                    tuple(attempt.reasons)
                )
                if not attempt.collision_free or hard_reasons:
                    return hard_reasons[0] if hard_reasons else "solver_invalid"
                candidate = attempt.configuration
            return None
        finally:
            self.ik.reset(configuration)

    def _reject_alignment_preflight(self, reason: str) -> LiveGraspResult:
        configuration = self._require_initialized()
        assert self._last_result is not None
        self.alignment.clear()
        self.mode = LiveGraspMode.HAND_TELEOP
        hard_reason = f"grasp_alignment_preflight_failed:{reason}"
        self._alignment_failure_reason = hard_reason
        previous = self._last_result.diagnostics
        result = LiveGraspResult(
            configuration=configuration,
            mode=self.mode,
            success=False,
            desired_object=None,
            raw_wrist_targets=self.ik.forward(configuration),
            assisted_wrist_targets=self.ik.forward(configuration),
            diagnostics=self._diagnostics(
                blockers=previous.lock_blockers,
                reasons=(hard_reason,),
                residuals=previous.palm_residuals,
                grasp_readiness=previous.grasp_readiness,
                hard_reasons=(hard_reason,),
            ),
            candidate_valid=False,
            quality_ok=False,
        )
        self._last_result = result
        return result

    def _update_alignment(self, value: LiveGraspInput) -> LiveGraspResult:
        configuration = self._require_initialized()
        sample = self.alignment.sample(value.vr.source_timestamp_s)
        attempt = self.ik.solve(
            configuration,
            sample.targets,
            palm_facing_weight=0.0,
        )
        warnings, hard_reasons = self._classify_ik_reasons(
            tuple(attempt.reasons)
        )
        candidate_valid = attempt.collision_free and not hard_reasons
        if not candidate_valid:
            reason = hard_reasons[0] if hard_reasons else "solver_invalid"
            return self._cancel_alignment(reason)
        self._accepted_configuration = attempt.configuration
        world_object = self._measured_object_pose(value.measured_object)
        eligibility = self._eligibility(
            attempt.configuration,
            world_object,
            candidate_valid=True,
            collision_free=True,
            reasons=tuple(attempt.reasons),
        )
        desired_object: Pose | None = None
        if sample.complete:
            self.virtual_object.capture(value.vr)
            record = self.object_controller.capture(
                value.measured_object,
                attempt.configuration,
                configuration_id=f"live-grasp-q-{value.vr.sequence}",
            )
            self._robot_object_at_lock = record.world_object
            self._last_desired_object = record.world_object
            self._object_command_sequence = record.source_sequence
            desired_object = record.world_object
            self.alignment.clear()
            self.mode = LiveGraspMode.OBJECT_TELEOP
        else:
            self.mode = LiveGraspMode.GRASP_ALIGN
        result = LiveGraspResult(
            configuration=attempt.configuration,
            mode=self.mode,
            success=True,
            desired_object=desired_object,
            raw_wrist_targets=sample.targets,
            assisted_wrist_targets=sample.targets,
            diagnostics=self._diagnostics(
                blockers=eligibility.blockers,
                reasons=(),
                residuals=eligibility.residuals,
                grasp_readiness=eligibility.readiness,
                warnings=warnings,
            ),
            candidate_valid=True,
            quality_ok=not warnings,
            alignment_progress=sample.progress,
        )
        self._last_result = result
        return result

    def _retained_object_result(
        self,
        reasons: tuple[str, ...],
        *,
        operator_closure: OperatorClosureError | None = None,
    ) -> LiveGraspResult:
        configuration = self._require_initialized()
        assert self._last_result is not None
        previous = self._last_result.diagnostics
        result = LiveGraspResult(
            configuration=configuration,
            mode=self.mode,
            success=False,
            desired_object=self._last_desired_object,
            raw_wrist_targets=None,
            assisted_wrist_targets=None,
            diagnostics=self._diagnostics(
                blockers=(),
                reasons=reasons,
                residuals=previous.palm_residuals,
                operator_closure=operator_closure,
                object_diagnostics=previous.object_diagnostics,
                hard_reasons=reasons,
            ),
            candidate_valid=False,
            quality_ok=False,
        )
        self._last_result = result
        return result

    def _update_object(self, value: LiveGraspInput) -> LiveGraspResult:
        if self._robot_object_at_lock is None:
            return self._fault_result("missing_robot_object_lock")
        fusion = self.virtual_object.fuse(value.vr)
        if not fusion.success:
            if any(reason in self._HARD_SOURCE_REASONS for reason in fusion.reasons):
                return self._fault_result(fusion.reasons[0])
            return self._retained_object_result(
                fusion.reasons,
                operator_closure=fusion.closure,
            )
        desired_object = compose_pose(self._robot_object_at_lock, fusion.delta)
        return self._solve_object_target(
            value,
            desired_object,
            source=f"vr-fused:{value.vr.session_id}",
            warnings=fusion.warnings,
            operator_closure=fusion.closure,
        )

    def _solve_object_target(
        self,
        value: LiveGraspInput,
        desired_object: Pose,
        *,
        source: str,
        warnings: tuple[str, ...] = (),
        operator_closure: OperatorClosureError | None = None,
    ) -> LiveGraspResult:
        desired_marker = compose_pose(
            desired_object,
            inverse_pose(self.object_controller.grasp.marker_object),
        )
        self._object_command_sequence += 1
        sample = ObjectPoseSample(
            marker=desired_marker,
            source_timestamp_s=value.vr.source_timestamp_s,
            received_at_s=value.vr.received_at_s,
            sequence=self._object_command_sequence,
            valid=True,
            source=source,
        )
        record = self.object_controller.grasp.record
        if record is None:
            return self._fault_result("missing_robot_grasp_lock")
        object_result = self.object_controller.solve(
            sample,
            expected_session_id=record.session_id,
        )
        if object_result.success:
            self._accepted_configuration = object_result.configuration
            self._last_desired_object = desired_object
        combined_warnings = tuple((*warnings, *object_result.warnings))
        hard_reasons = tuple(object_result.reasons)
        result = LiveGraspResult(
            configuration=self._accepted_configuration,
            mode=self.mode,
            success=object_result.success,
            desired_object=self._last_desired_object,
            raw_wrist_targets=None,
            assisted_wrist_targets=None,
            diagnostics=self._diagnostics(
                blockers=(),
                reasons=tuple(object_result.reasons),
                residuals=self._last_result.diagnostics.palm_residuals,
                operator_closure=operator_closure,
                object_diagnostics=object_result.diagnostics,
                warnings=combined_warnings,
                hard_reasons=hard_reasons,
            ),
            candidate_valid=object_result.success,
            quality_ok=not combined_warnings and object_result.success,
        )
        self._last_result = result
        return result

    def update_object_target(
        self,
        value: LiveGraspInput,
        desired_object: Pose,
    ) -> LiveGraspResult:
        """Drive a locked grasp from one explicit world-frame object pose."""
        if not isinstance(value, LiveGraspInput):
            raise ValueError("value must be a LiveGraspInput")
        if not isinstance(desired_object, Pose):
            raise ValueError("desired_object must be a Pose")
        self._require_initialized()
        if self.mode is not LiveGraspMode.OBJECT_TELEOP:
            raise LiveGraspFault(
                "fault_locked"
                if self.mode is LiveGraspMode.FAULT_LOCKED
                else "object_not_locked"
            )
        reason = self._ordered_source_reason(value)
        if reason is not None:
            self._latest_input = value
            return self._fault_result(reason)
        self._consume_source(value)
        return self._solve_object_target(
            value,
            desired_object,
            source=f"object-handle:{value.vr.session_id}",
        )

    def update(self, value: LiveGraspInput) -> LiveGraspResult:
        if not isinstance(value, LiveGraspInput):
            raise ValueError("value must be a LiveGraspInput")
        self._require_initialized()
        if self.mode is LiveGraspMode.FAULT_LOCKED:
            return self._fault_result("fault_locked")
        reason = self._ordered_source_reason(value)
        if reason is not None:
            self._latest_input = value
            return self._fault_result(reason)
        self._consume_source(value)
        if self.mode is LiveGraspMode.OBJECT_TELEOP:
            return self._update_object(value)
        if self.mode is LiveGraspMode.GRASP_ALIGN:
            return self._update_alignment(value)
        return self._update_hand(value)

    def lock(self) -> LiveGraspResult:
        configuration = self._require_initialized()
        if self.mode is LiveGraspMode.FAULT_LOCKED:
            raise LiveGraspFault("fault_locked")
        if self.mode is not LiveGraspMode.HAND_TELEOP:
            raise LiveGraspFault("hand_not_owner")
        if not self.can_lock:
            raise LiveGraspFault("candidate_hard_rejected")
        assert self._latest_input is not None
        world_object = self._measured_object_pose(
            self._latest_input.measured_object
        )
        start_wrists = self.ik.forward(configuration)
        contact_wrists = self.contact.wrists_from_palms(
            self.contact.grasp_palms(world_object)
        )
        pregrasp_wrists = self.contact.wrists_from_palms(
            self.contact.pregrasp_palms(
                world_object,
                standoff_m=self.alignment.config.pregrasp_standoff_m,
            )
        )
        preflight_reason = self._preflight_alignment(
            configuration,
            start_wrists,
            pregrasp_wrists,
            contact_wrists,
        )
        if preflight_reason is not None:
            return self._reject_alignment_preflight(preflight_reason)
        self._alignment_failure_reason = None
        self.alignment.start(
            self._latest_input.vr.source_timestamp_s,
            start_wrists,
            contact_wrists,
            pregrasp_wrists=pregrasp_wrists,
        )
        self.mode = LiveGraspMode.GRASP_ALIGN
        assert self._last_result is not None
        previous = self._last_result.diagnostics
        result = LiveGraspResult(
            configuration=configuration,
            mode=self.mode,
            success=True,
            desired_object=None,
            raw_wrist_targets=start_wrists,
            assisted_wrist_targets=start_wrists,
            diagnostics=self._diagnostics(
                blockers=previous.lock_blockers,
                reasons=(),
                residuals=previous.palm_residuals,
                grasp_readiness=previous.grasp_readiness,
            ),
            candidate_valid=True,
            quality_ok=self._last_result.quality_ok,
            alignment_progress=0.0,
        )
        self._last_result = result
        return result

    def unlock(self, value: LiveGraspInput | None = None) -> LiveGraspResult:
        configuration = self._require_initialized()
        if self.mode not in {
            LiveGraspMode.GRASP_ALIGN,
            LiveGraspMode.OBJECT_TELEOP,
        }:
            raise LiveGraspFault(
                "fault_locked"
                if self.mode is LiveGraspMode.FAULT_LOCKED
                else "object_not_locked"
            )
        if value is not None:
            if not isinstance(value, LiveGraspInput):
                raise ValueError("value must be a LiveGraspInput or None")
            reason = self._ordered_source_reason(value)
            if reason is not None:
                self._latest_input = value
                return self._fault_result(reason)
            self._consume_source(value)
        assert self._latest_input is not None
        if self.mode is LiveGraspMode.OBJECT_TELEOP:
            self.object_controller.unlock()
            self.virtual_object.unlock()
        self.alignment.clear()
        self._alignment_failure_reason = None
        self._recenter(self._latest_input, configuration)
        self._robot_object_at_lock = None
        self._last_desired_object = None
        self.mode = LiveGraspMode.HAND_TELEOP
        world_object = self._measured_object_pose(self._latest_input.measured_object)
        residuals = self.contact.residuals(
            self.contact.palms_from_wrists(self.ik.forward(configuration)),
            world_object,
        )
        result = LiveGraspResult(
            configuration=configuration,
            mode=self.mode,
            success=True,
            desired_object=None,
            raw_wrist_targets=self.ik.forward(configuration),
            assisted_wrist_targets=self.ik.forward(configuration),
            diagnostics=self._diagnostics(
                blockers=("grasp_not_evaluated",),
                reasons=(),
                residuals=residuals,
                grasp_readiness=self.approach.eligibility(
                    self.ik.forward(configuration),
                    world_object,
                    ik_success=True,
                    sources_valid=True,
                    collision_free=True,
                    joint_limits_ok=True,
                ).readiness,
            ),
        )
        self._last_result = result
        return result

    def recover_hand_control(self, value: LiveGraspInput) -> LiveGraspResult:
        """Recenter controller ownership on the last accepted hand posture."""
        if not isinstance(value, LiveGraspInput):
            raise ValueError("value must be a LiveGraspInput")
        configuration = self._require_initialized()
        assert self._last_result is not None
        if (
            self.mode is not LiveGraspMode.HAND_TELEOP
            or self._last_result.candidate_valid
        ):
            raise LiveGraspFault("hand_control_not_blocked")
        reason = self._ordered_source_reason(value)
        if reason is not None:
            self._latest_input = value
            return self._fault_result(reason)

        self.alignment.clear()
        self._alignment_failure_reason = None
        self.ik.reset(configuration)
        self._consume_source(value)
        self._recenter(value, configuration)
        world_object = self._measured_object_pose(value.measured_object)
        wrists = self.ik.forward(configuration)
        eligibility = self._eligibility(
            configuration,
            world_object,
            candidate_valid=True,
            collision_free=True,
            reasons=(),
        )
        result = LiveGraspResult(
            configuration=configuration,
            mode=LiveGraspMode.HAND_TELEOP,
            success=True,
            desired_object=None,
            raw_wrist_targets=wrists,
            assisted_wrist_targets=wrists,
            diagnostics=self._diagnostics(
                blockers=eligibility.blockers,
                reasons=(),
                residuals=eligibility.residuals,
                grasp_readiness=eligibility.readiness,
            ),
            candidate_valid=True,
            quality_ok=True,
        )
        self._last_result = result
        return result

    def reset_fault(self) -> LiveGraspResult:
        configuration = self._require_initialized()
        if self.mode is not LiveGraspMode.FAULT_LOCKED:
            raise LiveGraspFault("not_fault_locked")
        assert self._latest_input is not None
        reason = self._basic_source_reason(self._latest_input)
        if reason is not None:
            raise LiveGraspFault(reason)
        self.object_controller.unlock()
        self.virtual_object.unlock()
        self.alignment.clear()
        self._alignment_failure_reason = None
        self._consume_source(self._latest_input)
        self._recenter(self._latest_input, configuration)
        self._robot_object_at_lock = None
        self._last_desired_object = None
        self.mode = LiveGraspMode.HAND_TELEOP
        world_object = self._measured_object_pose(self._latest_input.measured_object)
        residuals = self.contact.residuals(
            self.contact.palms_from_wrists(self.ik.forward(configuration)),
            world_object,
        )
        result = LiveGraspResult(
            configuration=configuration,
            mode=self.mode,
            success=True,
            desired_object=None,
            raw_wrist_targets=self.ik.forward(configuration),
            assisted_wrist_targets=self.ik.forward(configuration),
            diagnostics=self._diagnostics(
                blockers=("grasp_not_evaluated",),
                reasons=(),
                residuals=residuals,
            ),
        )
        self._last_result = result
        return result
