"""Live hand-to-object teleoperation ownership and zero-jump transitions."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math

from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.geometry import HandPoses, Pose
from igris_pyroki.grasp_approach import (
    GraspApproachController,
    GraspEligibility,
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
from igris_pyroki.realtime.transforms import compose_pose, inverse_pose, relative_pose
from igris_pyroki.vr_object_fusion import (
    OperatorClosureError,
    VirtualObjectFusion,
    VrControllerSample,
)


class LiveGraspMode(str, Enum):
    HAND_TELEOP = "HAND_TELEOP"
    GRASP_READY = "GRASP_READY"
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

    def __post_init__(self) -> None:
        for name in ("lock_blockers", "command_reasons"):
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


@dataclass(frozen=True)
class LiveGraspResult:
    configuration: RobotConfiguration
    mode: LiveGraspMode
    success: bool
    desired_object: Pose | None
    raw_wrist_targets: HandPoses | None
    assisted_wrist_targets: HandPoses | None
    diagnostics: LiveGraspDiagnostics

    def __post_init__(self) -> None:
        if not isinstance(self.configuration, RobotConfiguration):
            raise ValueError("configuration must be a RobotConfiguration")
        if not isinstance(self.mode, LiveGraspMode):
            raise ValueError("mode must be a LiveGraspMode")
        if type(self.success) is not bool:
            raise ValueError("success must be bool")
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
        for name in ("forward", "solve", "config"):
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
        self.max_source_age_s = source_age
        self.grasp_assist_enabled = True
        self.object_controller = ObjectCentricBimanualIK(
            ik,
            RigidBimanualGrasp(marker_object),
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
    ) -> LiveGraspDiagnostics:
        return LiveGraspDiagnostics(
            lock_blockers=blockers,
            command_reasons=reasons,
            palm_residuals=residuals,
            operator_closure=operator_closure,
            object_diagnostics=object_diagnostics,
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
        self._accepted_configuration = configuration
        self._consume_source(value)
        self._recenter(value, configuration)
        self.mode = LiveGraspMode.HAND_TELEOP
        world_object = self._measured_object_pose(value.measured_object)
        wrists = self.ik.forward(configuration)
        residuals = self.contact.residuals(
            self.contact.palms_from_wrists(wrists), world_object
        )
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
            ),
        )
        self._last_result = result
        return result

    def _update_hand(self, value: LiveGraspInput) -> LiveGraspResult:
        configuration = self._require_initialized()
        world_object = self._measured_object_pose(value.measured_object)
        raw_wrists = self._raw_wrists(value.vr)
        raw_palms = self.contact.palms_from_wrists(raw_wrists)
        if self.grasp_assist_enabled:
            assisted_palms = self.approach.assist(raw_palms, world_object).palms
        else:
            assisted_palms = raw_palms
        assisted_wrists = self.contact.wrists_from_palms(assisted_palms)
        attempt = self.ik.solve(
            configuration,
            assisted_wrists,
            palm_facing_weight=0.0,
        )
        if attempt.success:
            self._accepted_configuration = attempt.configuration
        solved_configuration = (
            attempt.configuration if attempt.success else configuration
        )
        solved_wrists = self.ik.forward(solved_configuration)
        eligibility: GraspEligibility = self.approach.eligibility(
            solved_wrists,
            world_object,
            ik_success=attempt.success,
            sources_valid=True,
            collision_free=attempt.collision_free,
            joint_limits_ok=not any(
                reason in {"joint_limit", "joint_limits"}
                for reason in attempt.reasons
            ),
        )
        self.mode = (
            LiveGraspMode.GRASP_READY
            if eligibility.ready
            else LiveGraspMode.HAND_TELEOP
        )
        result = LiveGraspResult(
            configuration=self._accepted_configuration,
            mode=self.mode,
            success=attempt.success,
            desired_object=None,
            raw_wrist_targets=raw_wrists,
            assisted_wrist_targets=assisted_wrists,
            diagnostics=self._diagnostics(
                blockers=eligibility.blockers,
                reasons=tuple(attempt.reasons),
                residuals=eligibility.residuals,
            ),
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
            ),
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
            source=f"vr-fused:{value.vr.session_id}",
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
                operator_closure=fusion.closure,
                object_diagnostics=object_result.diagnostics,
            ),
        )
        self._last_result = result
        return result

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
        return self._update_hand(value)

    def lock(self) -> LiveGraspResult:
        configuration = self._require_initialized()
        if self.mode is LiveGraspMode.FAULT_LOCKED:
            raise LiveGraspFault("fault_locked")
        if self.mode is not LiveGraspMode.GRASP_READY:
            raise LiveGraspFault("grasp_not_ready")
        assert self._latest_input is not None
        self.virtual_object.capture(self._latest_input.vr)
        record = self.object_controller.capture(
            self._latest_input.measured_object,
            configuration,
            configuration_id=f"live-grasp-q-{self._latest_input.vr.sequence}",
        )
        self._robot_object_at_lock = record.world_object
        self._last_desired_object = record.world_object
        self._object_command_sequence = record.source_sequence
        self.mode = LiveGraspMode.OBJECT_TELEOP
        assert self._last_result is not None
        result = LiveGraspResult(
            configuration=configuration,
            mode=self.mode,
            success=True,
            desired_object=record.world_object,
            raw_wrist_targets=None,
            assisted_wrist_targets=None,
            diagnostics=self._diagnostics(
                blockers=(),
                reasons=(),
                residuals=self._last_result.diagnostics.palm_residuals,
            ),
        )
        self._last_result = result
        return result

    def unlock(self) -> LiveGraspResult:
        configuration = self._require_initialized()
        if self.mode is not LiveGraspMode.OBJECT_TELEOP:
            raise LiveGraspFault(
                "fault_locked"
                if self.mode is LiveGraspMode.FAULT_LOCKED
                else "object_not_locked"
            )
        assert self._latest_input is not None
        self.object_controller.unlock()
        self.virtual_object.unlock()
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
