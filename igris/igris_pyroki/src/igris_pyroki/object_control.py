"""Atomic object-centric bimanual IK and object reconstruction metrics."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time

import numpy as np

from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.geometry import Pose
from igris_pyroki.object_pose import (
    GraspLockRecord,
    ObjectPoseSample,
    ObjectTeleopFault,
    ObjectTeleopState,
    RigidBimanualGrasp,
)
from igris_pyroki.result import WaistAssistDiagnostics
from igris_pyroki._rigid import (
    compose_pose,
    inverse_pose,
    quaternion_angle,
)


@dataclass(frozen=True)
class ObjectTrackingError:
    position_m: float
    orientation_rad: float

    def __post_init__(self) -> None:
        for name in ("position_m", "orientation_rad"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
            object.__setattr__(self, name, value)


@dataclass(frozen=True)
class ObjectCentricDiagnostics:
    session_id: int
    object_sequence: int
    pose_age_s: float
    left_object_error: ObjectTrackingError
    right_object_error: ObjectTrackingError
    closure_error: ObjectTrackingError
    solve_time_s: float
    accepted_count: int
    rejected_count: int
    last_success_object_sequence: int | None
    ik: WaistAssistDiagnostics | None

    def __post_init__(self) -> None:
        for name in ("session_id", "object_sequence", "accepted_count", "rejected_count"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        for name in ("pose_age_s", "solve_time_s"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
            object.__setattr__(self, name, value)
        if not all(
            isinstance(value, ObjectTrackingError)
            for value in (
                self.left_object_error,
                self.right_object_error,
                self.closure_error,
            )
        ):
            raise ValueError("object errors must be ObjectTrackingError values")
        if self.last_success_object_sequence is not None:
            value = self.last_success_object_sequence
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(
                    "last_success_object_sequence must be None or non-negative"
                )
        if self.ik is not None and not isinstance(self.ik, WaistAssistDiagnostics):
            raise ValueError("ik must be WaistAssistDiagnostics or None")


@dataclass(frozen=True)
class ObjectCentricIKResult:
    configuration: RobotConfiguration
    candidate_configuration: RobotConfiguration | None
    success: bool
    state: ObjectTeleopState
    reasons: tuple[str, ...]
    diagnostics: ObjectCentricDiagnostics
    warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.configuration, RobotConfiguration):
            raise ValueError("configuration must be a RobotConfiguration")
        if self.candidate_configuration is not None and not isinstance(
            self.candidate_configuration, RobotConfiguration
        ):
            raise ValueError(
                "candidate_configuration must be RobotConfiguration or None"
            )
        if type(self.success) is not bool:
            raise ValueError("success must be bool")
        if not isinstance(self.state, ObjectTeleopState):
            raise ValueError("state must be an ObjectTeleopState")
        reasons = tuple(str(reason) for reason in self.reasons)
        if any(not reason for reason in reasons):
            raise ValueError("reasons must be non-empty strings")
        object.__setattr__(self, "reasons", reasons)
        warnings = tuple(str(reason) for reason in self.warnings)
        if any(not reason for reason in warnings):
            raise ValueError("warnings must be non-empty strings")
        object.__setattr__(self, "warnings", warnings)
        if not isinstance(self.diagnostics, ObjectCentricDiagnostics):
            raise ValueError("diagnostics must be ObjectCentricDiagnostics")

    @property
    def q_sdk(self) -> np.ndarray:
        return self.configuration.q_sdk


def _pose_error(actual: Pose, expected: Pose) -> ObjectTrackingError:
    return ObjectTrackingError(
        position_m=float(np.linalg.norm(actual.position - expected.position)),
        orientation_rad=quaternion_angle(actual.wxyz, expected.wxyz),
    )


class ObjectCentricBimanualIK:
    """Keep a rigid grasp session while accepting both hand solves atomically."""

    def __init__(
        self,
        ik,
        grasp: RigidBimanualGrasp,
        *,
        advisory_residuals: bool = False,
    ) -> None:
        if not isinstance(grasp, RigidBimanualGrasp):
            raise ValueError("grasp must be a RigidBimanualGrasp")
        for name in ("forward", "solve", "config"):
            if not hasattr(ik, name):
                raise ValueError(f"ik must provide {name}")
        self.ik = ik
        self.grasp = grasp
        if type(advisory_residuals) is not bool:
            raise ValueError("advisory_residuals must be bool")
        self.advisory_residuals = advisory_residuals
        self._accepted_configuration: RobotConfiguration | None = None
        self._accepted_count = 0
        self._rejected_count = 0
        self._last_success_object_sequence: int | None = None

    def capture(
        self,
        sample: ObjectPoseSample,
        configuration: RobotConfiguration,
        *,
        configuration_id: str,
    ) -> GraspLockRecord:
        if not isinstance(configuration, RobotConfiguration):
            raise ValueError("configuration must be a RobotConfiguration")
        hands = self.ik.forward(configuration)
        record = self.grasp.capture(
            sample,
            hands,
            configuration_id=configuration_id,
        )
        self._accepted_configuration = configuration
        self._accepted_count = 0
        self._rejected_count = 0
        self._last_success_object_sequence = sample.sequence
        return record

    def _diagnostics(
        self,
        sample: ObjectPoseSample,
        *,
        started_s: float,
        left_error: ObjectTrackingError | None = None,
        right_error: ObjectTrackingError | None = None,
        closure_error: ObjectTrackingError | None = None,
        ik: WaistAssistDiagnostics | None = None,
    ) -> ObjectCentricDiagnostics:
        zero = ObjectTrackingError(0.0, 0.0)
        record = self.grasp.record
        return ObjectCentricDiagnostics(
            session_id=record.session_id if record is not None else 0,
            object_sequence=sample.sequence,
            pose_age_s=max(
                0.0, sample.received_at_s - sample.source_timestamp_s
            ),
            left_object_error=left_error or zero,
            right_object_error=right_error or zero,
            closure_error=closure_error or zero,
            solve_time_s=time.perf_counter() - started_s,
            accepted_count=self._accepted_count,
            rejected_count=self._rejected_count,
            last_success_object_sequence=self._last_success_object_sequence,
            ik=ik,
        )

    def _non_solve_result(
        self,
        sample: ObjectPoseSample,
        *,
        started_s: float,
        reasons: tuple[str, ...],
    ) -> ObjectCentricIKResult:
        if self._accepted_configuration is None:
            raise ObjectTeleopFault(reasons[-1])
        return ObjectCentricIKResult(
            configuration=self._accepted_configuration,
            candidate_configuration=None,
            success=False,
            state=self.grasp.state,
            reasons=reasons,
            diagnostics=self._diagnostics(sample, started_s=started_s),
        )

    def solve(
        self,
        sample: ObjectPoseSample,
        *,
        expected_session_id: int | None = None,
    ) -> ObjectCentricIKResult:
        if not isinstance(sample, ObjectPoseSample):
            raise ValueError("sample must be an ObjectPoseSample")
        if expected_session_id is not None and (
            isinstance(expected_session_id, bool)
            or not isinstance(expected_session_id, int)
            or expected_session_id <= 0
        ):
            raise ValueError("expected_session_id must be None or positive")
        started = time.perf_counter()
        if self.grasp.state is ObjectTeleopState.UNLOCKED:
            return self._non_solve_result(
                sample,
                started_s=started,
                reasons=("OBJECT_NOT_LOCKED",),
            )
        record = self.grasp.record
        if (
            expected_session_id is not None
            and record is not None
            and expected_session_id != record.session_id
        ):
            self.grasp.fault("grasp_session_mismatch")
            self._rejected_count += 1
            return self._non_solve_result(
                sample,
                started_s=started,
                reasons=("FAULT_LOCKED", "grasp_session_mismatch"),
            )
        try:
            targets = self.grasp.targets(sample)
        except ObjectTeleopFault as exc:
            self._rejected_count += 1
            prefix = (
                "OBJECT_NOT_LOCKED"
                if self.grasp.state is ObjectTeleopState.UNLOCKED
                else "FAULT_LOCKED"
            )
            return self._non_solve_result(
                sample,
                started_s=started,
                reasons=(prefix, exc.reason),
            )
        assert record is not None
        assert self._accepted_configuration is not None
        world_object = self.grasp.object_pose(sample)
        attempt = self.ik.solve(
            self._accepted_configuration,
            targets,
            palm_facing_weight=0.0,
        )
        actual_hands = self.ik.forward(attempt.configuration)
        left_object = compose_pose(
            actual_hands.left,
            inverse_pose(record.object_hands.left),
        )
        right_object = compose_pose(
            actual_hands.right,
            inverse_pose(record.object_hands.right),
        )
        left_error = _pose_error(left_object, world_object)
        right_error = _pose_error(right_object, world_object)
        closure_error = _pose_error(left_object, right_object)
        reasons = list(attempt.reasons)
        position_limit = float(self.ik.config.max_hand_position_error_m)
        orientation_limit = float(self.ik.config.max_hand_orientation_error_rad)
        if any(
            error.position_m > position_limit
            or error.orientation_rad > orientation_limit
            for error in (left_error, right_error)
        ):
            reasons.append("object_tracking_residual")
        if (
            closure_error.position_m > position_limit
            or closure_error.orientation_rad > orientation_limit
        ):
            reasons.append("bimanual_closure_residual")
        warnings: tuple[str, ...] = ()
        hard_reasons = reasons
        if self.advisory_residuals:
            advisory_reason_names = {
                "hand_position_residual",
                "hand_orientation_residual",
                "object_tracking_residual",
                "bimanual_closure_residual",
            }
            warnings = tuple(
                reason for reason in reasons if reason in advisory_reason_names
            )
            hard_reasons = [
                reason for reason in reasons if reason not in advisory_reason_names
            ]
            if (
                not attempt.success or not attempt.collision_free
            ) and not hard_reasons:
                hard_reasons.append("solver_invalid")
        success = (
            (attempt.success and not reasons)
            if not self.advisory_residuals
            else (attempt.collision_free and not hard_reasons)
        )
        if success:
            self._accepted_configuration = attempt.configuration
            self._accepted_count += 1
            self._last_success_object_sequence = sample.sequence
        else:
            self._rejected_count += 1
        diagnostics = self._diagnostics(
            sample,
            started_s=started,
            left_error=left_error,
            right_error=right_error,
            closure_error=closure_error,
            ik=attempt.diagnostics,
        )
        return ObjectCentricIKResult(
            configuration=self._accepted_configuration,
            candidate_configuration=attempt.configuration,
            success=success,
            state=self.grasp.state,
            reasons=(
                ()
                if success
                else ("OBJECT_IK_BLOCKED", *tuple(hard_reasons))
            ),
            diagnostics=diagnostics,
            warnings=warnings,
        )

    def unlock(self) -> None:
        self.grasp.unlock()
