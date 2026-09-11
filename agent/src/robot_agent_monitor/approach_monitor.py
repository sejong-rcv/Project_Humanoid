"""Deterministic bilateral visual pre-grasp monitor."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace

from .approach_config import APPROACH_DEMO_CONFIG, ApproachConfig
from .approach_contracts import (
    ApproachActiveSkill,
    ApproachEvidenceItem,
    ApproachPhase,
    ApproachReason,
    ApproachSample,
    ApproachSnapshot,
    ApproachStatus,
    MarkerObservation,
    StopTicket,
    TrackingState,
    VlaStatus,
)


class ApproachMonitor:
    def __init__(self, config: ApproachConfig = APPROACH_DEMO_CONFIG) -> None:
        self.config = config
        self._run_id: str | None = None
        self._ready_anchor_t_s: float | None = None
        self._settle_anchor_t_s: float | None = None
        self._vla_acknowledged_t_s: float | None = None
        self._approach_ready_event_id: str | None = None
        self._event_sequence = 0
        self._terminal: ApproachSnapshot | None = None

    def evaluate(
        self, sample: ApproachSample, stop_ticket: StopTicket | None = None
    ) -> ApproachSnapshot:
        self._bind_run(sample.run_id)
        if self._terminal is not None:
            return replace(self._terminal, seq=sample.seq, t_s=sample.t_s)

        if sample.active_skill is not ApproachActiveSkill.VLA_APPROACH:
            self._reset_attempt()
            return self._snapshot(
                sample,
                ApproachPhase.WAITING,
                ApproachStatus.RUNNING,
                ApproachReason.NONE,
                stop_ticket=stop_ticket,
            )

        if sample.left is None or sample.right is None or sample.torso is None:
            self._reset_observation_dwell()
            return self._event_snapshot(
                sample,
                ApproachPhase.UNKNOWN,
                ApproachStatus.UNKNOWN,
                ApproachReason.MISSING_REQUIRED_OBSERVATION,
                uncertain=True,
                uncertainty_reasons=("one or more required observations are absent",),
                stop_ticket=stop_ticket,
            )

        observations = (sample.left, sample.right, sample.torso)
        ages = tuple(sample.t_s - item.capture_t_s for item in observations)
        if any(age > self.config.freshness_limit_s for age in ages):
            self._reset_observation_dwell()
            return self._event_snapshot(
                sample,
                ApproachPhase.UNKNOWN,
                ApproachStatus.UNKNOWN,
                ApproachReason.STALE,
                uncertain=True,
                uncertainty_reasons=("observation age exceeds freshness limit",),
                stop_ticket=stop_ticket,
            )

        capture_times = tuple(item.capture_t_s for item in observations)
        skew = max(capture_times) - min(capture_times)
        if skew > self.config.maximum_camera_skew_s:
            self._reset_observation_dwell()
            return self._event_snapshot(
                sample,
                ApproachPhase.UNKNOWN,
                ApproachStatus.UNKNOWN,
                ApproachReason.OBSERVATION_UNSYNCED,
                uncertain=True,
                uncertainty_reasons=("camera timestamps exceed synchronization limit",),
                stop_ticket=stop_ticket,
            )

        if (
            sample.left.tracking_state is not TrackingState.VISIBLE
            or sample.right.tracking_state is not TrackingState.VISIBLE
        ):
            self._reset_observation_dwell()
            return self._event_snapshot(
                sample,
                ApproachPhase.UNKNOWN,
                ApproachStatus.UNKNOWN,
                ApproachReason.MARKER_NOT_VISIBLE,
                uncertain=True,
                uncertainty_reasons=("both wrist markers must be fully visible",),
                stop_ticket=stop_ticket,
            )

        if not sample.torso.box_visible or sample.torso.scene_occluded:
            self._reset_observation_dwell()
            return self._event_snapshot(
                sample,
                ApproachPhase.UNKNOWN,
                ApproachStatus.UNKNOWN,
                ApproachReason.SCENE_NOT_VISIBLE,
                uncertain=True,
                uncertainty_reasons=("torso scene observation is not usable",),
                stop_ticket=stop_ticket,
            )

        if sample.torso.box_displaced_before_grasp:
            return self._latch(
                self._event_snapshot(
                    sample,
                    ApproachPhase.REAPPROACH_REQUIRED,
                    ApproachStatus.FAILED,
                    ApproachReason.BOX_DISPLACED,
                    stop_ticket=stop_ticket,
                )
            )

        if not self._bilateral_ready(sample.left, sample.right):
            self._ready_anchor_t_s = None
            self._settle_anchor_t_s = None
            if self._vla_acknowledged_t_s is not None or sample.vla_status is VlaStatus.STOPPED:
                return self._latch(
                    self._event_snapshot(
                        sample,
                        ApproachPhase.REAPPROACH_REQUIRED,
                        ApproachStatus.FAILED,
                        ApproachReason.POSE_LOST_AFTER_STOP,
                        stop_ticket=stop_ticket,
                    )
                )
            return self._snapshot(
                sample,
                ApproachPhase.APPROACHING,
                ApproachStatus.RUNNING,
                ApproachReason.REFERENCE_VIEW_ERROR,
                stop_ticket=stop_ticket,
            )

        if sample.vla_status is VlaStatus.STOP_FAILED:
            if stop_ticket is None:
                raise ValueError("STOP_FAILED requires a stop ticket")
            return self.latch_lifecycle_failure(
                sample, ApproachReason.VLA_STOP_FAILED, stop_ticket
            )

        if self._approach_ready_event_id is None:
            if self._ready_anchor_t_s is None:
                self._ready_anchor_t_s = sample.t_s
            if sample.t_s - self._ready_anchor_t_s < self.config.approach_ready_dwell_s:
                return self._snapshot(
                    sample,
                    ApproachPhase.APPROACHING,
                    ApproachStatus.RUNNING,
                    ApproachReason.NONE,
                    stop_ticket=stop_ticket,
                )
            self._approach_ready_event_id = self._next_event_id()
            return self._snapshot(
                sample,
                ApproachPhase.APPROACH_READY,
                ApproachStatus.READY,
                ApproachReason.BILATERAL_GRASP_POSE_REACHED,
                event_id=self._approach_ready_event_id,
                stop_ticket=stop_ticket,
            )

        if sample.vla_status is VlaStatus.RUNNING:
            return self._snapshot(
                sample,
                ApproachPhase.APPROACH_READY,
                ApproachStatus.READY,
                ApproachReason.BILATERAL_GRASP_POSE_REACHED,
                event_id=self._approach_ready_event_id,
                stop_ticket=stop_ticket,
            )

        if sample.vla_status is VlaStatus.STOP_REQUESTED:
            return self._snapshot(
                sample,
                ApproachPhase.VLA_STOPPING,
                ApproachStatus.RUNNING,
                ApproachReason.VLA_STOP_REQUESTED,
                event_id=self._approach_ready_event_id,
                stop_ticket=stop_ticket,
            )

        if self._vla_acknowledged_t_s is None:
            self._vla_acknowledged_t_s = sample.t_s
            self._settle_anchor_t_s = sample.t_s
        assert self._settle_anchor_t_s is not None
        if sample.t_s - self._settle_anchor_t_s < self.config.settle_dwell_s:
            return self._snapshot(
                sample,
                ApproachPhase.VLA_STOPPING,
                ApproachStatus.RUNNING,
                ApproachReason.VLA_STOP_REQUESTED,
                event_id=self._approach_ready_event_id,
                stop_ticket=stop_ticket,
            )

        return self._latch(
            self._event_snapshot(
                sample,
                ApproachPhase.READY_STABLE,
                ApproachStatus.SUCCEEDED,
                ApproachReason.READY_STABLE,
                transition_allowed=True,
                stop_ticket=stop_ticket,
            )
        )

    def latch_lifecycle_failure(
        self,
        sample: ApproachSample,
        reason: ApproachReason,
        ticket: StopTicket,
    ) -> ApproachSnapshot:
        self._bind_run(sample.run_id)
        if reason not in (
            ApproachReason.VLA_STOP_TIMEOUT,
            ApproachReason.VLA_STOP_FAILED,
        ):
            raise ValueError("reason must be a VLA lifecycle failure")
        if self._terminal is not None:
            return replace(self._terminal, seq=sample.seq, t_s=sample.t_s)
        return self._latch(
            self._event_snapshot(
                sample,
                ApproachPhase.VLA_STOPPING,
                ApproachStatus.FAILED,
                reason,
                stop_ticket=ticket,
            )
        )

    def _bind_run(self, run_id: str) -> None:
        if self._run_id is None:
            self._run_id = run_id
        elif self._run_id != run_id:
            raise ValueError("run_id changed; create a new ApproachMonitor")

    def _reset_attempt(self) -> None:
        self._ready_anchor_t_s = None
        self._settle_anchor_t_s = None
        self._vla_acknowledged_t_s = None
        self._approach_ready_event_id = None

    def _reset_observation_dwell(self) -> None:
        if self._approach_ready_event_id is None:
            self._ready_anchor_t_s = None
        self._settle_anchor_t_s = None

    def _bilateral_ready(
        self, left: MarkerObservation, right: MarkerObservation
    ) -> bool:
        return self._marker_ready(left) and self._marker_ready(right)

    def _marker_ready(self, marker: MarkerObservation) -> bool:
        assert marker.center_error_uv is not None
        assert marker.scale_error is not None
        assert marker.rotation_error_rad is not None
        assert marker.perspective_error is not None
        return (
            abs(marker.center_error_uv[0]) <= self.config.maximum_center_error_u
            and abs(marker.center_error_uv[1]) <= self.config.maximum_center_error_v
            and abs(marker.scale_error) <= self.config.maximum_scale_error
            and abs(marker.rotation_error_rad)
            <= self.config.maximum_rotation_error_rad
            and abs(marker.perspective_error)
            <= self.config.maximum_perspective_error
        )

    def _next_event_id(self) -> str:
        assert self._run_id is not None
        self._event_sequence += 1
        return f"{self._run_id}:{self._event_sequence}"

    def _event_snapshot(
        self,
        sample: ApproachSample,
        phase: ApproachPhase,
        status: ApproachStatus,
        reason: ApproachReason,
        *,
        transition_allowed: bool = False,
        uncertain: bool = False,
        uncertainty_reasons: tuple[str, ...] = (),
        stop_ticket: StopTicket | None = None,
    ) -> ApproachSnapshot:
        return self._snapshot(
            sample,
            phase,
            status,
            reason,
            transition_allowed=transition_allowed,
            event_id=self._next_event_id(),
            uncertain=uncertain,
            uncertainty_reasons=uncertainty_reasons,
            stop_ticket=stop_ticket,
        )

    def _snapshot(
        self,
        sample: ApproachSample,
        phase: ApproachPhase,
        status: ApproachStatus,
        reason: ApproachReason,
        *,
        transition_allowed: bool = False,
        event_id: str | None = None,
        uncertain: bool = False,
        uncertainty_reasons: tuple[str, ...] = (),
        stop_ticket: StopTicket | None = None,
    ) -> ApproachSnapshot:
        evidence = (
            ApproachEvidenceItem(
                rule=reason.value.lower(),
                values=self._operands(sample, stop_ticket),
            ),
        )
        return ApproachSnapshot(
            output_schema_version="0.1",
            monitor_kind="APPROACH_RULE_BASED",
            monitor_version="0.1.0",
            config_version=self.config.version,
            run_id=sample.run_id,
            seq=sample.seq,
            t_s=sample.t_s,
            phase=phase,
            status=status,
            primary_reason=reason,
            transition_allowed=transition_allowed,
            event_id=event_id,
            uncertain=uncertain,
            uncertainty_reasons=uncertainty_reasons,
            evidence=evidence,
            stop_ticket=stop_ticket,
        )

    def _operands(
        self, sample: ApproachSample, stop_ticket: StopTicket | None
    ) -> dict[str, object]:
        observations = {
            "left": sample.left,
            "right": sample.right,
            "torso": sample.torso,
        }
        capture_times = {
            name: item.capture_t_s if item is not None else None
            for name, item in observations.items()
        }
        ages = {
            name: sample.t_s - item.capture_t_s if item is not None else None
            for name, item in observations.items()
        }
        present_times = [value for value in capture_times.values() if value is not None]
        skew = (
            max(present_times) - min(present_times)
            if len(present_times) == len(observations)
            else None
        )

        def errors(marker: MarkerObservation | None) -> dict[str, object] | None:
            if marker is None:
                return None
            return {
                "center_error_uv": (
                    list(marker.center_error_uv)
                    if marker.center_error_uv is not None
                    else None
                ),
                "scale_error": marker.scale_error,
                "rotation_error_rad": marker.rotation_error_rad,
                "perspective_error": marker.perspective_error,
            }

        torso = (
            {
                "box_visible": sample.torso.box_visible,
                "box_displaced_before_grasp": sample.torso.box_displaced_before_grasp,
                "scene_occluded": sample.torso.scene_occluded,
                "quality_flags": list(sample.torso.quality_flags),
            }
            if sample.torso is not None
            else None
        )
        return {
            "sample_t_s": sample.t_s,
            "capture_t_s": capture_times,
            "ages_s": ages,
            "camera_skew_s": skew,
            "tracking_states": {
                "left": (
                    sample.left.tracking_state.value if sample.left is not None else None
                ),
                "right": (
                    sample.right.tracking_state.value if sample.right is not None else None
                ),
            },
            "visual_errors": {
                "left": errors(sample.left),
                "right": errors(sample.right),
            },
            "thresholds": {
                "freshness_limit_s": self.config.freshness_limit_s,
                "maximum_camera_skew_s": self.config.maximum_camera_skew_s,
                "maximum_center_error_u": self.config.maximum_center_error_u,
                "maximum_center_error_v": self.config.maximum_center_error_v,
                "maximum_scale_error": self.config.maximum_scale_error,
                "maximum_rotation_error_rad": self.config.maximum_rotation_error_rad,
                "maximum_perspective_error": self.config.maximum_perspective_error,
            },
            "dwell": {
                "ready_anchor_t_s": self._ready_anchor_t_s,
                "ready_elapsed_s": (
                    sample.t_s - self._ready_anchor_t_s
                    if self._ready_anchor_t_s is not None
                    else None
                ),
                "ready_required_s": self.config.approach_ready_dwell_s,
                "settle_anchor_t_s": self._settle_anchor_t_s,
                "settle_elapsed_s": (
                    sample.t_s - self._settle_anchor_t_s
                    if self._settle_anchor_t_s is not None
                    else None
                ),
                "settle_required_s": self.config.settle_dwell_s,
            },
            "torso": torso,
            "vla_status": sample.vla_status.value,
            "vla_acknowledged_t_s": self._vla_acknowledged_t_s,
            "stop_ticket": stop_ticket.to_dict() if stop_ticket is not None else None,
        }

    def _latch(self, snapshot: ApproachSnapshot) -> ApproachSnapshot:
        self._terminal = snapshot
        return snapshot


def evaluate_approach_samples(
    samples: Iterable[ApproachSample],
    config: ApproachConfig = APPROACH_DEMO_CONFIG,
) -> tuple[ApproachSnapshot, ...]:
    monitor = ApproachMonitor(config)
    return tuple(monitor.evaluate(sample) for sample in samples)
