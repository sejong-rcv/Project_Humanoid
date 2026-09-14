"""Deterministic virtual-time scenarios for visual approach monitoring."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass

from .approach_config import APPROACH_DEMO_CONFIG, ApproachConfig
from .approach_contracts import (
    ApproachActiveSkill,
    ApproachPhase,
    ApproachRun,
    ApproachRunMetadata,
    ApproachSample,
    ApproachSnapshot,
    ApproachStatus,
    ApproachReason,
    CameraId,
    MarkerObservation,
    TorsoSceneObservation,
    TrackingState,
    VlaStatus,
)
from .approach_coordinator import ApproachCoordinator, SimulatedVlaAdapter
from .contracts import TransportKind

ExpectedFinal = tuple[ApproachPhase, ApproachStatus, ApproachReason, bool]
SampleFactory = Callable[[], tuple[ApproachSample, ...]]


@dataclass(frozen=True, slots=True)
class ApproachScenarioDefinition:
    name: str
    description: str
    expected_final: ExpectedFinal
    expected_stop_requests: int
    sample_factory: SampleFactory


@dataclass(frozen=True, slots=True)
class ApproachEvaluation:
    snapshots: tuple[ApproachSnapshot, ...]
    adapter_request_count: int


class ApproachScenarioTraceSource:
    def __init__(self, definition: ApproachScenarioDefinition) -> None:
        self.definition = definition
        self._samples = definition.sample_factory()
        first = self._samples[0]
        self._metadata = ApproachRunMetadata(
            run_id=first.run_id,
            data_origin=first.data_origin,
            source_id=first.source_id,
            transport_kind=TransportKind.BUILTIN_SCENARIO,
        )

    @property
    def metadata(self) -> ApproachRunMetadata:
        return self._metadata

    def __iter__(self) -> Iterator[ApproachSample]:
        return iter(self._samples)


def _marker(
    camera: CameraId,
    seq: int,
    capture_t_s: float,
    ready: bool,
    tracking: TrackingState = TrackingState.VISIBLE,
) -> MarkerObservation:
    side = "left" if camera is CameraId.LEFT_WRIST else "right"
    visible = tracking is TrackingState.VISIBLE
    return MarkerObservation(
        schema_version="0.1",
        camera_id=camera,
        frame_id=f"{side}-{seq}",
        seq=seq,
        capture_t_s=capture_t_s,
        target_id=f"box-{side}-grasp-target",
        reference_id=f"{side}-reference-v1",
        tracking_state=tracking,
        center_error_uv=((0.01, -0.01) if ready else (0.20, 0.0)) if visible else None,
        scale_error=0.02 if visible else None,
        rotation_error_rad=0.03 if visible else None,
        perspective_error=0.02 if visible else None,
        quality_flags=(),
    )


def _sample(
    name: str,
    seq: int,
    t_s: float,
    *,
    ready: bool = True,
    vla_status: VlaStatus = VlaStatus.RUNNING,
    left_tracking: TrackingState = TrackingState.VISIBLE,
    left_age_s: float = 0.0,
    right_age_s: float = 0.0,
    torso_age_s: float = 0.0,
    box_visible: bool = True,
    box_displaced: bool = False,
    scene_occluded: bool = False,
) -> ApproachSample:
    return ApproachSample(
        schema_version="0.1",
        run_id=f"{name}-001",
        data_origin="SYNTHETIC",
        source_id=f"built-in:{name}",
        seq=seq,
        t_s=t_s,
        active_skill=ApproachActiveSkill.VLA_APPROACH,
        left=_marker(
            CameraId.LEFT_WRIST,
            seq,
            t_s - left_age_s,
            ready,
            left_tracking,
        ),
        right=_marker(
            CameraId.RIGHT_WRIST,
            seq,
            t_s - right_age_s,
            ready,
        ),
        torso=TorsoSceneObservation(
            schema_version="0.1",
            frame_id=f"torso-{seq}",
            seq=seq,
            capture_t_s=t_s - torso_age_s,
            box_visible=box_visible,
            box_displaced_before_grasp=box_displaced,
            scene_occluded=scene_occluded,
            quality_flags=(),
        ),
        vla_status=vla_status,
    )


def _success_samples(name: str = "approach_success") -> tuple[ApproachSample, ...]:
    return (
        _sample(name, 0, 0.0),
        _sample(name, 1, 0.4),
        _sample(name, 2, 0.5, vla_status=VlaStatus.STOP_REQUESTED),
        _sample(name, 3, 0.6, vla_status=VlaStatus.STOPPED),
        _sample(name, 4, 0.9, vla_status=VlaStatus.STOPPED),
    )


def _left_marker_loss_samples() -> tuple[ApproachSample, ...]:
    return (
        _sample(
            "left_marker_loss",
            0,
            0.0,
            left_tracking=TrackingState.LOST,
        ),
    )


def _stale_right_samples() -> tuple[ApproachSample, ...]:
    return (_sample("stale_right", 0, 0.3, right_age_s=0.21),)


def _camera_skew_samples() -> tuple[ApproachSample, ...]:
    return (_sample("camera_skew", 0, 0.3, right_age_s=0.06),)


def _box_displaced_samples() -> tuple[ApproachSample, ...]:
    return (_sample("box_displaced", 0, 0.0, ready=False, box_displaced=True),)


def _stop_timeout_samples() -> tuple[ApproachSample, ...]:
    name = "vla_stop_timeout"
    return (
        _sample(name, 0, 0.0),
        _sample(name, 1, 0.4),
        _sample(name, 2, 0.5, vla_status=VlaStatus.STOP_REQUESTED),
        _sample(name, 3, 2.4, vla_status=VlaStatus.STOP_REQUESTED),
    )


def _stop_failure_samples() -> tuple[ApproachSample, ...]:
    name = "vla_stop_failure"
    return (
        _sample(name, 0, 0.0),
        _sample(name, 1, 0.4),
        _sample(name, 2, 0.5, vla_status=VlaStatus.STOP_FAILED),
    )


def _pose_lost_samples() -> tuple[ApproachSample, ...]:
    name = "pose_lost_after_stop"
    return (
        _sample(name, 0, 0.0),
        _sample(name, 1, 0.4),
        _sample(name, 2, 0.5, vla_status=VlaStatus.STOP_REQUESTED),
        _sample(name, 3, 0.6, vla_status=VlaStatus.STOPPED),
        _sample(name, 4, 0.7, ready=False, vla_status=VlaStatus.STOPPED),
    )


def _dwell_boundary_samples() -> tuple[ApproachSample, ...]:
    name = "dwell_boundaries"
    return (
        _sample(name, 0, 0.0),
        _sample(name, 1, 0.399),
        _sample(name, 2, 0.4),
        _sample(name, 3, 0.5, vla_status=VlaStatus.STOP_REQUESTED),
        _sample(name, 4, 0.6, vla_status=VlaStatus.STOPPED),
        _sample(name, 5, 0.899, vla_status=VlaStatus.STOPPED),
        _sample(name, 6, 0.9, vla_status=VlaStatus.STOPPED),
    )


def _idempotency_samples() -> tuple[ApproachSample, ...]:
    name = "stop_idempotency"
    return (
        _sample(name, 0, 0.0),
        _sample(name, 1, 0.4),
        _sample(name, 2, 0.41, vla_status=VlaStatus.STOP_REQUESTED),
        _sample(name, 3, 0.5, vla_status=VlaStatus.STOP_REQUESTED),
        _sample(name, 4, 0.55, vla_status=VlaStatus.STOP_REQUESTED),
        _sample(name, 5, 0.6, vla_status=VlaStatus.STOPPED),
        _sample(name, 6, 0.9, vla_status=VlaStatus.STOPPED),
    )


_READY_STABLE = (
    ApproachPhase.READY_STABLE,
    ApproachStatus.SUCCEEDED,
    ApproachReason.READY_STABLE,
    True,
)

_DEFINITIONS = {
    "approach_success": ApproachScenarioDefinition(
        "approach_success",
        "Bilateral ready, one simulated stop, and stable settle",
        _READY_STABLE,
        1,
        _success_samples,
    ),
    "left_marker_loss": ApproachScenarioDefinition(
        "left_marker_loss",
        "Left wrist marker is unavailable",
        (ApproachPhase.UNKNOWN, ApproachStatus.UNKNOWN, ApproachReason.MARKER_NOT_VISIBLE, False),
        0,
        _left_marker_loss_samples,
    ),
    "stale_right": ApproachScenarioDefinition(
        "stale_right",
        "Right wrist observation exceeds freshness limit",
        (ApproachPhase.UNKNOWN, ApproachStatus.UNKNOWN, ApproachReason.STALE, False),
        0,
        _stale_right_samples,
    ),
    "camera_skew": ApproachScenarioDefinition(
        "camera_skew",
        "Camera timestamp skew exceeds synchronization limit",
        (ApproachPhase.UNKNOWN, ApproachStatus.UNKNOWN, ApproachReason.OBSERVATION_UNSYNCED, False),
        0,
        _camera_skew_samples,
    ),
    "box_displaced": ApproachScenarioDefinition(
        "box_displaced",
        "Torso observation reports premature box displacement",
        (ApproachPhase.REAPPROACH_REQUIRED, ApproachStatus.FAILED, ApproachReason.BOX_DISPLACED, False),
        0,
        _box_displaced_samples,
    ),
    "vla_stop_timeout": ApproachScenarioDefinition(
        "vla_stop_timeout",
        "Simulated VLA does not stop before its deadline",
        (ApproachPhase.VLA_STOPPING, ApproachStatus.FAILED, ApproachReason.VLA_STOP_TIMEOUT, False),
        1,
        _stop_timeout_samples,
    ),
    "vla_stop_failure": ApproachScenarioDefinition(
        "vla_stop_failure",
        "Simulated VLA reports stop failure",
        (ApproachPhase.VLA_STOPPING, ApproachStatus.FAILED, ApproachReason.VLA_STOP_FAILED, False),
        1,
        _stop_failure_samples,
    ),
    "pose_lost_after_stop": ApproachScenarioDefinition(
        "pose_lost_after_stop",
        "Reference-view readiness is lost after stop acknowledgement",
        (ApproachPhase.REAPPROACH_REQUIRED, ApproachStatus.FAILED, ApproachReason.POSE_LOST_AFTER_STOP, False),
        1,
        _pose_lost_samples,
    ),
    "dwell_boundaries": ApproachScenarioDefinition(
        "dwell_boundaries",
        "Samples immediately before and at both inclusive dwell limits",
        _READY_STABLE,
        1,
        _dwell_boundary_samples,
    ),
    "stop_idempotency": ApproachScenarioDefinition(
        "stop_idempotency",
        "Repeated stopping samples retain one stop ticket",
        _READY_STABLE,
        1,
        _idempotency_samples,
    ),
}

APPROACH_SCENARIO_NAMES = tuple(_DEFINITIONS)


def get_approach_scenario_definition(name: str) -> ApproachScenarioDefinition:
    try:
        return _DEFINITIONS[name]
    except KeyError:
        raise ValueError(f"unknown approach scenario: {name}") from None


def make_approach_scenario_source(name: str) -> ApproachScenarioTraceSource:
    return ApproachScenarioTraceSource(get_approach_scenario_definition(name))


def evaluate_approach_run(
    run: ApproachRun,
    config: ApproachConfig = APPROACH_DEMO_CONFIG,
) -> ApproachEvaluation:
    adapter = SimulatedVlaAdapter(
        tuple((sample.t_s, sample.vla_status) for sample in run.samples)
    )
    coordinator = ApproachCoordinator(adapter, config)
    snapshots = tuple(coordinator.process(sample) for sample in run.samples)
    return ApproachEvaluation(
        snapshots=snapshots,
        adapter_request_count=adapter.request_count,
    )
