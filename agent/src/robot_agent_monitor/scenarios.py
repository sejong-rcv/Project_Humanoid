"""Deterministic synthetic scenarios used by the C-lite monitor."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass

from .contracts import (
    ActiveSkill,
    MonitorStatus,
    Phase,
    ReasonCode,
    Signals,
    TraceRunMetadata,
    TraceSample,
    TransportKind,
)

ExpectedFinal = tuple[Phase, MonitorStatus, ReasonCode, bool]
SampleFactory = Callable[[], tuple[TraceSample, ...]]


@dataclass(frozen=True, slots=True)
class ScenarioDefinition:
    name: str
    description: str
    expected_final: ExpectedFinal
    sample_factory: SampleFactory


class ScenarioTraceSource:
    def __init__(self, definition: ScenarioDefinition) -> None:
        self.definition = definition
        self._samples = definition.sample_factory()
        first = self._samples[0]
        self._metadata = TraceRunMetadata(
            run_id=first.run_id,
            data_origin=first.data_origin,
            source_id=first.source_id,
            transport_kind=TransportKind.BUILTIN_SCENARIO,
        )

    @property
    def metadata(self) -> TraceRunMetadata:
        return self._metadata

    def __iter__(self) -> Iterator[TraceSample]:
        return iter(self._samples)


def _sample(
    *,
    run_id: str,
    source_id: str,
    seq: int,
    t_s: float,
    active_skill: ActiveSkill,
    sensor_age_s: float,
    object_visible: bool | None = None,
    lift_delta_m: float | None = None,
    vertical_speed_mps: float | None = None,
    support_contact: bool | None = None,
    bilateral_grasp_confirmed: bool | None = None,
    grasp_released: bool | None = None,
    slip_detected: bool | None = None,
) -> TraceSample:
    return TraceSample(
        schema_version="0.1",
        run_id=run_id,
        data_origin="SYNTHETIC",
        source_id=source_id,
        seq=seq,
        t_s=t_s,
        active_skill=active_skill,
        signals=Signals(
            sensor_age_s=sensor_age_s,
            object_visible=object_visible,
            lift_delta_m=lift_delta_m,
            vertical_speed_mps=vertical_speed_mps,
            support_contact=support_contact,
            bilateral_grasp_confirmed=bilateral_grasp_confirmed,
            grasp_released=grasp_released,
            slip_detected=slip_detected,
        ),
    )


def _observe_and_grasp(run_id: str, source_id: str) -> list[TraceSample]:
    return [
        _sample(
            run_id=run_id,
            source_id=source_id,
            seq=0,
            t_s=0.0,
            active_skill=ActiveSkill.OBSERVE_OBJECT,
            sensor_age_s=0.01,
            object_visible=True,
        ),
        _sample(
            run_id=run_id,
            source_id=source_id,
            seq=1,
            t_s=1.0,
            active_skill=ActiveSkill.GRASP_OBJECT,
            sensor_age_s=0.01,
            bilateral_grasp_confirmed=True,
        ),
    ]


def _success_samples() -> tuple[TraceSample, ...]:
    run_id, source_id = "success-001", "built-in:success"
    samples = _observe_and_grasp(run_id, source_id)
    samples.extend(
        [
            _sample(run_id=run_id, source_id=source_id, seq=2, t_s=2.0,
                    active_skill=ActiveSkill.LIFT_AND_HOLD, sensor_age_s=0.01,
                    lift_delta_m=0.0, vertical_speed_mps=0.0,
                    bilateral_grasp_confirmed=True, slip_detected=False),
            _sample(run_id=run_id, source_id=source_id, seq=3, t_s=3.0,
                    active_skill=ActiveSkill.LIFT_AND_HOLD, sensor_age_s=0.01,
                    lift_delta_m=0.05, vertical_speed_mps=0.05,
                    bilateral_grasp_confirmed=True, slip_detected=False),
            _sample(run_id=run_id, source_id=source_id, seq=4, t_s=4.0,
                    active_skill=ActiveSkill.LIFT_AND_HOLD, sensor_age_s=0.01,
                    lift_delta_m=0.10, vertical_speed_mps=0.0,
                    bilateral_grasp_confirmed=True, slip_detected=False),
            _sample(run_id=run_id, source_id=source_id, seq=5, t_s=14.0,
                    active_skill=ActiveSkill.LIFT_AND_HOLD, sensor_age_s=0.01,
                    lift_delta_m=0.10, vertical_speed_mps=0.0,
                    bilateral_grasp_confirmed=True, slip_detected=False),
            _sample(run_id=run_id, source_id=source_id, seq=6, t_s=15.0,
                    active_skill=ActiveSkill.SETDOWN_OBJECT, sensor_age_s=0.01,
                    lift_delta_m=0.0, vertical_speed_mps=0.0,
                    support_contact=True, grasp_released=True, slip_detected=False),
            _sample(run_id=run_id, source_id=source_id, seq=7, t_s=16.0,
                    active_skill=ActiveSkill.SETDOWN_OBJECT, sensor_age_s=0.01,
                    lift_delta_m=0.0, vertical_speed_mps=0.0,
                    support_contact=True, grasp_released=True, slip_detected=False),
        ]
    )
    return tuple(samples)


def _lift_stall_samples() -> tuple[TraceSample, ...]:
    run_id, source_id = "lift-stall-001", "built-in:lift_stall"
    samples = _observe_and_grasp(run_id, source_id)
    samples.extend(
        [
            _sample(run_id=run_id, source_id=source_id, seq=2, t_s=2.0,
                    active_skill=ActiveSkill.LIFT_AND_HOLD, sensor_age_s=0.01,
                    lift_delta_m=0.0, vertical_speed_mps=0.0,
                    bilateral_grasp_confirmed=True, slip_detected=False),
            _sample(run_id=run_id, source_id=source_id, seq=3, t_s=4.0,
                    active_skill=ActiveSkill.LIFT_AND_HOLD, sensor_age_s=0.01,
                    lift_delta_m=0.004, vertical_speed_mps=0.0,
                    bilateral_grasp_confirmed=True, slip_detected=False),
        ]
    )
    return tuple(samples)


def _slip_samples() -> tuple[TraceSample, ...]:
    run_id, source_id = "slip-001", "built-in:slip"
    samples = _observe_and_grasp(run_id, source_id)
    samples.extend(
        [
            _sample(run_id=run_id, source_id=source_id, seq=2, t_s=2.0,
                    active_skill=ActiveSkill.LIFT_AND_HOLD, sensor_age_s=0.01,
                    lift_delta_m=0.0, vertical_speed_mps=0.0,
                    bilateral_grasp_confirmed=True, slip_detected=False),
            _sample(run_id=run_id, source_id=source_id, seq=3, t_s=3.0,
                    active_skill=ActiveSkill.LIFT_AND_HOLD, sensor_age_s=0.01,
                    lift_delta_m=0.05, vertical_speed_mps=0.02,
                    bilateral_grasp_confirmed=True, slip_detected=True),
        ]
    )
    return tuple(samples)


def _sensor_stale_samples() -> tuple[TraceSample, ...]:
    run_id, source_id = "sensor-stale-001", "built-in:sensor_stale"
    samples = _observe_and_grasp(run_id, source_id)
    samples.append(
        _sample(run_id=run_id, source_id=source_id, seq=2, t_s=2.0,
                active_skill=ActiveSkill.LIFT_AND_HOLD, sensor_age_s=0.60,
                lift_delta_m=0.02, vertical_speed_mps=0.02,
                bilateral_grasp_confirmed=True, slip_detected=False)
    )
    return tuple(samples)


_DEFINITIONS = {
    "success": ScenarioDefinition(
        "success", "10 cm lift, 10 s hold, and stable setdown",
        (Phase.DONE, MonitorStatus.DONE, ReasonCode.TASK_COMPLETED, False),
        _success_samples,
    ),
    "lift_stall": ScenarioDefinition(
        "lift_stall", "Lift progress remains below the demo threshold",
        (Phase.LIFT, MonitorStatus.STALLED, ReasonCode.LIFT_STALLED, False),
        _lift_stall_samples,
    ),
    "slip": ScenarioDefinition(
        "slip", "Fresh upstream signal reports slip while lifting",
        (Phase.LIFT, MonitorStatus.FAILED, ReasonCode.SLIP_DETECTED, False),
        _slip_samples,
    ),
    "sensor_stale": ScenarioDefinition(
        "sensor_stale", "Sensor age exceeds the demo freshness threshold",
        (Phase.UNKNOWN, MonitorStatus.UNKNOWN, ReasonCode.SENSOR_STALE, True),
        _sensor_stale_samples,
    ),
}

SCENARIO_NAMES = tuple(_DEFINITIONS)


def get_scenario_definition(name: str) -> ScenarioDefinition:
    try:
        return _DEFINITIONS[name]
    except KeyError:
        raise ValueError(f"unknown scenario: {name}") from None


def make_scenario_source(name: str) -> ScenarioTraceSource:
    return ScenarioTraceSource(get_scenario_definition(name))
