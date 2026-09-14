"""Deterministic stateful rules for the C-lite task monitor."""

from __future__ import annotations

from collections import deque
from dataclasses import replace

from .config import DEMO_CONFIG, MonitorConfig
from .contracts import (
    ActiveSkill,
    EvidenceItem,
    MonitorSnapshot,
    MonitorStatus,
    Phase,
    ReasonCode,
    TraceRun,
    TraceSample,
)

_REQUIRED_BY_SKILL = {
    ActiveSkill.NONE: (),
    ActiveSkill.OBSERVE_OBJECT: ("object_visible",),
    ActiveSkill.GRASP_OBJECT: ("bilateral_grasp_confirmed",),
    ActiveSkill.LIFT_AND_HOLD: (
        "lift_delta_m",
        "vertical_speed_mps",
        "bilateral_grasp_confirmed",
        "slip_detected",
    ),
    ActiveSkill.SETDOWN_OBJECT: (
        "lift_delta_m",
        "vertical_speed_mps",
        "support_contact",
        "grasp_released",
        "slip_detected",
    ),
}


class RuleBasedMonitor:
    def __init__(self, config: MonitorConfig = DEMO_CONFIG) -> None:
        self.config = config
        self._last_skill = ActiveSkill.NONE
        self._lift_history: deque[tuple[float, float]] = deque()
        self._hold_started_at: float | None = None
        self._hold_complete = False
        self._setdown_started_at: float | None = None
        self._terminal: MonitorSnapshot | None = None

    def evaluate(self, sample: TraceSample) -> MonitorSnapshot:
        if self._terminal is not None:
            return replace(
                self._terminal,
                run_id=sample.run_id,
                seq=sample.seq,
                t_s=sample.t_s,
            )

        self._handle_skill_change(sample.active_skill)

        if sample.signals.sensor_age_s is None:
            return self._missing_snapshot(sample, ("sensor_age_s",))

        if sample.signals.sensor_age_s > self.config.sensor_stale_after_s:
            findings = (
                ("SLIP_SIGNAL_PRESENT_BUT_STALE",)
                if sample.signals.slip_detected is True
                else ()
            )
            self._reset_active_timers()
            return self._snapshot(
                sample,
                phase=Phase.UNKNOWN,
                status=MonitorStatus.UNKNOWN,
                reason=ReasonCode.SENSOR_STALE,
                findings=findings,
                uncertainty_reasons=("sensor data exceeds freshness threshold",),
                evidence=(
                    EvidenceItem(
                        "sensor_stale",
                        {
                            "active_skill": sample.active_skill.value,
                            "sensor_age_s": sample.signals.sensor_age_s,
                            "stale_after_s": self.config.sensor_stale_after_s,
                            "slip_detected": sample.signals.slip_detected,
                        },
                    ),
                ),
            )

        missing = tuple(
            name
            for name in _REQUIRED_BY_SKILL[sample.active_skill]
            if getattr(sample.signals, name) is None
        )
        if missing:
            return self._missing_snapshot(sample, missing)

        phase = self._derive_phase(sample)

        if (
            sample.active_skill
            in (ActiveSkill.LIFT_AND_HOLD, ActiveSkill.SETDOWN_OBJECT)
            and sample.signals.slip_detected is True
        ):
            return self._latch(
                self._snapshot(
                    sample,
                    phase=phase,
                    status=MonitorStatus.FAILED,
                    reason=ReasonCode.SLIP_DETECTED,
                    evidence=(
                        EvidenceItem(
                            "fresh_slip",
                            {
                                "active_skill": sample.active_skill.value,
                                "slip_detected": True,
                                "sensor_age_s": sample.signals.sensor_age_s,
                                "stale_after_s": self.config.sensor_stale_after_s,
                            },
                        ),
                    ),
                )
            )

        if (
            sample.active_skill is ActiveSkill.LIFT_AND_HOLD
            and sample.signals.bilateral_grasp_confirmed is False
        ):
            return self._latch(
                self._snapshot(
                    sample,
                    phase=phase,
                    status=MonitorStatus.FAILED,
                    reason=ReasonCode.GRASP_LOST,
                    evidence=(
                        EvidenceItem(
                            "grasp_lost",
                            {
                                "active_skill": sample.active_skill.value,
                                "bilateral_grasp_confirmed": False,
                                "lift_delta_m": sample.signals.lift_delta_m,
                                "target_lift_m": self.config.target_lift_m,
                                "lift_tolerance_m": self.config.lift_tolerance_m,
                            },
                        ),
                    ),
                )
            )

        if sample.active_skill is ActiveSkill.LIFT_AND_HOLD:
            lift_delta = sample.signals.lift_delta_m
            assert lift_delta is not None
            target_reached = self._target_reached(lift_delta)
            anchor = self._stall_anchor(sample.t_s)
            self._prune_before_anchor(anchor)
            self._lift_history.append((sample.t_s, lift_delta))
            if (
                anchor is not None
                and not target_reached
                and lift_delta - anchor[1] < self.config.minimum_height_progress_m
            ):
                self._hold_started_at = None
                return self._snapshot(
                    sample,
                    phase=Phase.LIFT,
                    status=MonitorStatus.STALLED,
                    reason=ReasonCode.LIFT_STALLED,
                    evidence=(
                        EvidenceItem(
                            "lift_stalled",
                            {
                                "anchor_t_s": anchor[0],
                                "anchor_lift_delta_m": anchor[1],
                                "current_t_s": sample.t_s,
                                "current_lift_delta_m": lift_delta,
                                "height_progress_m": lift_delta - anchor[1],
                                "target_lift_m": self.config.target_lift_m,
                                "lift_tolerance_m": self.config.lift_tolerance_m,
                                "minimum_height_progress_m": self.config.minimum_height_progress_m,
                                "stall_window_s": self.config.stall_window_s,
                            },
                        ),
                    ),
                )
            self._update_hold(sample, target_reached)

        if sample.active_skill is ActiveSkill.SETDOWN_OBJECT:
            if not self._hold_complete:
                return self._latch(
                    self._snapshot(
                        sample,
                        phase=Phase.SETDOWN,
                        status=MonitorStatus.FAILED,
                        reason=ReasonCode.HOLD_NOT_COMPLETED,
                        evidence=(
                            EvidenceItem(
                                "premature_setdown",
                                {
                                    "active_skill": sample.active_skill.value,
                                    "hold_complete": False,
                                },
                            ),
                        ),
                    )
                )
            if self._update_setdown(sample):
                return self._latch(
                    self._snapshot(
                        sample,
                        phase=Phase.DONE,
                        status=MonitorStatus.DONE,
                        reason=ReasonCode.TASK_COMPLETED,
                        evidence=(
                            EvidenceItem(
                                "task_completed",
                                {
                                    "active_skill": sample.active_skill.value,
                                    "current_t_s": sample.t_s,
                                    "setdown_started_at": self._setdown_started_at,
                                    "setdown_elapsed_s": (
                                        sample.t_s - self._setdown_started_at
                                        if self._setdown_started_at is not None
                                        else None
                                    ),
                                    "setdown_stability_s": self.config.setdown_stability_s,
                                    "hold_complete": self._hold_complete,
                                    "support_contact": sample.signals.support_contact,
                                    "grasp_released": sample.signals.grasp_released,
                                    "vertical_speed_mps": sample.signals.vertical_speed_mps,
                                    "settled_vertical_speed_mps": self.config.settled_vertical_speed_mps,
                                },
                            ),
                        ),
                    )
                )

        return self._normal_snapshot(sample, phase)

    def _handle_skill_change(self, active_skill: ActiveSkill) -> None:
        if active_skill is self._last_skill:
            return
        if active_skill is ActiveSkill.LIFT_AND_HOLD:
            self._lift_history.clear()
            self._hold_started_at = None
            self._hold_complete = False
        elif self._last_skill is ActiveSkill.LIFT_AND_HOLD:
            self._lift_history.clear()
            if not self._hold_complete:
                self._hold_started_at = None
        if active_skill is not ActiveSkill.SETDOWN_OBJECT:
            self._setdown_started_at = None
        elif self._last_skill is not ActiveSkill.SETDOWN_OBJECT:
            self._setdown_started_at = None
        self._last_skill = active_skill

    def _reset_active_timers(self) -> None:
        self._lift_history.clear()
        self._hold_started_at = None
        self._setdown_started_at = None

    def _missing_snapshot(
        self, sample: TraceSample, missing: tuple[str, ...]
    ) -> MonitorSnapshot:
        self._reset_active_timers()
        return self._snapshot(
            sample,
            phase=Phase.UNKNOWN,
            status=MonitorStatus.UNKNOWN,
            reason=ReasonCode.MISSING_REQUIRED_SIGNAL,
            uncertainty_reasons=tuple(f"missing {name}" for name in missing),
            evidence=(
                EvidenceItem(
                    "missing_required_signal",
                    {
                        "active_skill": sample.active_skill.value,
                        "missing": list(missing),
                    },
                ),
            ),
        )

    def _target_reached(self, lift_delta_m: float) -> bool:
        return lift_delta_m >= self.config.target_lift_m - self.config.lift_tolerance_m

    def _derive_phase(self, sample: TraceSample) -> Phase:
        if sample.active_skill is ActiveSkill.NONE:
            return Phase.IDLE
        if sample.active_skill is ActiveSkill.OBSERVE_OBJECT:
            return Phase.OBSERVE
        if sample.active_skill is ActiveSkill.GRASP_OBJECT:
            return Phase.GRASP
        if sample.active_skill is ActiveSkill.SETDOWN_OBJECT:
            return Phase.SETDOWN
        lift_delta = sample.signals.lift_delta_m
        assert lift_delta is not None
        return Phase.HOLD if self._target_reached(lift_delta) else Phase.LIFT

    def _stall_anchor(self, current_t_s: float) -> tuple[float, float] | None:
        cutoff = current_t_s - self.config.stall_window_s
        for entry in reversed(self._lift_history):
            if entry[0] <= cutoff:
                return entry
        return None

    def _prune_before_anchor(self, anchor: tuple[float, float] | None) -> None:
        if anchor is None:
            return
        while self._lift_history and self._lift_history[0][0] < anchor[0]:
            self._lift_history.popleft()

    def _update_hold(self, sample: TraceSample, target_reached: bool) -> None:
        speed = sample.signals.vertical_speed_mps
        assert speed is not None
        condition = (
            target_reached
            and sample.signals.bilateral_grasp_confirmed is True
            and abs(speed) <= self.config.settled_vertical_speed_mps
        )
        if not condition:
            self._hold_started_at = None
            return
        if self._hold_started_at is None:
            self._hold_started_at = sample.t_s
        if sample.t_s - self._hold_started_at >= self.config.hold_duration_s:
            self._hold_complete = True

    def _update_setdown(self, sample: TraceSample) -> bool:
        speed = sample.signals.vertical_speed_mps
        assert speed is not None
        condition = (
            sample.signals.support_contact is True
            and sample.signals.grasp_released is True
            and abs(speed) <= self.config.settled_vertical_speed_mps
        )
        if not condition:
            self._setdown_started_at = None
            return False
        if self._setdown_started_at is None:
            self._setdown_started_at = sample.t_s
        return (
            sample.t_s - self._setdown_started_at
            >= self.config.setdown_stability_s
        )

    def _normal_snapshot(
        self, sample: TraceSample, phase: Phase
    ) -> MonitorSnapshot:
        values: dict[str, object] = {"active_skill": sample.active_skill.value}
        if sample.active_skill is ActiveSkill.LIFT_AND_HOLD:
            values.update(
                {
                    "lift_delta_m": sample.signals.lift_delta_m,
                    "target_height_m": self.config.target_lift_m,
                    "hold_complete": self._hold_complete,
                }
            )
        elif sample.active_skill is ActiveSkill.SETDOWN_OBJECT:
            values["hold_complete"] = self._hold_complete
        return self._snapshot(
            sample,
            phase=phase,
            status=MonitorStatus.RUNNING,
            evidence=(EvidenceItem("phase_running", values),),
        )

    def _snapshot(
        self,
        sample: TraceSample,
        *,
        phase: Phase,
        status: MonitorStatus,
        reason: ReasonCode | None = None,
        findings: tuple[str, ...] = (),
        uncertainty_reasons: tuple[str, ...] = (),
        evidence: tuple[EvidenceItem, ...] = (),
    ) -> MonitorSnapshot:
        uncertain = status is MonitorStatus.UNKNOWN
        return MonitorSnapshot(
            output_schema_version="0.1",
            monitor_kind="RULE_BASED",
            monitor_version="0.1.0",
            config_version=self.config.version,
            run_id=sample.run_id,
            seq=sample.seq,
            t_s=sample.t_s,
            phase=phase,
            status=status,
            primary_reason=reason,
            findings=findings,
            uncertain=uncertain,
            uncertainty_reasons=uncertainty_reasons,
            evidence=evidence,
        )

    def _latch(self, snapshot: MonitorSnapshot) -> MonitorSnapshot:
        self._terminal = snapshot
        return snapshot


def evaluate_run(
    run: TraceRun, config: MonitorConfig = DEMO_CONFIG
) -> tuple[MonitorSnapshot, ...]:
    monitor = RuleBasedMonitor(config)
    return tuple(monitor.evaluate(sample) for sample in run.samples)
