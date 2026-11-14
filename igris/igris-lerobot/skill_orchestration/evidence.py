"""Scoped contact and workspace evidence; no hardware or perception-model I/O.

Visual predicates are measurements supplied by a tracker, reviewed replay, or a
declared simulator fixture. This module never invents them from missing video
annotations. Tactile values keep their calibrated sensor units, not Newtons.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .contracts import Custody, Evidence, Scope, SemanticState, Verdict


@dataclass(frozen=True)
class TactileReading:
    """One native-shaped tactile sample at its acquisition timestamp."""

    timestamp: float
    values: np.ndarray


@dataclass(frozen=True)
class TactileCalibration:
    """Per-channel empty baseline, robust noise, and contact thresholds."""

    baseline: np.ndarray
    noise: np.ndarray
    threshold: np.ndarray
    min_active_fraction: float
    valid_range: tuple[float, float] | None = None

    @classmethod
    def fit(cls, no_contact_frames, *, contact_delta=0.05, min_active_fraction=0.1,
            noise_sigma=6.0, valid_range=None):
        """Calibrate from explicitly known empty samples, never auto-zero a grasp.

        ``contact_delta`` is in the raw sensor's units. Defaults are synthetic
        fixture settings; real sensors require their own empty/contact captures.
        ``valid_range`` optionally excludes values outside the sensor's range.
        """
        samples = np.asarray(no_contact_frames, dtype=float)
        if samples.ndim < 2 or samples.shape[0] < 10 or samples[0].size < 1 or not np.isfinite(samples).all():
            raise ValueError("Need at least ten finite known-no-contact samples with a nonempty sensor shape")
        if not math.isfinite(contact_delta) or contact_delta <= 0:
            raise ValueError("contact_delta must be positive in the sensor's calibrated units")
        if not math.isfinite(min_active_fraction) or not 0 < min_active_fraction <= 1:
            raise ValueError("min_active_fraction must be in (0,1]")
        if not math.isfinite(noise_sigma) or noise_sigma <= 0:
            raise ValueError("noise_sigma must be finite and positive")
        if valid_range is not None:
            if (len(valid_range) != 2 or not np.isfinite(valid_range).all()
                    or valid_range[0] >= valid_range[1]
                    or np.any(samples < valid_range[0]) or np.any(samples > valid_range[1])):
                raise ValueError("Calibration samples must fit a finite increasing valid_range")
            valid_range = tuple(valid_range)
        baseline = np.median(samples, axis=0)
        noise = 1.4826 * np.median(np.abs(samples - baseline), axis=0)
        return cls(baseline, noise, np.maximum(contact_delta, noise_sigma * noise), min_active_fraction, valid_range)

    def classify(self, reading, now, max_age):
        """Classify contact, no contact, or an invalid/ambiguous observation."""
        if not isinstance(reading, TactileReading):
            return Verdict.UNKNOWN
        try:
            values = np.asarray(reading.values, dtype=float)
        except (TypeError, ValueError):
            return Verdict.UNKNOWN
        if (not math.isfinite(reading.timestamp) or not 0 <= now - reading.timestamp <= max_age
                or values.shape != self.baseline.shape or not np.isfinite(values).all()):
            return Verdict.UNKNOWN
        if self.valid_range is not None and (np.any(values < self.valid_range[0])
                                             or np.any(values > self.valid_range[1])):
            return Verdict.UNKNOWN
        delta = values - self.baseline
        high_fraction = float(np.mean(delta > self.threshold))
        low_fraction = float(np.mean(delta > self.threshold * 0.5))
        if high_fraction >= self.min_active_fraction:
            return Verdict.CONFIRMED
        if low_fraction <= self.min_active_fraction * 0.5:
            return Verdict.REJECTED
        return Verdict.UNKNOWN


@dataclass(frozen=True)
class SceneSignals:
    """Geometric/visibility measurements, with ``None`` for unmeasured facts.

    A tracker must bind the object and slot IDs to the selected target. Region
    tests refer to configured trained pick and place ROIs. ``comoving`` measures
    object motion relative to both hands; ``supported`` means support at the
    selected destination, not a low hand-contact value. ``visible_object`` means
    the object/hand workspace is observable, including visible empty hands.
    Occlusion must set the corresponding visibility flag false. These signals
    are not a detector and are not automatically available from an RGB frame.
    """

    timestamp: float
    object_id: str | None = None
    slot_id: str | None = None
    visible_source: bool = False
    visible_space: bool = False
    visible_object: bool = False
    source_present: bool | None = None
    source_in_region: bool | None = None
    slot_free: bool | None = None
    slot_in_region: bool | None = None
    between_hands: bool | None = None
    comoving: bool | None = None
    supported: bool | None = None
    hands_separated: bool | None = None
    hands_empty: bool | None = None

    def __post_init__(self):
        """Normalize measured NumPy booleans without accepting truthy strings."""
        for name, value in vars(self).items():
            if name in ("timestamp", "object_id", "slot_id"):
                continue
            if value is None and not name.startswith("visible_"):
                continue
            if not isinstance(value, (bool, np.bool_)):
                raise ValueError(f"{name} must be a measured boolean or None; visibility must be boolean")
            object.__setattr__(self, name, bool(value))


@dataclass(frozen=True)
class EvidenceConfig:
    """Time bounds in seconds, selected for the actual sampling pipeline."""

    dwell_s: float = 0.2
    evidence_ttl_s: float = 0.25
    max_tactile_age_s: float = 0.2
    max_scene_age_s: float = 0.25
    max_gap_s: float = 0.25

    def __post_init__(self):
        """Reject time bounds that cannot establish freshness or persistence."""
        for name, value in vars(self).items():
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")


def _conjunction(*predicates):
    if any(value is False for value in predicates):
        return Verdict.REJECTED
    if all(value is True for value in predicates):
        return Verdict.CONFIRMED
    return Verdict.UNKNOWN


def _bool(verdict):
    return True if verdict == Verdict.CONFIRMED else False if verdict == Verdict.REJECTED else None


class EvidenceObserver:
    """Fuse fresh measurements into cycle/object/slot scoped skill evidence."""

    KINDS = ("source", "space", "grasp", "release", "held", "empty")

    def __init__(self, left_calibration=None, right_calibration=None, config=None):
        """Start without custody; absent calibration leaves contact unknown."""
        self.left_calibration = left_calibration
        self.right_calibration = right_calibration
        self.config = EvidenceConfig() if config is None else config
        self.scope = None
        self.scope_started_at = None
        self.previous_time = None
        self.pending = {}
        self.held_once = False
        self.released = False

    def reset(self):
        """Discard the previous target, custody history, and pending dwells."""
        self.scope = None
        self.scope_started_at = None
        self.previous_time = None
        self.pending.clear()
        self.held_once = self.released = False

    def _unknown(self, now, scope, reason):
        return SemanticState({kind: Evidence(kind, Verdict.UNKNOWN, now, now + self.config.evidence_ttl_s, scope, reason)
                              for kind in self.KINDS}, Custody.UNKNOWN)

    def _dwell(self, kind, verdict, observed_at):
        if verdict == Verdict.UNKNOWN:
            self.pending.pop(kind, None)
            return Verdict.UNKNOWN
        previous = self.pending.get(kind)
        if (previous is None or previous[0] != verdict or observed_at < previous[2]
                or observed_at - previous[2] > self.config.max_gap_s):
            self.pending[kind] = (verdict, observed_at, observed_at)
            return Verdict.UNKNOWN
        self.pending[kind] = (verdict, previous[1], observed_at)
        return verdict if observed_at - previous[1] >= self.config.dwell_s - 1e-9 else Verdict.UNKNOWN

    def update(self, now, scope, left_raw, right_raw, scene):
        """Observe one causal frame; repeated acquisition stamps cannot accrue dwell."""
        if not math.isfinite(now) or not isinstance(scope, Scope):
            raise ValueError("Finite monotonic time and Scope required")
        same_task = (self.scope is not None and self.scope.cycle == scope.cycle
                     and self.scope.object_id == scope.object_id and self.scope.slot_id == scope.slot_id)
        if not same_task:
            self.pending.clear()
            self.held_once = self.released = False
        elif self.scope.instance != scope.instance:
            self.pending.clear()
        if self.scope != scope:
            self.scope_started_at = now
        self.scope = scope
        if self.previous_time is not None and not 0 < now - self.previous_time <= self.config.max_gap_s:
            self.pending.clear()
            self.held_once = self.released = False
            self.previous_time = now
            return self._unknown(now, scope, "observation gap or nonmonotonic timestamp")
        self.previous_time = now
        left = self.left_calibration.classify(left_raw, now, self.config.max_tactile_age_s) if self.left_calibration else Verdict.UNKNOWN
        right = self.right_calibration.classify(right_raw, now, self.config.max_tactile_age_s) if self.right_calibration else Verdict.UNKNOWN
        if isinstance(left_raw, TactileReading) and left_raw.timestamp < self.scope_started_at:
            left = Verdict.UNKNOWN
        if isinstance(right_raw, TactileReading) and right_raw.timestamp < self.scope_started_at:
            right = Verdict.UNKNOWN
        both_on = _conjunction(_bool(left), _bool(right))
        both_off = _conjunction(None if left == Verdict.UNKNOWN else left == Verdict.REJECTED,
                                None if right == Verdict.UNKNOWN else right == Verdict.REJECTED)
        valid_scene = (isinstance(scene, SceneSignals) and math.isfinite(scene.timestamp)
                       and self.scope_started_at <= scene.timestamp
                       and 0 <= now - scene.timestamp <= self.config.max_scene_age_s)
        raw = dict.fromkeys(self.KINDS, Verdict.UNKNOWN)
        reasons = dict.fromkeys(self.KINDS, "missing, stale, or occluded evidence")
        observed = dict.fromkeys(self.KINDS, now)
        expires = dict.fromkeys(self.KINDS, now + self.config.evidence_ttl_s)
        if valid_scene:
            for kind in ("source", "space"):
                observed[kind] = scene.timestamp
                expires[kind] = scene.timestamp + min(self.config.evidence_ttl_s, self.config.max_scene_age_s)
            matching_object = scope.object_id is not None and scene.object_id == scope.object_id
            matching_slot = scope.slot_id is not None and scene.slot_id == scope.slot_id
            if scene.visible_source and matching_object:
                raw["source"] = _conjunction(scene.source_present, scene.source_in_region)
                reasons["source"] = "visible source occupancy and trained-region check"
            if scene.visible_space and matching_slot:
                raw["space"] = _conjunction(scene.slot_free, scene.slot_in_region)
                reasons["space"] = "visible destination occupancy and trained-region check"
            valid_contact = left != Verdict.UNKNOWN and right != Verdict.UNKNOWN
            if valid_contact:
                earliest = min(scene.timestamp, left_raw.timestamp, right_raw.timestamp)
                expiration = min(earliest + self.config.evidence_ttl_s,
                                 scene.timestamp + self.config.max_scene_age_s,
                                 left_raw.timestamp + self.config.max_tactile_age_s,
                                 right_raw.timestamp + self.config.max_tactile_age_s)
                for kind in ("held", "grasp", "release", "empty"):
                    observed[kind], expires[kind] = earliest, expiration
            if valid_contact and scene.visible_object and matching_object:
                raw["held"] = _conjunction(_bool(both_on), scene.between_hands, scene.comoving)
                raw["grasp"] = raw["held"] if not self.released else Verdict.REJECTED
                reasons["held"] = reasons["grasp"] = "bilateral contact, same object between hands, and co-motion"
                raw["empty"] = _conjunction(_bool(both_off), scene.hands_empty)
                reasons["empty"] = "both contacts off and visually empty hands"
                if self.held_once:
                    raw["release"] = _conjunction(_bool(both_off), scene.supported, scene.hands_separated,
                                                  scene.slot_in_region, True if matching_slot else None)
                    reasons["release"] = "previous custody, contact off, target support, and hand separation"
                else:
                    reasons["release"] = "no confirmed custody for this cycle and object"
            elif valid_contact and scene.visible_object and scene.hands_empty is True:
                # Empty hands can be observed when the tracked object is not yet acquired.
                raw["empty"] = _conjunction(_bool(both_off), scene.hands_empty)
                reasons["empty"] = "both contacts off and visually empty hands"
        confirmed = {kind: self._dwell(kind, value, observed[kind]) for kind, value in raw.items()}
        if confirmed["held"] == Verdict.CONFIRMED:
            self.held_once = True
        if confirmed["release"] == Verdict.CONFIRMED:
            self.released = True
        if confirmed["held"] == Verdict.CONFIRMED and confirmed["empty"] == Verdict.CONFIRMED:
            confirmed["held"] = confirmed["empty"] = Verdict.UNKNOWN
        custody = (Custody.HELD if confirmed["held"] == Verdict.CONFIRMED else
                   Custody.EMPTY if confirmed["empty"] == Verdict.CONFIRMED else Custody.UNKNOWN)
        evidence = {kind: Evidence(kind, value, observed[kind], expires[kind], scope, reasons[kind])
                    for kind, value in confirmed.items()}
        return SemanticState(evidence, custody)
