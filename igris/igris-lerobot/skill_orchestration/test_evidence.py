"""Evidence behavior against declared sensor-unit fixtures, never robot I/O."""
# ruff: noqa: D103

from dataclasses import replace

import numpy as np
import pytest

from .contracts import Custody, Scope, Verdict
from .evidence import EvidenceConfig, EvidenceObserver, SceneSignals, TactileCalibration, TactileReading

SCOPE = Scope(1, 1, "box-1", "slot-1")
SHAPE = (4, 8)


def calibration(shape=SHAPE, **kwargs):
    return TactileCalibration.fit(np.full((12, *shape), 10.0), contact_delta=2.0,
                                  min_active_fraction=0.25, **kwargs)


def observer(**kwargs):
    return EvidenceObserver(calibration(), calibration(), **kwargs)


def scene(now, **kwargs):
    defaults = {"object_id": "box-1", "slot_id": "slot-1", "visible_source": True,
                "visible_space": True, "visible_object": True, "source_present": True,
                "source_in_region": True, "slot_free": True, "slot_in_region": True,
                "between_hands": False, "comoving": False, "supported": False,
                "hands_separated": True, "hands_empty": True}
    return SceneSignals(now, **(defaults | kwargs))


def reading(now, on=False, shape=SHAPE):
    return TactileReading(now, np.full(shape, 13.0 if on else 10.0))


def step(subject, now, *, scope=SCOPE, left=False, right=False, **visual):
    return subject.update(now, scope, reading(now, left), reading(now, right), scene(now, **visual))


def held(subject, start=0.0, scope=SCOPE):
    for now in (start, start + 0.1, start + 0.2):
        now = round(now, 12)
        state = step(subject, now, scope=scope, left=True, right=True,
                     between_hands=True, comoving=True, hands_empty=False, hands_separated=False)
    return state


def release(subject, start=0.3, scope=SCOPE):
    for now in (start, start + 0.1, start + 0.2):
        now = round(now, 12)
        state = step(subject, now, scope=scope, supported=True, hands_separated=True)
    return state


@pytest.mark.parametrize("shape", [(7,), (8, 32), (12, 32), (2, 3, 4)])
def test_calibration_accepts_actual_sensor_shape_without_channel_assumptions(shape):
    fitted = calibration(shape)
    assert fitted.baseline.shape == shape
    assert fitted.classify(reading(1.0, shape=shape), 1.0, 0.2) == Verdict.REJECTED
    assert fitted.classify(reading(1.0, True, shape), 1.0, 0.2) == Verdict.CONFIRMED


def test_calibration_measures_noise_before_classifying_contact():
    samples = np.tile(np.array([9.0, 11.0])[:, None], (6, 8))
    fitted = TactileCalibration.fit(samples, contact_delta=0.1, min_active_fraction=0.25)
    assert np.all(fitted.noise > 1.0)
    assert fitted.classify(TactileReading(0.0, np.full(8, 11.0)), 0.0, 0.2) == Verdict.REJECTED
    assert fitted.classify(TactileReading(0.0, np.full(8, 20.0)), 0.0, 0.2) == Verdict.CONFIRMED


@pytest.mark.parametrize("bad", [np.zeros((9, 8)), np.empty((10, 0)), np.full((10, 8), np.nan)])
def test_invalid_calibration_is_rejected(bad):
    with pytest.raises(ValueError):
        TactileCalibration.fit(bad)


@pytest.mark.parametrize("bad", [None, np.zeros(SHAPE), TactileReading(0.0, np.ones(384)),
                                 TactileReading(0.0, np.full(SHAPE, np.nan)),
                                 TactileReading(0.0, "invalid"),
                                 TactileReading(1.0, np.ones(SHAPE))])
def test_missing_malformed_wrong_shape_and_future_tactile_are_unknown(bad):
    assert calibration().classify(bad, 0.0, 0.2) == Verdict.UNKNOWN


def test_calibrated_sensor_bounds_mark_saturation_unknown():
    fitted = calibration(valid_range=(0.0, 20.0))
    assert fitted.classify(TactileReading(0.0, np.full(SHAPE, 21.0)), 0.0, 0.2) == Verdict.UNKNOWN


def test_uncalibrated_contact_cannot_confirm_grasp_or_empty_hands():
    subject = EvidenceObserver()
    for now in (0.0, 0.1, 0.2):
        state = step(subject, now, left=True, right=True, between_hands=True, comoving=True)
    assert state.verdict("grasp", 0.2, SCOPE) == Verdict.UNKNOWN
    assert state.verdict("empty", 0.2, SCOPE) == Verdict.UNKNOWN
    assert state.custody == Custody.UNKNOWN


def test_grasp_needs_bilateral_contact_and_visual_comotion_dwell():
    subject = observer()
    for now in (0.0, 0.1, 0.2):
        state = step(subject, now, left=True, right=False, between_hands=True, comoving=True,
                     hands_empty=False)
    assert state.verdict("grasp", 0.2, SCOPE) == Verdict.REJECTED
    assert step(subject, 0.3, left=True, right=True, between_hands=True,
                comoving=True, hands_empty=False).verdict("grasp", 0.3, SCOPE) == Verdict.UNKNOWN
    state = held(subject, 0.4)
    assert state.verdict("grasp", 0.6, SCOPE) == Verdict.CONFIRMED
    assert state.custody == Custody.HELD


def test_contact_alone_does_not_identify_held_object():
    subject = observer()
    for now in (0.0, 0.1, 0.2):
        state = step(subject, now, left=True, right=True, comoving=None, between_hands=None)
    assert state.verdict("grasp", 0.2, SCOPE) == Verdict.UNKNOWN


def test_contact_loss_during_carry_is_not_successful_release():
    subject = observer()
    assert held(subject).custody == Custody.HELD
    for now in (0.3, 0.4, 0.5):
        state = step(subject, now, supported=False, hands_separated=False, hands_empty=None)
    assert state.verdict("held", 0.5, SCOPE) == Verdict.REJECTED
    assert state.verdict("release", 0.5, SCOPE) == Verdict.REJECTED
    assert state.custody == Custody.UNKNOWN


def test_release_needs_previous_custody_support_and_separation():
    subject = observer()
    state = release(subject, 0.0)
    assert state.verdict("release", 0.2, SCOPE) == Verdict.UNKNOWN
    held(subject, 0.3)
    state = release(subject, 0.6)
    assert state.verdict("release", 0.8, SCOPE) == Verdict.CONFIRMED
    assert state.custody == Custody.EMPTY


@pytest.mark.parametrize("missing", ["supported", "hands_separated", "slot_in_region"])
def test_release_with_missing_support_or_separation_stays_unknown(missing):
    subject = observer()
    held(subject)
    for now in (0.3, 0.4, 0.5):
        visual = {"supported": True, "hands_separated": True, "slot_in_region": True, missing: None}
        state = step(subject, now, **visual)
    assert state.verdict("release", 0.5, SCOPE) == Verdict.UNKNOWN


@pytest.mark.parametrize("scope", [Scope(2, 1, "box-1", "slot-1"), Scope(1, 1, "box-2", "slot-1"),
                                   Scope(1, 1, "box-1", "slot-2")])
def test_previous_target_or_cycle_custody_cannot_confirm_release(scope):
    subject = observer()
    held(subject)
    for now in (0.3, 0.4, 0.5):
        state = step(subject, now, scope=scope, object_id=scope.object_id, slot_id=scope.slot_id,
                     supported=True)
    assert state.verdict("release", 0.5, scope) == Verdict.UNKNOWN


def test_new_act_instance_needs_fresh_dwell_but_keeps_same_object_custody_history():
    subject = observer()
    old_state = held(subject)
    new_scope = replace(SCOPE, instance=2)
    assert old_state.verdict("held", 0.2, new_scope) == Verdict.UNKNOWN
    state = step(subject, 0.3, scope=new_scope, supported=True)
    assert state.verdict("release", 0.3, new_scope) == Verdict.UNKNOWN
    state = release(subject, 0.4, new_scope)
    assert state.verdict("release", 0.6, new_scope) == Verdict.CONFIRMED


@pytest.mark.parametrize("new_scope", [replace(SCOPE, cycle=2), replace(SCOPE, instance=2)])
def test_raw_sample_from_previous_scope_cannot_seed_new_scope_dwell(new_scope):
    subject = observer()
    held(subject)
    stale = scene(0.2, between_hands=True, comoving=True, hands_empty=False)
    state = subject.update(0.3, new_scope, reading(0.2, True), reading(0.2, True), stale)
    assert state.verdict("grasp", 0.3, new_scope) == Verdict.UNKNOWN
    state = step(subject, 0.4, scope=new_scope, left=True, right=True,
                 between_hands=True, comoving=True, hands_empty=False)
    assert state.verdict("grasp", 0.4, new_scope) == Verdict.UNKNOWN


def test_source_absence_for_another_target_does_not_reject_selected_target():
    subject = observer()
    for now in (0.0, 0.1, 0.2):
        state = step(subject, now, object_id="other-box", source_present=False)
    assert state.verdict("source", 0.2, SCOPE) == Verdict.UNKNOWN


def test_visible_absent_source_and_occupied_space_are_rejected():
    subject = observer()
    for now in (0.0, 0.1, 0.2):
        state = step(subject, now, source_present=False, slot_free=False)
    assert state.verdict("source", 0.2, SCOPE) == Verdict.REJECTED
    assert state.verdict("space", 0.2, SCOPE) == Verdict.REJECTED


@pytest.mark.parametrize("visual", [{"visible_source": False, "visible_space": False},
                                    {"source_present": None, "slot_free": None},
                                    {"object_id": "other-box", "slot_id": "other-slot"}])
def test_unknown_or_occluded_workspace_is_not_empty_or_free(visual):
    subject = observer()
    for now in (0.0, 0.1, 0.2):
        state = step(subject, now, **visual)
    assert state.verdict("source", 0.2, SCOPE) == Verdict.UNKNOWN
    assert state.verdict("space", 0.2, SCOPE) == Verdict.UNKNOWN


def test_visible_targets_outside_trained_regions_are_rejected():
    subject = observer()
    for now in (0.0, 0.1, 0.2):
        state = step(subject, now, source_in_region=False, slot_in_region=False)
    assert state.verdict("source", 0.2, SCOPE) == Verdict.REJECTED
    assert state.verdict("space", 0.2, SCOPE) == Verdict.REJECTED


def test_repeated_frame_does_not_accumulate_dwell():
    subject = observer()
    for now in (0.0, 0.1, 0.2):
        state = subject.update(now, SCOPE, reading(0.0, True), reading(0.0, True),
                               scene(0.0, between_hands=True, comoving=True, hands_empty=False))
    assert all(state.verdict(kind, 0.2, SCOPE) == Verdict.UNKNOWN for kind in subject.KINDS)


def test_repeated_frame_does_not_renew_positive_evidence_expiry():
    subject = observer()
    original = held(subject)
    refreshed = subject.update(0.3, SCOPE, reading(0.2, True), reading(0.2, True),
                               scene(0.2, between_hands=True, comoving=True, hands_empty=False))
    for kind in ("source", "space", "held", "grasp"):
        assert refreshed.evidence[kind].observed_at == original.evidence[kind].observed_at
        assert refreshed.evidence[kind].expires_at == original.evidence[kind].expires_at
        assert refreshed.verdict(kind, 0.6, SCOPE) == Verdict.UNKNOWN


@pytest.mark.parametrize("missing_side", ["left", "right", "both"])
def test_missing_contact_cannot_confirm_empty_even_with_empty_image(missing_side):
    subject = observer()
    for now in (0.0, 0.1, 0.2):
        state = subject.update(now, SCOPE, None if missing_side != "right" else reading(now),
                               None if missing_side != "left" else reading(now), scene(now))
    assert state.verdict("empty", 0.2, SCOPE) == Verdict.UNKNOWN
    assert state.custody == Custody.UNKNOWN


def test_stale_contact_does_not_invalidate_independent_fresh_workspace():
    subject = observer()
    for now in (0.0, 0.1, 0.2, 0.3):
        state = subject.update(now, SCOPE, reading(0.0, True), reading(0.0, True),
                               scene(now, between_hands=True, comoving=True, hands_empty=False))
    assert state.verdict("held", 0.3, SCOPE) == Verdict.UNKNOWN
    assert state.verdict("source", 0.3, SCOPE) == Verdict.CONFIRMED


def test_stale_scene_cannot_be_replaced_by_fresh_contact():
    subject = observer()
    for now in (0.0, 0.1, 0.2, 0.3):
        state = subject.update(now, SCOPE, reading(now, True), reading(now, True),
                               scene(0.0, between_hands=True, comoving=True, hands_empty=False))
    assert state.verdict("held", 0.3, SCOPE) == Verdict.UNKNOWN
    assert state.verdict("source", 0.3, SCOPE) == Verdict.UNKNOWN


@pytest.mark.parametrize("next_time", [0.2, 0.1, 1.0])
def test_repeated_nonmonotonic_or_gapped_clock_clears_custody(next_time):
    subject = observer()
    held(subject)
    state = step(subject, next_time, supported=True)
    assert state.custody == Custody.UNKNOWN
    state = release(subject, next_time + 0.1)
    assert state.verdict("release", next_time + 0.3, SCOPE) == Verdict.UNKNOWN


def test_expired_or_wrong_scope_evidence_is_unknown():
    state = held(observer())
    assert state.verdict("held", 0.2, SCOPE) == Verdict.CONFIRMED
    assert state.verdict("held", 0.19, SCOPE) == Verdict.UNKNOWN
    assert state.verdict("held", 1.0, SCOPE) == Verdict.UNKNOWN
    assert state.verdict("held", 0.2, replace(SCOPE, cycle=2)) == Verdict.UNKNOWN
    assert state.verdict("held", 0.2, replace(SCOPE, object_id="other")) == Verdict.UNKNOWN
    assert state.verdict("held", 0.2, replace(SCOPE, slot_id="other")) == Verdict.UNKNOWN


def test_numpy_boolean_visual_measurements_are_supported():
    subject = observer()
    for now in (0.0, 0.1, 0.2):
        state = step(subject, now, source_present=np.bool_(True), slot_free=np.bool_(False))
    assert state.verdict("source", 0.2, SCOPE) == Verdict.CONFIRMED
    assert state.verdict("space", 0.2, SCOPE) == Verdict.REJECTED


def test_invalid_visual_predicate_is_rejected_at_boundary():
    with pytest.raises(ValueError):
        scene(0.0, source_present="yes")


def test_observer_reset_discards_custody_and_dwell():
    subject = observer()
    held(subject)
    subject.reset()
    state = release(subject, 0.0)
    assert state.verdict("release", 0.2, SCOPE) == Verdict.UNKNOWN


@pytest.mark.parametrize("field", list(EvidenceConfig.__dataclass_fields__))
def test_configuration_requires_positive_finite_durations(field):
    with pytest.raises(ValueError):
        EvidenceConfig(**{field: 0.0})
