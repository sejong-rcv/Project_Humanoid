from dataclasses import replace
import json
from types import SimpleNamespace

import pytest

from igris_object_qp.walk_step_engine import DIRECTIONS, FootSample, StepConfig, StepController


def cfg(**changes):
    values = dict(
        lift_dwell_s=.04, land_dwell_s=.06, min_swing_s=.10,
        zero_dwell_s=.15, settle_dwell_s=.10, max_step_s=1.0,
        max_settle_s=.7, max_sample_age_s=.2,
    )
    values.update(changes)
    return replace(StepConfig(), **values)


def sample(at, left=0., right=0.):
    return FootSample(at, (left, right))


def ready(controller, start=-.10):
    controller.enable(start)
    for dt in (0., .05, .10, .15, .20):
        assert controller.update(sample(start + dt), start + dt) == (0., 0., 0.)
    assert controller.snapshot()["ready"]


def land_one(controller, start, foot=0):
    lifted = (.02, 0.) if foot == 0 else (0., .02)
    assert controller.update(sample(start, *lifted), start) != (0., 0., 0.)
    assert controller.update(sample(start + .05, *lifted), start + .05) != (0., 0., 0.)
    assert controller.snapshot()["state"] == "SWING"
    assert controller.update(sample(start + .16), start + .16) != (0., 0., 0.)
    assert controller.update(sample(start + .23), start + .23) == (0., 0., 0.)
    assert controller.snapshot()["state"] == "ZERO"


def settle(controller, start):
    for dt in (0., .05, .10, .15):
        controller.update(sample(start + dt), start + dt)


def test_all_direction_signs_and_request_readiness():
    expected = {
        "forward": (.25, 0., 0.), "backward": (-.25, 0., 0.),
        "left": (0., .4, 0.), "right": (0., -.4, 0.),
        "turn_left": (0., 0., .4), "turn_right": (0., 0., -.4),
    }
    assert set(DIRECTIONS) == set(expected)
    for direction, command in expected.items():
        controller = StepController(cfg())
        ready(controller)
        assert controller.request(direction, .10)
        assert controller.update(None, .11) == command


def test_n_clicks_require_n_measured_steps_separated_by_zero():
    controller = StepController(cfg())
    ready(controller)
    assert controller.request("forward", .10)
    assert controller.request("forward", .11)
    assert controller.request("forward", .12)
    assert controller.snapshot()["pending"] == 2

    land_one(controller, .20, 0)
    assert controller.snapshot()["completed"] == 1
    settle(controller, .44)
    assert controller.snapshot()["state"] == "WAIT_LIFT"
    assert controller.snapshot()["completed"] == 1

    land_one(controller, .65, 1)
    settle(controller, .89)
    assert controller.snapshot()["state"] == "WAIT_LIFT"
    land_one(controller, 1.10, 0)
    settle(controller, 1.34)
    snap = controller.snapshot()
    assert snap["state"] == "IDLE"
    assert (snap["requested"], snap["completed"], snap["cancelled"]) == (3, 3, 0)


def test_direction_lock_then_mixed_queue_after_lift_and_capacity():
    controller = StepController(cfg(max_pending=2))
    ready(controller)
    assert controller.request("left", .10)
    assert not controller.request("right", .11)
    assert controller.request("left", .12)
    controller.update(sample(.20, .02, 0.), .20)
    controller.update(sample(.25, .02, 0.), .25)
    assert controller.snapshot()["state"] == "SWING"
    assert controller.request("right", .26)
    assert not controller.request("turn_left", .27)
    assert controller.snapshot()["pending_directions"] == ["left", "right"]


def test_lift_and_landing_timeouts_fault_zero_and_cancel_queue():
    no_lift = StepController(cfg(max_step_s=.5))
    ready(no_lift)
    assert no_lift.request("forward", .10)
    assert no_lift.request("forward", .11)
    for at in (.20, .30, .40, .50, .60):
        no_lift.update(sample(at), at)
    assert no_lift.update(sample(.61), .61) == (0., 0., 0.)
    json.dumps(no_lift.snapshot())
    assert no_lift.snapshot()["state"] == "FAULT"
    assert no_lift.snapshot()["reason"] == "lift timeout"
    assert no_lift.snapshot()["cancelled"] == 2

    no_land = StepController(cfg(max_step_s=.5))
    ready(no_land)
    no_land.request("forward", .10)
    no_land.update(sample(.20, .02, 0.), .20)
    no_land.update(sample(.25, .02, 0.), .25)
    for at in (.35, .45, .55, .60):
        no_land.update(sample(at, .02, 0.), at)
    assert no_land.update(sample(.61, .02, 0.), .61) == (0., 0., 0.)
    assert no_land.snapshot()["state"] == "FAULT"
    assert no_land.snapshot()["reason"] == "landing timeout"


def test_stale_duplicate_backward_nonfinite_packets_wait_and_cancel_once():
    controller = StepController(cfg())
    ready(controller)
    controller.request("forward", .10)
    controller.update(sample(.20, .02, 0.), .20)
    controller.update(sample(.25, .02, 0.), .25)
    assert controller.snapshot()["state"] == "SWING"

    assert controller.request("right", .26)
    # Repeated, backwards, stale, and malformed packets cannot maintain the
    # fresh-foot invariant. Once the last accepted measurement expires, the
    # command is withdrawn and every outstanding request is cancelled.
    controller.update(sample(.25), .30)
    controller.update(sample(.24), .31)
    bad = SimpleNamespace(at=.32, heights_m=(float("nan"), 0.))
    controller.update(bad, .32)
    assert controller.update(None, .46) == (0., 0., 0.)
    snap = controller.snapshot()
    assert snap["state"] == "WAIT_INPUT" and snap["enabled"]
    assert "sample" in snap["reason"]
    assert (snap["completed"], snap["cancelled"], snap["pending"]) == (0, 2, 0)
    controller.update(None, .66, input_available=False, unavailable_reason="still missing")
    assert controller.snapshot()["cancelled"] == 2


@pytest.mark.parametrize("kind", ["missing", "duplicate", "backward", "stale"])
def test_each_data_loss_form_waits_enabled_after_age_bound(kind):
    controller = StepController(cfg())
    ready(controller)
    controller.request("forward", .10)
    controller.request("forward", .11)
    for now in (.15, .20, .25, .31):
        if kind == "missing":
            packet = None
        elif kind == "duplicate":
            packet = sample(.10)
        elif kind == "backward":
            packet = sample(.09)
        else:
            packet = sample(now - .25)
        command = controller.update(packet, now)
    assert command == (0., 0., 0.)
    snap = controller.snapshot()
    assert snap["state"] == "WAIT_INPUT" and snap["enabled"] and not snap["ready"]
    assert snap["cancelled"] == 2 and snap["pending"] == 0


@pytest.mark.parametrize("phase", ["WAIT_LIFT", "SWING"])
def test_transient_loss_cancels_active_and_pending_then_requires_recovery_and_new_click(phase):
    controller = StepController(cfg())
    ready(controller)
    assert controller.request("forward", .10)
    assert controller.request("forward", .11)
    if phase == "SWING":
        controller.update(sample(.20, .02, 0.), .20)
        controller.update(sample(.25, .02, 0.), .25)
    controller.update(None, .26, input_available=False,
                      unavailable_reason="LowState missing/stale/future")
    snap = controller.snapshot()
    assert snap["state"] == "WAIT_INPUT" and snap["enabled"] and not snap["ready"]
    assert snap["command"] == [0., 0., 0.] and snap["cancelled"] == 2
    assert snap["requested"] == 2 and snap["completed"] == 0
    assert not controller.request("left", .27)

    for at in (.30, .35, .40, .44):
        controller.update(sample(at), at)
    assert not controller.snapshot()["ready"]
    controller.update(sample(.46), .46)
    assert controller.snapshot()["state"] == "IDLE"
    assert controller.snapshot()["ready"]
    assert controller.snapshot()["requested"] == 2
    assert controller.request("left", .47)
    assert controller.snapshot()["command"] == [0., .4, 0.]


def test_stop_during_wait_input_is_terminal_disabled():
    controller = StepController(cfg())
    controller.enable(0.)
    assert controller.snapshot()["state"] == "WAIT_INPUT"
    controller.update(None, .1, input_available=False, unavailable_reason="heartbeat missing")
    controller.stop("manual stop", .11)
    snap = controller.snapshot()
    assert snap["state"] == "DISABLED" and not snap["enabled"]
    assert snap["command"] == [0., 0., 0.] and snap["reason"] == "manual stop"


def test_stale_latched_ready_cannot_start_command():
    controller = StepController(cfg())
    ready(controller)
    assert not controller.request("forward", .31)
    snap = controller.snapshot()
    assert snap["state"] == "WAIT_INPUT" and not snap["ready"] and snap["enabled"]
    assert snap["command"] == [0., 0., 0.] and snap["requested"] == 0


def test_invalid_before_first_valid_does_not_prime_readiness():
    controller = StepController(cfg())
    controller.enable(0.)
    bad = SimpleNamespace(at=.01, heights_m=(float("nan"), 0.))
    controller.update(None, .01)
    controller.update(bad, .02)
    controller.update(sample(-1.), .03)  # stale but finite
    assert not controller.snapshot()["ready"]
    controller.update(sample(.04), .04)
    assert not controller.snapshot()["ready"]
    controller.update(sample(.09), .09)
    controller.update(sample(.14), .14)
    controller.update(sample(.19), .19)
    assert controller.snapshot()["ready"]


def test_idle_instability_and_sample_gap_clear_or_restart_readiness():
    controller = StepController(cfg())
    ready(controller)
    controller.update(sample(.15, .02, 0.), .15)
    assert not controller.snapshot()["ready"]
    controller.update(sample(.20), .20)
    controller.update(sample(.25), .25)
    assert not controller.snapshot()["ready"]
    controller.update(sample(.30), .30)
    controller.update(sample(.31), .31)
    assert controller.snapshot()["ready"]

    controller.stop("test", .31)
    controller.enable(.32)
    controller.update(sample(.32), .32)
    controller.update(sample(.37), .37)
    controller.update(sample(.61), .61)  # inadmissible gap: no dwell bridge
    assert not controller.snapshot()["ready"]


def test_simultaneous_lift_is_not_a_step_and_stationary_is_not_completion():
    controller = StepController(cfg())
    ready(controller)
    controller.request("forward", .10)
    for at in (.20, .25, .30):
        controller.update(sample(at, .02, .02), at)
    for at in (.35, .40, .45):
        controller.update(sample(at), at)
    assert controller.snapshot()["state"] == "WAIT_LIFT"
    assert controller.snapshot()["completed"] == 0


def test_selected_foot_landing_zeros_even_as_opposite_foot_starts_lift():
    controller = StepController(cfg())
    ready(controller)
    controller.request("forward", .10)
    controller.update(sample(.20, .02, 0.), .20)
    controller.update(sample(.25, .02, 0.), .25)
    assert controller.snapshot()["active_foot"] == 0
    controller.update(sample(.36, 0., .012), .36)  # fast crossing: not landed yet
    assert controller.snapshot()["state"] == "SWING"
    command = controller.update(sample(.43, 0., .02), .43)
    assert command == (0., 0., 0.)
    assert controller.snapshot()["state"] == "ZERO"
    assert controller.snapshot()["completed"] == 1


def test_zero_on_lift_is_immediate_and_waits_for_same_foot_landing_and_settle():
    controller = StepController(cfg(zero_on_lift=True))
    ready(controller)
    assert controller.request("forward", .10)
    assert controller.request("forward", .11)

    assert controller.update(sample(.20, .02, 0.), .20) == (.25, 0., 0.)
    command = controller.update(sample(.25, .02, 0.), .25)
    snap = controller.snapshot()
    assert command == (0., 0., 0.)
    assert snap["state"] == "SWING" and snap["active_foot"] == 0
    assert (snap["completed"], snap["pending"]) == (0, 1)

    # The opposite foot remaining down cannot complete the selected-foot step.
    for at in (.36, .43):
        assert controller.update(sample(at, .02, 0.), at) == (0., 0., 0.)
        assert controller.snapshot()["state"] == "SWING"
        assert controller.snapshot()["completed"] == 0

    # Only stable landing of the selected foot completes the step.
    assert controller.update(sample(.50), .50) == (0., 0., 0.)
    assert controller.snapshot()["state"] == "SWING"
    assert controller.update(sample(.57), .57) == (0., 0., 0.)
    snap = controller.snapshot()
    assert snap["state"] == "ZERO" and snap["completed"] == 1
    assert snap["pending"] == 1

    # The queued request stays pending through the original landing-relative settle.
    for at in (.62, .67, .71):
        assert controller.update(sample(at), at) == (0., 0., 0.)
        assert controller.snapshot()["state"] == "ZERO"
        assert controller.snapshot()["pending"] == 1
    assert controller.update(sample(.73), .73) == (.25, 0., 0.)
    assert controller.snapshot()["state"] == "WAIT_LIFT"
    assert controller.snapshot()["pending"] == 0


def test_zero_on_lift_landing_timeout_faults_and_cancels_queue():
    controller = StepController(cfg(zero_on_lift=True, max_step_s=.5))
    ready(controller)
    assert controller.request("forward", .10)
    assert controller.request("forward", .11)
    controller.update(sample(.20, .02, 0.), .20)
    assert controller.update(sample(.25, .02, 0.), .25) == (0., 0., 0.)
    for at in (.40, .55):
        assert controller.update(sample(at, .02, 0.), at) == (0., 0., 0.)

    assert controller.update(sample(.61, .02, 0.), .61) == (0., 0., 0.)
    snap = controller.snapshot()
    assert snap["state"] == "FAULT" and snap["reason"] == "landing timeout"
    assert (snap["requested"], snap["completed"], snap["cancelled"]) == (2, 0, 2)
    assert snap["pending"] == 0


def test_zero_on_lift_transient_loss_cancels_active_and_pending():
    controller = StepController(cfg(zero_on_lift=True))
    ready(controller)
    assert controller.request("forward", .10)
    assert controller.request("forward", .11)
    controller.update(sample(.20, .02, 0.), .20)
    assert controller.update(sample(.25, .02, 0.), .25) == (0., 0., 0.)

    command = controller.update(
        None, .26, input_available=False, unavailable_reason="LowState missing"
    )
    snap = controller.snapshot()
    assert command == (0., 0., 0.)
    assert snap["state"] == "WAIT_INPUT" and snap["enabled"] and not snap["ready"]
    assert (snap["requested"], snap["completed"], snap["cancelled"]) == (2, 0, 2)
    assert snap["pending"] == 0


def test_fast_active_foot_height_crossing_is_not_landing():
    controller = StepController(cfg())
    ready(controller)
    controller.request("forward", .10)
    controller.update(sample(.20, .02, 0.), .20)
    controller.update(sample(.25, .02, 0.), .25)
    controller.update(sample(.36, .005, 0.), .36)
    controller.update(sample(.40, 0., 0.), .40)
    assert controller.snapshot()["state"] == "SWING"
    controller.update(sample(.45, 0., 0.), .45)
    assert controller.snapshot()["state"] == "SWING"
    assert controller.update(sample(.47, 0., 0.), .47) == (0., 0., 0.)
    assert controller.snapshot()["state"] == "ZERO"


@pytest.mark.parametrize("phase", ["IDLE", "WAIT_LIFT", "SWING", "ZERO"])
def test_stop_from_every_enabled_state_preserves_counts_and_zeroes(phase):
    controller = StepController(cfg())
    ready(controller)
    now = .10
    if phase != "IDLE":
        controller.request("forward", now)
        controller.request("forward", now + .01)
        now = .11
    if phase in ("SWING", "ZERO"):
        controller.update(sample(.20, .02, 0.), .20)
        controller.update(sample(.25, .02, 0.), .25)
        now = .25
    if phase == "ZERO":
        controller.update(sample(.36), .36)
        controller.update(sample(.43), .43)
        now = .43
    completed = controller.completed
    requested = controller.requested
    controller.stop("manual", now + .01)
    snap = controller.snapshot()
    assert snap["state"] == "DISABLED" and not snap["enabled"]
    assert snap["command"] == [0., 0., 0.] and snap["reason"] == "manual"
    assert snap["requested"] == requested and snap["completed"] == completed
    assert snap["cancelled"] == requested - completed


def test_mode_revoked_and_zero_settle_timeout():
    controller = StepController(cfg())
    ready(controller)
    controller.request("forward", .10)
    controller.request("forward", .11)
    assert controller.update(None, .12, permitted=False) == (0., 0., 0.)
    assert controller.snapshot()["state"] == "DISABLED"
    assert controller.snapshot()["cancelled"] == 2

    controller = StepController(cfg(max_settle_s=.3, zero_dwell_s=.15, settle_dwell_s=.1))
    ready(controller)
    controller.request("forward", .10)
    land_one(controller, .20)
    for at in (.55, .65):
        controller.update(sample(at, .01, 0.), at)
    assert controller.update(sample(.74, .01, 0.), .74) == (0., 0., 0.)
    assert controller.snapshot()["state"] == "FAULT"
    assert controller.snapshot()["reason"] == "settle timeout"


def test_noisy_chatter_resets_dwell_and_does_not_repeat_counts():
    controller = StepController(cfg())
    ready(controller)
    controller.request("forward", .10)
    controller.update(sample(.20, .02, 0.), .20)
    controller.update(sample(.23, .014, 0.), .23)
    controller.update(sample(.26, .02, 0.), .26)
    controller.update(sample(.31, .02, 0.), .31)
    assert controller.snapshot()["state"] == "SWING"
    controller.update(sample(.42), .42)
    controller.update(sample(.45, .008, 0.), .45)
    controller.update(sample(.50), .50)
    controller.update(sample(.57), .57)
    assert controller.snapshot()["completed"] == 1
    for at in (.60, .65, .70):
        controller.update(sample(at), at)
    assert controller.snapshot()["completed"] == 1


@pytest.mark.parametrize(
    "changes",
    [
        {"forward_m_s": 0.}, {"yaw_rad_s": float("nan")},
        {"land_m": .02}, {"lift_m": .005}, {"max_pending": 0},
        {"max_pending": 1.5}, {"max_step_s": .2}, {"max_settle_s": .2},
    ],
)
def test_config_validation(changes):
    with pytest.raises(ValueError):
        replace(StepConfig(), **changes)


@pytest.mark.parametrize("value", [0, 1, 0.0, "true", None])
def test_zero_on_lift_requires_boolean(value):
    with pytest.raises(ValueError, match="zero_on_lift must be a boolean"):
        replace(StepConfig(), zero_on_lift=value)
    assert StepConfig().zero_on_lift is False
    assert replace(StepConfig(), zero_on_lift=True).zero_on_lift is True


def test_input_validation_and_unknown_direction():
    with pytest.raises(ValueError):
        FootSample(float("nan"), (0., 0.))
    with pytest.raises(ValueError):
        FootSample(0., (0., float("inf")))
    controller = StepController(cfg())
    with pytest.raises(ValueError):
        controller.enable(float("nan"))
    ready(controller)
    assert not controller.request("diagonal", .10)
    with pytest.raises(ValueError):
        controller.update(None, .09)
