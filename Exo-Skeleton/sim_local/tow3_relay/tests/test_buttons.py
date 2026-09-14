from tow3_relay.buttons import ButtonDisposition, ControllerEdgeDetector, dummy


def test_digital_button_emits_one_edge_per_transition(released_frame, pressed_frame):
    detector = ControllerEdgeDetector(joystick_deadband=0.15, joystick_max_hz=10.0)
    assert detector.update(released_frame, 1.0) == ()
    events = detector.update(pressed_frame, 1.1)
    assert [(e.side, e.input, e.edge) for e in events] == [(1, "sw1", "rising")]
    assert detector.update(pressed_frame, 1.2) == ()
    events = detector.update(released_frame, 1.3)
    assert [(e.side, e.input, e.edge) for e in events] == [(1, "sw1", "falling")]


def test_dummy_handler_declares_no_local_action(side1_sw3_event):
    assert dummy(side1_sw3_event) is ButtonDisposition.NO_LOCAL_ACTION


def test_right_joystick_is_rate_limited(released_frame):
    detector = ControllerEdgeDetector(joystick_deadband=0.15, joystick_max_hz=10.0)
    detector.update(released_frame, 1.0)
    moved = {"controllerProc": {"sides": [released_frame["controllerProc"]["sides"][0], {
        **released_frame["controllerProc"]["sides"][1], "x": 0.5, "y": -0.2,
    }]}}
    first = detector.update(moved, 1.11)
    assert [(e.side, e.input) for e in first] == [(1, "joystick")]
    assert detector.update(moved, 1.15) == ()
    assert detector.update(moved, 1.22)[0].input == "joystick"


def test_side_zero_trigger_is_observed_but_not_rebound(released_frame):
    detector = ControllerEdgeDetector(joystick_deadband=0.15, joystick_max_hz=10.0)
    detector.update(released_frame, 1.0)
    frame = {"controllerProc": {"sides": [{
        **released_frame["controllerProc"]["sides"][0], "trigger": 0.8,
    }, released_frame["controllerProc"]["sides"][1]]}}
    events = detector.update(frame, 1.1)
    assert [(e.side, e.input, e.value) for e in events] == [(0, "trigger", 0.8)]
