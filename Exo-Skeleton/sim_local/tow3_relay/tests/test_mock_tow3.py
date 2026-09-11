from pathlib import Path
import time

from tow3_relay.buttons import ControllerEdgeDetector
from tow3_relay.mock_tow3 import ControllerInput, MockTow3
from tow3_relay.palm_authority import AButtonClassifier


def test_mock_a_and_double_a_use_real_edge_and_gesture_classifier():
    for command, expected in (("a", "single"), ("aa", "double")):
        inputs = ControllerInput()
        detector = ControllerEdgeDetector(joystick_deadband=.15, joystick_max_hz=10)
        classifier = AButtonClassifier(.35)
        detector.update(inputs.frame(0), 0)
        inputs.command(command, .01)
        gestures = []
        for step in range(1, 70):
            now = step / 100
            for event in detector.update(inputs.frame(now), now):
                if event.input == "sw3" and event.edge == "rising":
                    classifier.press(now)
            gesture = classifier.poll(now)
            if gesture:
                gestures.append(gesture)
        assert gestures == [expected]


def test_mock_mapping_and_joystick_release():
    inputs = ControllerInput()
    inputs.command("b", 1.)
    assert inputs.frame(1.)["controllerProc"]["sides"][1]["sw2"] == 1
    inputs.frame(1.2)
    inputs.command("c", 2.)
    assert inputs.frame(2.)["controllerProc"]["sides"][1]["sw1"] == 1
    inputs.command("right", 3.)
    assert inputs.frame(3.)["controllerProc"]["sides"][1]["x"] == 1
    inputs.command("center", 4.)
    frame = inputs.frame(4.)
    assert frame["controllerProc"]["sides"][1]["x"] == 0
    assert "robot" not in frame and "bridge" not in frame


def test_center_reaches_controller_even_inside_joystick_rate_limit():
    inputs = ControllerInput()
    detector = ControllerEdgeDetector(joystick_deadband=.15, joystick_max_hz=10)
    detector.update(inputs.frame(0), 0)
    inputs.command("left", .1)
    detector.update(inputs.frame(.1), .1)
    inputs.command("center", .11)
    events = detector.update(inputs.frame(.11), .11)
    assert len(events) == 1
    assert events[0].input == "joystick" and events[0].x == 0


def test_mock_seed_is_captured_once_from_reverse_lowstate():
    from types import SimpleNamespace
    runtime = SimpleNamespace(config=SimpleNamespace(pyroki=SimpleNamespace(double_click_seconds=.35)))
    mock = MockTow3(runtime)
    def msg(q):
        return SimpleNamespace(joint_state=lambda: [SimpleNamespace(q=lambda: q) for _ in range(31)])
    mock.receive(msg(.2))
    mock.receive(msg(.8))
    assert mock.seed == (.2,) * 31
    assert time.monotonic() - mock.last_state_at < .1


def test_mock_config_preserves_live_config_and_uses_separate_endpoints(tmp_path):
    from tow3_relay.mock_stack import prepare_mock_config, LOCAL_DDS
    source = Path(__file__).parents[2] / "relay.yaml"
    copy = tmp_path / "relay.yaml"
    original = source.read_text()
    copy.write_text(original)
    config, root = prepare_mock_config(copy)
    assert copy.read_text() == original
    assert config.tow3.domain_id == 220 and config.target.domain_id == 221
    assert config.target.namespace == "igris_c_mock_sim"
    assert config.simulation.target_container == "igris-c-mock-target"
    assert (root / "relay.yaml").is_file()
    assert 'name="lo"' in LOCAL_DDS
    assert '<AllowMulticast>false</AllowMulticast>' in LOCAL_DDS
