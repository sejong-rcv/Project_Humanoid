import threading
import time
from pathlib import Path

import igris_c_sdk

from tow3_relay.config import (
    ButtonsConfig, PyrokiConfig, RelayConfig, RelayMode, SafetyConfig,
    SimulationConfig, TargetConfig,
    Tow3Config, WaistHoldConfig, WaistTurnConfig,
)
from tow3_relay.sdk_bridge import SdkBridge


def _config():
    return RelayConfig(
        Tow3Config(220, "igris_c_relay_test_up", 80, 8765),
        TargetConfig(221, "igris_c_relay_test_down"),
        SimulationConfig(
            Path("unused"), "igris-c-vanilla:2.1.0post1",
            "igris-c-validation-test", "igris-c-target-test", 2.0,
        ),
        WaistHoldConfig((0, 1, 2), 0.8), WaistTurnConfig(0, 90.0, 2.0),
        PyrokiConfig(
            True, "igris-c-pyroki-dev:0.1", Path("/tmp/tow3-pyroki.sock"),
            Path("/tmp/igris_pyroki"), 0.35, 0.10, 0.02,
            -90.0, 90.0, 30.0, tuple(range(15, 29)), 0.5, 0.8,
        ),
        ButtonsConfig(0.15, 10.0, ()),
        SafetyConfig(0.5, 0.5, 1.0),
    )


def test_lowcmd_crosses_only_upstream_to_downstream():
    received = []
    event = threading.Event()
    bridge = SdkBridge(_config(), "", RelayMode.RELAY)
    callbacks = {
        "lowcmd": lambda msg: (received.append(msg), event.set()),
        "upstream_lowstate": lambda msg: None,
        "downstream_lowstate": lambda msg: None, "twist": lambda msg: None,
        "control_request": lambda msg: None, "control_response": lambda msg: None,
    }
    bridge.start(callbacks)
    observer_factory = igris_c_sdk.ChannelFactory()
    observer_factory.Init(221, "igris_c_relay_test_down")
    observed = []
    observer_event = threading.Event()
    observer = igris_c_sdk.LowCmdSubscriber(observer_factory, "rt/lowcmd", igris_c_sdk.QosProfile.SensorData())
    assert observer.init(lambda msg: (observed.append(msg), observer_event.set()))
    source_factory = igris_c_sdk.ChannelFactory()
    source_factory.Init(220, "igris_c_relay_test_up")
    source = igris_c_sdk.LowCmdPublisher(source_factory, "rt/lowcmd", igris_c_sdk.QosProfile.SensorData())
    assert source.init()
    try:
        time.sleep(0.4)
        source.write(igris_c_sdk.LowCmd())
        assert event.wait(5.0)
        # This callback is normally transformed by RelayRuntime. Exercise the adapter write here.
        from tow3_relay.sdk_bridge import lowcmd_from_sdk
        bridge.write_lowcmd(lowcmd_from_sdk(received[0]))
        assert observer_event.wait(5.0)
        assert len(observed) == 1
    finally:
        source.stop(); observer.stop(); source_factory.Release(); observer_factory.Release(); bridge.stop()


def test_remaining_topics_follow_declared_directions():
    bridge = SdkBridge(_config(), "", RelayMode.RELAY)
    callbacks = {
        "lowcmd": lambda msg: None,
        "upstream_lowstate": lambda msg: None,
        "downstream_lowstate": bridge.write_lowstate,
        "twist": bridge.write_twist,
        "control_request": bridge.write_control_request,
        "control_response": bridge.write_control_response,
    }
    bridge.start(callbacks)
    up = igris_c_sdk.ChannelFactory(); up.Init(220, "igris_c_relay_test_up")
    down = igris_c_sdk.ChannelFactory(); down.Init(221, "igris_c_relay_test_down")
    sensor = igris_c_sdk.QosProfile.SensorData()
    default = igris_c_sdk.QosProfile.Default()
    services = igris_c_sdk.QosProfile.Services()
    cases = [
        (igris_c_sdk.LowStatePublisher(down, "rt/lowstate", sensor),
         igris_c_sdk.LowStateSubscriber(up, "rt/lowstate", sensor), igris_c_sdk.LowState()),
        (igris_c_sdk.WalkTwistPublisher(up, "rt/cmd_vel", default),
         igris_c_sdk.WalkTwistSubscriber(down, "rt/cmd_vel", default), igris_c_sdk.WalkTwist()),
        (igris_c_sdk.ControlModeCommandRequestPublisher(up, "rt/service/control_mode/request", services),
         igris_c_sdk.ControlModeCommandRequestSubscriber(down, "rt/service/control_mode/request", services),
         igris_c_sdk.ControlModeCommandRequest()),
        (igris_c_sdk.ServiceResponsePublisher(down, "rt/service/control_mode/response", services),
         igris_c_sdk.ServiceResponseSubscriber(up, "rt/service/control_mode/response", services),
         igris_c_sdk.ServiceResponse()),
    ]
    events = [threading.Event() for _ in cases]
    try:
        for (_, subscriber, _), event in zip(cases, events):
            assert subscriber.init(lambda _msg, event=event: event.set())
        for publisher, _, _ in cases:
            assert publisher.init()
        time.sleep(0.5)
        for publisher, _, message in cases:
            publisher.write(message)
        assert all(event.wait(5.0) for event in events)
    finally:
        for publisher, subscriber, _ in cases:
            publisher.stop(); subscriber.stop()
        down.Release(); up.Release(); bridge.stop()
