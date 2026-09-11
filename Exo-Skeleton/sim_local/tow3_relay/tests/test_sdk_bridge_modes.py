import pytest

from tow3_relay.config import RelayMode
from tow3_relay.sdk_bridge import SdkBridge, lowstate_from_sdk


class FakeFactory:
    def __init__(self, label):
        self.label = label
        self.init_args = None

    def Init(self, *args):
        self.init_args = args

    def Release(self):
        pass


class FakeEndpoint:
    def __init__(self, sdk, kind, factory, topic, qos):
        self.sdk = sdk
        self.kind = kind
        self.factory = factory
        self.topic = topic
        self.qos = qos
        self.callback = None
        self.writes = []
        sdk.entities.append(self)

    def init(self, callback=None):
        self.callback = callback
        return True

    def write(self, message):
        self.writes.append(message)

    def stop(self):
        pass


class FakeQos:
    SensorData = staticmethod(lambda: "sensor")
    Default = staticmethod(lambda: "default")
    Services = staticmethod(lambda: "services")


class FakeSdk:
    QosProfile = FakeQos

    def __init__(self):
        self.factories = []
        self.entities = []

    def ChannelFactory(self):
        factory = FakeFactory("upstream" if not self.factories else "downstream")
        self.factories.append(factory)
        return factory

    def __getattr__(self, kind):
        if kind.endswith(("Publisher", "Subscriber")):
            return lambda factory, topic, qos: FakeEndpoint(self, kind, factory, topic, qos)
        raise AttributeError(kind)


class FakeJointState:
    def __init__(self, q):
        self._q = q

    def q(self):
        return self._q


class FakeImuState:
    def quaternion(self):
        return (0.9, 0.1, -0.2, 0.3)


class FakeLowState:
    def joint_state(self):
        return tuple(FakeJointState(0.01 * index) for index in range(31))

    def imu_state(self):
        return FakeImuState()


class FakeMalformedImuState:
    def quaternion(self):
        return (1.0, 0.0, 0.0)


class FakeMalformedLowState(FakeLowState):
    def imu_state(self):
        return FakeMalformedImuState()


def _callbacks():
    return {
        "lowcmd": object(),
        "upstream_lowstate": object(),
        "downstream_lowstate": object(),
        "twist": object(),
        "control_request": object(),
        "control_response": object(),
    }


def _entity_map(sdk):
    return {(entity.kind, entity.factory.label, entity.topic): entity for entity in sdk.entities}


def test_lowstate_from_sdk_captures_raw_imu_quaternion():
    state = lowstate_from_sdk(FakeLowState(), received_at=12.5)

    assert state.received_at == 12.5
    assert state.joint_q == pytest.approx(tuple(0.01 * index for index in range(31)))
    assert state.imu_wxyz == (0.9, 0.1, -0.2, 0.3)


def test_lowstate_from_sdk_marks_malformed_imu_unavailable():
    state = lowstate_from_sdk(FakeMalformedLowState(), received_at=12.5)

    assert state.imu_wxyz is None


def test_dual_sim_has_two_state_readers_but_no_upstream_state_or_response_writer(config):
    sdk = FakeSdk()
    callbacks = _callbacks()
    bridge = SdkBridge(config, "<xml />", RelayMode.DUAL_SIM, sdk_module=sdk)

    bridge.start(callbacks)

    entities = _entity_map(sdk)
    assert ("LowStateSubscriber", "upstream", "rt/lowstate") in entities
    assert entities[("LowStateSubscriber", "upstream", "rt/lowstate")].callback is callbacks["upstream_lowstate"]
    assert ("LowStateSubscriber", "downstream", "rt/lowstate") in entities
    assert entities[("LowStateSubscriber", "downstream", "rt/lowstate")].callback is callbacks["downstream_lowstate"]
    assert ("LowStatePublisher", "upstream", "rt/lowstate") not in entities
    assert ("ServiceResponseSubscriber", "downstream", "rt/service/control_mode/response") not in entities
    assert ("ServiceResponsePublisher", "upstream", "rt/service/control_mode/response") not in entities


def test_relay_reads_target_state_and_returns_state_and_service_response_upstream(config):
    sdk = FakeSdk()
    callbacks = _callbacks()
    bridge = SdkBridge(config, "<xml />", RelayMode.RELAY, sdk_module=sdk)

    bridge.start(callbacks)

    entities = _entity_map(sdk)
    assert ("LowStateSubscriber", "upstream", "rt/lowstate") not in entities
    assert entities[("LowStateSubscriber", "downstream", "rt/lowstate")].callback is callbacks["downstream_lowstate"]
    assert ("LowStatePublisher", "upstream", "rt/lowstate") in entities
    assert entities[("ServiceResponseSubscriber", "downstream", "rt/service/control_mode/response")].callback is callbacks["control_response"]
    assert ("ServiceResponsePublisher", "upstream", "rt/service/control_mode/response") in entities


def test_common_command_entities_keep_upstream_to_downstream_direction(config):
    sdk = FakeSdk()
    callbacks = _callbacks()
    bridge = SdkBridge(config, "<xml />", RelayMode.DUAL_SIM, sdk_module=sdk)

    bridge.start(callbacks)

    entities = _entity_map(sdk)
    assert entities[("LowCmdSubscriber", "upstream", "rt/lowcmd")].callback is callbacks["lowcmd"]
    assert ("LowCmdPublisher", "downstream", "rt/lowcmd") in entities
    assert entities[("WalkTwistSubscriber", "upstream", "rt/cmd_vel")].callback is callbacks["twist"]
    assert ("WalkTwistPublisher", "downstream", "rt/cmd_vel") in entities
    assert entities[("ControlModeCommandRequestSubscriber", "upstream", "rt/service/control_mode/request")].callback is callbacks["control_request"]
    assert ("ControlModeCommandRequestPublisher", "downstream", "rt/service/control_mode/request") in entities


def test_dual_sim_rejects_lowstate_write_because_it_has_no_upstream_writer(config):
    bridge = SdkBridge(config, "<xml />", RelayMode.DUAL_SIM, sdk_module=FakeSdk())
    bridge.start(_callbacks())

    with pytest.raises(RuntimeError, match="dual-sim"):
        bridge.write_lowstate(object())


def test_dual_sim_rejects_service_response_write_because_return_path_is_disabled(config):
    bridge = SdkBridge(config, "<xml />", RelayMode.DUAL_SIM, sdk_module=FakeSdk())
    bridge.start(_callbacks())

    with pytest.raises(RuntimeError, match="dual-sim"):
        bridge.write_control_response(object())
