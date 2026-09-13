import math
from pathlib import Path
import sys

import pytest

from igris_core.config import load_config
from igris_core.manufacturer import MANUFACTURER_KD, MANUFACTURER_KP
from igris_core.robot import Robot
from igris_core.sim_backend import ManufacturerSimBackend
from igris_core.sim_transport import (
    AUDITED_DDS_ENDPOINTS,
    ManufacturerDdsTransport,
    ManufacturerSimulatorRuntimeUnavailable,
)


CONFIG_PATH = Path(__file__).parents[1] / "config" / "ig17.sim.toml"


def simulator_config(**changes):
    config = {
        "transport": "dds",
        "namespace": "igris_c_IG17",
        "domain_id": 0,
        "cyclonedds_xml": "../vendor/cyclonedds.xml",
        "lowcmd_topic": "rt/lowcmd",
        "lowstate_topic": "rt/lowstate",
        "robotstate_topic": "rt/robotstate",
        "fixed_timestep_s": 0.001,
        "seed": 0,
    }
    config.update(changes)
    return config


def lowcmd():
    return {
        "id": list(range(31)),
        "q": [index + 0.01 for index in range(31)],
        "dq": [index + 0.02 for index in range(31)],
        "tau": [index + 0.03 for index in range(31)],
        "kp": [index + 0.04 for index in range(31)],
        "kd": [index + 0.05 for index in range(31)],
        "kinematic_modes": [0, 1, 0, 1, 0],
    }


def lowstate():
    return {
        "id": list(range(31)),
        "q": [index + 0.1 for index in range(31)],
        "dq": [index + 0.2 for index in range(31)],
        "tau": [index + 0.3 for index in range(31)],
    }


class FakeClock:
    def __init__(self):
        self.now = 10.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class Handle:
    def __init__(self, endpoint, callback=None):
        self.endpoint = endpoint
        self.callback = callback
        self.messages = []
        self.closed = False

    def publish(self, message):
        self.messages.append(message)

    def close(self):
        self.closed = True


class Factory:
    def __init__(self):
        self.publishers = []
        self.subscribers = []
        self.claims = []
        self.other_writer = False
        self.release_failures = 0

    def create_publisher(self, endpoint):
        handle = Handle(endpoint)
        self.publishers.append(handle)
        return handle

    def create_subscriber(self, endpoint, callback):
        handle = Handle(endpoint, callback)
        self.subscribers.append(handle)
        return handle

    def claim_writer(self, endpoint, owner):
        handle = Handle(endpoint)
        self.claims.append((endpoint, owner, handle))
        return handle

    def release_writer(self, endpoint, owner, publisher):
        assert (endpoint, owner, publisher) in self.claims
        if self.release_failures:
            self.release_failures -= 1
            raise RuntimeError("injected writer release failure")
        publisher.close()

    def has_other_writer(self, endpoint, owner):
        del endpoint, owner
        return self.other_writer

    def emit(self, name, message):
        handle = next(
            item for item in self.subscribers if item.endpoint.name == name
        )
        handle.callback(message)


class Codec:
    def __init__(self):
        self.encoded = []

    def encode_lowcmd(self, command):
        self.encoded.append(command)
        return {"wire_lowcmd": command}

    def decode_lowstate(self, message):
        return message

    def decode_robotstate(self, message):
        return message


def make_transport(*, stale_after_s=0.25):
    factory = Factory()
    codec = Codec()
    clock = FakeClock()
    transport = ManufacturerDdsTransport(
        config=simulator_config(),
        factory=factory,
        codec=codec,
        stale_after_s=stale_after_s,
        clock=clock,
        sleeper=clock.sleep,
    )
    return transport, factory, codec, clock


def test_constructs_only_the_audited_endpoint_and_qos_contract():
    transport, factory, _, _ = make_transport()
    transport.connect()
    owner = object()
    transport.claim_writer(owner)
    try:
        constructed = [
            handle.endpoint for handle in factory.subscribers + factory.publishers
        ] + [factory.claims[0][0]]
        assert set(constructed) == set(AUDITED_DDS_ENDPOINTS)
        assert all(endpoint.domain_id == 0 for endpoint in constructed)
        assert all(endpoint.namespace == "igris_c_IG17" for endpoint in constructed)
        assert all(endpoint.qos == endpoint.qos_preset for endpoint in constructed)
        assert {
            (endpoint.name, endpoint.resolved_topic, endpoint.qos)
            for endpoint in constructed
        } == {
            ("lowcmd", "igris_c_IG17/rt/lowcmd", "SensorData"),
            ("lowstate", "igris_c_IG17/rt/lowstate", "SensorData"),
            ("robotstate", "igris_c_IG17/rt/robotstate", "Default"),
            (
                "control_mode_request",
                "igris_c_IG17/rt/service/control_mode/request",
                "Services",
            ),
            (
                "simulator_request",
                "igris_c_IG17/rt/service/mujoco_sim/request",
                "Services",
            ),
            (
                "torque_request",
                "igris_c_IG17/rt/service/torque/request",
                "Services",
            ),
        }
    finally:
        transport.release_writer(owner)
        transport.close()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("transport", "native_api"),
        ("namespace", "igris_c_001"),
        ("domain_id", 201),
        ("lowcmd_topic", "lowcmd"),
        ("lowstate_topic", "lowstate"),
        ("robotstate_topic", "robotstate"),
    ],
)
def test_rejects_every_non_audited_transport_value(field, value):
    with pytest.raises(ValueError, match="audited value"):
        ManufacturerDdsTransport(
            config=simulator_config(**{field: value}),
            factory=Factory(),
            codec=Codec(),
        )


def test_lowcmd_codec_receives_all_ids_vectors_and_modes_without_reordering():
    transport, factory, codec, _ = make_transport()
    transport.connect()
    owner = object()
    transport.claim_writer(owner)
    command = lowcmd()
    try:
        transport.publish(command)
        encoded = codec.encoded[0]
        assert encoded["id"] == command["id"]
        assert encoded["motor_ids"] == list(range(31))
        for field in ("q", "dq", "tau", "kp", "kd"):
            assert len(encoded[field]) == 31
            assert encoded[field] == command[field]
        assert len(encoded["kinematic_modes"]) == 5
        assert encoded["kinematic_modes"] == command["kinematic_modes"]
        assert factory.claims[0][2].messages == [{"wire_lowcmd": encoded}]
        assert transport.last_lowcmd == encoded
    finally:
        transport.release_writer(owner)
        transport.close()


@pytest.mark.parametrize(
    "ids",
    [
        None,
        list(range(30)),
        [*range(30), 29],
        [1, 0, *range(2, 31)],
        [*range(30), 31],
        [float(index) for index in range(31)],
    ],
)
def test_lowcmd_rejects_missing_malformed_duplicate_or_reordered_ids(ids):
    transport, _, codec, _ = make_transport()
    transport.connect()
    owner = object()
    transport.claim_writer(owner)
    command = lowcmd()
    if ids is None:
        del command["id"]
    else:
        command["id"] = ids
    try:
        with pytest.raises(ValueError, match="ordered unique integer IDs 0..30"):
            transport.publish(command)
        assert codec.encoded == []
    finally:
        transport.release_writer(owner)
        transport.close()


def test_lowstate_is_finite_ordered_and_fresh_from_observed_receive_time():
    transport, factory, _, clock = make_transport(stale_after_s=0.25)
    transport.connect()
    factory.emit("lowstate", lowstate())
    state = transport.snapshot()
    assert state["fresh"] is True
    assert state["age_s"] == 0.0
    assert state["axis_ids"] == list(range(31))
    for field in ("q", "dq", "tau"):
        assert len(state[field]) == 31
        assert all(math.isfinite(value) for value in state[field])

    clock.now += 0.251
    assert transport.snapshot()["fresh"] is False
    transport.close()


@pytest.mark.parametrize("field", ["q", "dq", "tau"])
def test_invalid_lowstate_is_rejected_and_never_replaces_state(field):
    transport, factory, _, _ = make_transport()
    transport.connect()
    invalid = lowstate()
    invalid[field][12] = math.nan
    with pytest.raises(RuntimeError, match="invalid manufacturer LowState"):
        factory.emit("lowstate", invalid)
    with pytest.raises(RuntimeError, match="31 finite"):
        transport.snapshot()
    transport.close()


def test_out_of_order_lowstate_ids_are_rejected():
    transport, factory, _, _ = make_transport()
    transport.connect()
    invalid = lowstate()
    invalid["id"][0], invalid["id"][1] = invalid["id"][1], invalid["id"][0]
    with pytest.raises(RuntimeError, match="0..30 order"):
        factory.emit("lowstate", invalid)
    transport.close()


def test_callback_entry_time_precedes_decode_for_freshness():
    factory = Factory()
    clock = FakeClock()

    class SlowCodec(Codec):
        def decode_lowstate(self, message):
            clock.now += 0.2
            return message

    transport = ManufacturerDdsTransport(
        config=simulator_config(),
        factory=factory,
        codec=SlowCodec(),
        stale_after_s=0.1,
        clock=clock,
        sleeper=clock.sleep,
    )
    transport.connect()
    factory.emit("lowstate", lowstate())
    try:
        state = transport.snapshot()
        assert state["age_s"] == pytest.approx(0.2)
        assert state["fresh"] is False
    finally:
        transport.close()


def test_missing_vendor_runtime_fails_closed_with_targeted_error():
    with pytest.raises(
        ManufacturerSimulatorRuntimeUnavailable,
        match="official manufacturer DDS runtime adapter is unavailable",
    ):
        ManufacturerDdsTransport(
            config=simulator_config(), factory=None, codec=None
        )

    with pytest.raises(ManufacturerSimulatorRuntimeUnavailable):
        ManufacturerSimBackend(config=simulator_config())

    with pytest.raises(ManufacturerSimulatorRuntimeUnavailable):
        Robot(config=CONFIG_PATH)


def test_backend_constructs_the_dds_transport_only_through_injected_seams():
    factory = Factory()
    backend = ManufacturerSimBackend(
        config=simulator_config(),
        transport_factory=factory,
        message_codec=Codec(),
    )
    assert isinstance(backend.transport, ManufacturerDdsTransport)
    backend.connect()
    factory.emit("lowstate", lowstate())
    try:
        assert backend.snapshot()["fresh"] is True
    finally:
        backend.close()


def test_backend_status_remains_explicitly_unverified_with_doubles():
    transport, factory, _, _ = make_transport()
    backend = ManufacturerSimBackend(transport=transport)
    backend.connect()
    factory.emit("lowstate", lowstate())
    try:
        status = backend.snapshot()
        assert status["profile"] == "sim"
        assert status["real"] is False
        assert status["environment"] == "SIM"
        assert status["adapter_ready"] is False
        assert status["runtime_verified"] is False
        assert status["simulator_version"] == "runtime-unverified"
        assert status["services_emulated"] is False
        assert status["emulated_services"] == []
    finally:
        backend.close()


@pytest.mark.parametrize(
    "name",
    ["init", "torque_on", "home", "low", "hold", "stop", "pause", "reset"],
)
def test_runtime_unverified_lifecycle_never_sends_a_guessed_request(name):
    transport, factory, _, _ = make_transport()
    transport.connect()
    before = [list(handle.messages) for handle in factory.publishers]
    try:
        with pytest.raises(
            ManufacturerSimulatorRuntimeUnavailable,
            match="service semantics are runtime-unverified",
        ):
            transport.command(name)
        assert [handle.messages for handle in factory.publishers] == before
    finally:
        transport.close()


def test_dds_backend_does_not_emulate_unknown_lifecycle_success():
    transport, factory, _, _ = make_transport()
    backend = ManufacturerSimBackend(transport=transport)
    backend.connect()
    factory.emit("lowstate", lowstate())
    before = [list(handle.messages) for handle in factory.publishers]
    try:
        with pytest.raises(
            ManufacturerSimulatorRuntimeUnavailable,
            match="service semantics are runtime-unverified: init",
        ):
            backend.command("init")
        state = backend.snapshot()
        assert state["initialized"] is False
        assert state["services_emulated"] is False
        assert state["last_service_response"] is None
        assert [handle.messages for handle in factory.publishers] == before
        with pytest.raises(RuntimeError, match="fresh LOW telemetry"):
            backend.acquire()
    finally:
        backend.close()


def test_failed_writer_release_retains_ownership_until_retry_succeeds():
    transport, factory, _, _ = make_transport()
    transport.connect()
    owner = object()
    transport.claim_writer(owner)
    publisher = factory.claims[0][2]
    factory.release_failures = 1

    with pytest.raises(RuntimeError, match="injected writer release failure"):
        transport.release_writer(owner)
    assert publisher.closed is False
    with pytest.raises(RuntimeError, match="active LowCmd writer"):
        transport.close()
    with pytest.raises(RuntimeError, match="already active"):
        transport.claim_writer(object())

    transport.release_writer(owner)
    assert publisher.closed is True
    transport.close()


def test_sim_profile_has_exact_audited_values_and_shared_motion_defaults():
    raw = CONFIG_PATH.read_text(encoding="utf-8")
    config = load_config(CONFIG_PATH)
    assert config["execution"] == {
        "profile": "sim", "backend": "manufacturer_sim"
    }
    simulator = config["simulator"]
    assert simulator["transport"] == "dds"
    assert simulator["namespace"] == "igris_c_IG17"
    assert simulator["domain_id"] == 0
    assert simulator["lowcmd_topic"] == "rt/lowcmd"
    assert simulator["lowstate_topic"] == "rt/lowstate"
    assert simulator["robotstate_topic"] == "rt/robotstate"
    assert simulator["fixed_timestep_s"] == 0.001
    assert simulator["seed"] == 0
    assert "status_url" not in config.get("robot", {})
    assert "deterministic orchestration placeholders" in raw.lower()
    motion = config["motion"]
    assert motion["gain_profile"] == "manufacturer"
    assert motion["kinematic_modes"] == [1, 1, 1, 1, 1]
    assert motion["safety"] == "pyroki"
    assert motion["max_velocity_rad_s"] == 0.5
    assert motion["minimum_motion_duration_s"] == 3.0
    assert motion["tracking_error_limit_rad"] == 0.15
    assert motion["fixed_axis_drift_limit_rad"] == 0.05
    # The explicit overrides and manufacturer base together retain all 31 gains.
    assert len(MANUFACTURER_KP) == len(MANUFACTURER_KD) == 31


def test_import_is_sdk_neutral_and_has_no_top_level_vendor_import():
    assert "igris_c_sdk" not in sys.modules
    source = (
        Path(__file__).parents[1] / "igris_core" / "sim_transport.py"
    ).read_text(encoding="utf-8")
    assert "import igris_c_sdk" not in source
