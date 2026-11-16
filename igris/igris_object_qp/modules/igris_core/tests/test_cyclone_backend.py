import importlib.util
import pytest

from igris_core import (
    CycloneDdsBackend,
    CycloneDdsUnavailableError,
    Robot,
)
from igris_core.core.config import load_config


def test_raw_backend_is_constructible_without_loading_optional_dds():
    backend = CycloneDdsBackend()

    assert backend.capabilities.profile.value == "real"
    assert backend._dds_api is None
    assert backend._message_types is None


def test_raw_backend_can_be_selected_by_real_profile():
    config = load_config(
        {"execution": {"profile": "real", "backend": "cyclonedds"}}
    )

    assert config["execution"]["backend"] == "cyclonedds"
    robot = Robot(config=config)
    try:
        assert isinstance(robot._backend, CycloneDdsBackend)
    finally:
        robot._backend.close()


def test_real_robot_defaults_to_direct_cyclonedds_backend():
    robot = Robot(namespace="igris_c_TEST")
    try:
        assert isinstance(robot._backend, CycloneDdsBackend)
        assert robot.backend_kind == "cyclonedds"
    finally:
        robot._backend.close()


def test_raw_backend_reports_missing_optional_binding_lazily():
    if importlib.util.find_spec("cyclonedds") is not None:
        pytest.skip("the optional binding is installed in this test environment")

    with pytest.raises(CycloneDdsUnavailableError, match="cyclonedds"):
        CycloneDdsBackend().connect()


def test_public_dds_contract_roundtrips_and_builds_lowcmd():
    pytest.importorskip("cyclonedds")
    from igris_core.transport.cyclone import types

    header = types.Header(1, 2, 3, ["x"] + ["\x00"] * 255)
    state = types.LowState(
        header,
        types.IMUState(
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ),
        [types.MotorState(0.0, 0.0, 0.0, 0, 0) for _ in range(31)],
        [types.JointState(0.0, 0.0, 0.0, 0) for _ in range(31)],
    )
    backend = CycloneDdsBackend(message_types=types)
    command = {name: [0.0] * 31 for name in ("q", "dq", "tau")}
    command["kp"] = [10.0] * 31
    command["kd"] = [1.0] * 31
    lowcmd = backend._make_lowcmd(command)

    assert types.LowState.__idl_typename__ == "igris_c::msg::dds::LowState"
    assert types.LowCmd.__idl_typename__ == "igris_c::msg::dds::LowCmd"
    assert types.LowState.deserialize(state.serialize()) == state
    assert lowcmd.header.frame_id[0] == backend._frame[0]
    assert lowcmd.motors[30].id == 30
    assert lowcmd.motors[30].kp == 10.0
