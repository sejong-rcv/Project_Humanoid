from pathlib import Path

import pytest

from tow3_relay.config import (
    ConfigError,
    SimulatorRole,
    endpoint_for_role,
    load_config,
)

from conftest import DEFAULT_CONFIG, write_config


def test_loads_runnable_defaults_and_resolves_archive(config_path):
    config = load_config(config_path)
    assert (config.tow3.domain_id, config.tow3.namespace) == (0, "igris_c_IG17")
    assert (config.target.domain_id, config.target.namespace) == (42, "igris_c_IG17_sim")
    assert config.simulation.archive == config_path.parent / "archives/igris-c-mujoco-sdk.tar.gz"
    assert config.simulation.image == "igris-c-vanilla:2.1.0post1"
    assert config.simulation.validation_container == "igris-c-validation-sim"
    assert config.simulation.target_container == "igris-c-target-sim"
    assert config.waist_hold.joint_ids == (0, 1, 2)
    assert config.waist_turn.joint_id == 0
    assert config.waist_turn.target_degrees == 90.0
    assert config.waist_turn.duration_seconds == 2.0
    assert config.pyroki.runtime_image == "igris-c-pyroki-dev:0.1"
    assert config.pyroki.runtime_image.strip()
    assert config.pyroki.socket_path == Path("/tmp/tow3-pyroki.sock")
    assert config.pyroki.socket_path.is_absolute()
    assert config.pyroki.checkout == Path("/tmp/igris_pyroki").resolve()
    assert "host" not in DEFAULT_CONFIG["pyroki"]
    assert "port" not in DEFAULT_CONFIG["pyroki"]
    assert "python_executable" not in DEFAULT_CONFIG["pyroki"]
    assert config.pyroki.arm_joint_ids == tuple(range(15, 29))
    assert config.pyroki.approach_speed_m_s == 0.02
    assert config.pyroki.twist_speed_degrees_s == 30.0


@pytest.mark.parametrize(
    "socket_path",
    ["tow3-pyroki.sock", "/var/run/tow3-pyroki.sock", "/tmp/other.sock"],
)
def test_rejects_non_tmp_or_relative_pyroki_socket_path(tmp_path, socket_path):
    with pytest.raises(ConfigError, match="socket_path"):
        load_config(write_config(tmp_path, pyroki_socket_path=socket_path))


def test_rejects_wrong_pyroki_arm_joint_ids(tmp_path):
    with pytest.raises(ConfigError, match="15..28"):
        load_config(write_config(tmp_path, pyroki_arm_joint_ids=list(range(14))))


def test_rejects_identical_upstream_and_downstream_endpoint(tmp_path):
    path = write_config(tmp_path, tow3_domain=0, tow3_ns="igris_c_IG17",
                        target_domain=0, target_ns="igris_c_IG17")
    with pytest.raises(ConfigError, match="must differ"):
        load_config(path)


def test_rejects_target_namespace_without_igris_prefix(tmp_path):
    path = write_config(tmp_path, target_ns="robot_sim")
    with pytest.raises(ConfigError, match="igris_c_<suffix>"):
        load_config(path)


@pytest.mark.parametrize("domain", [-1, 233])
def test_rejects_out_of_range_domain(tmp_path, domain):
    with pytest.raises(ConfigError, match="0..232"):
        load_config(write_config(tmp_path, target_domain=domain))


def test_rejects_any_image_except_official_image(tmp_path):
    with pytest.raises(ConfigError, match="igris-c-vanilla:2.1.0post1"):
        load_config(write_config(tmp_path, simulation_image="igris-sim:jazzy"))


def test_rejects_duplicate_simulator_container_names(tmp_path):
    with pytest.raises(ConfigError, match="must differ"):
        load_config(write_config(
            tmp_path,
            validation_container="igris-c-sim",
            target_container="igris-c-sim",
        ))


def test_rejects_blank_simulator_container_name(tmp_path):
    with pytest.raises(ConfigError, match="must not be blank"):
        load_config(write_config(tmp_path, validation_container="   "))


def test_selects_tow3_and_target_endpoints_by_simulator_role(config):
    assert endpoint_for_role(config, SimulatorRole.VALIDATION) == config.tow3
    assert endpoint_for_role(config, SimulatorRole.TARGET) == config.target
