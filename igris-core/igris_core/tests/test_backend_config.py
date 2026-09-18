import math

import pytest

from igris_core import Backend, BackendCapabilities, ExecutionProfile
from igris_core.config import load_config


def simulator_config(**overrides):
    config = {
        "transport": "dds",
        "namespace": "igris_c_IG17_SIM",
        "domain_id": 0,
        "cyclonedds_xml": "vendor/cyclonedds-sim.xml",
        "lowcmd_topic": "rt/lowcmd",
        "lowstate_topic": "rt/lowstate",
        "robotstate_topic": "rt/robotstate",
        "fixed_timestep_s": 0.001,
        "seed": 0,
    }
    config.update(overrides)
    return config


def sim_profile_config(**simulator_overrides):
    return {
        "execution": {"profile": "sim", "backend": "manufacturer_sim"},
        "simulator": simulator_config(**simulator_overrides),
    }


def test_backend_contract_types_are_sdk_neutral():
    capabilities = BackendCapabilities(ExecutionProfile.SIM, services_emulated=True)

    assert ExecutionProfile.REAL.value == "real"
    assert capabilities == BackendCapabilities(
        profile=ExecutionProfile.SIM,
        services_emulated=True,
        supports_lowcmd=True,
    )
    assert Backend.__module__ == "igris_core.backend"


def test_missing_execution_defaults_to_real_manufacturer_sdk():
    assert load_config()["execution"] == {
        "profile": "real",
        "backend": "manufacturer_sdk",
    }
    assert load_config({})["execution"] == {
        "profile": "real",
        "backend": "manufacturer_sdk",
    }


def test_sim_profile_requires_simulator_backend():
    config = load_config(sim_profile_config())

    assert config["execution"]["profile"] == "sim"
    assert config["execution"]["backend"] == "manufacturer_sim"
    assert config["simulator"]["fixed_timestep_s"] == 0.001


@pytest.mark.parametrize(
    ("profile", "backend"),
    [
        ("real", "manufacturer_sim"),
        ("sim", "manufacturer_sdk"),
    ],
)
def test_profile_rejects_mismatched_backend(profile, backend):
    config = {"execution": {"profile": profile, "backend": backend}}
    if profile == "sim":
        config["simulator"] = simulator_config()

    with pytest.raises(ValueError, match="backend"):
        load_config(config)


@pytest.mark.parametrize(
    ("execution", "error"),
    [
        ({"profile": "simulation"}, "profile"),
        ({"backend": "guessed_backend"}, "backend"),
    ],
)
def test_execution_values_are_strict(execution, error):
    with pytest.raises(ValueError, match=error):
        load_config({"execution": execution})


def test_sim_profile_requires_complete_simulator_config():
    with pytest.raises(ValueError, match="simulator"):
        load_config(
            {"execution": {"profile": "sim", "backend": "manufacturer_sim"}}
        )

    for key in simulator_config():
        incomplete = simulator_config()
        del incomplete[key]
        with pytest.raises(ValueError, match=key):
            load_config(
                {
                    "execution": {
                        "profile": "sim",
                        "backend": "manufacturer_sim",
                    },
                    "simulator": incomplete,
                }
            )


@pytest.mark.parametrize(
    ("section", "value"),
    [("execution", "sim"), ("simulator", [])],
)
def test_new_config_sections_must_be_tables(section, value):
    with pytest.raises(ValueError, match=section):
        load_config({section: value})


@pytest.mark.parametrize(
    "config",
    [
        {"unexpected": {}},
        {"execution": {"profile": "real", "surprise": True}},
        {"simulator": {**simulator_config(), "surprise": True}},
    ],
)
def test_unknown_keys_are_rejected(config):
    with pytest.raises(ValueError, match="unknown"):
        load_config(config)


@pytest.mark.parametrize("domain_id", [-1, 0.0, True])
def test_simulator_domain_must_be_a_non_negative_integer(domain_id):
    with pytest.raises(ValueError, match="domain_id"):
        load_config(sim_profile_config(domain_id=domain_id))


@pytest.mark.parametrize(
    "field",
    [
        "transport",
        "namespace",
        "cyclonedds_xml",
        "lowcmd_topic",
        "lowstate_topic",
        "robotstate_topic",
    ],
)
@pytest.mark.parametrize("value", ["", "   ", 1])
def test_simulator_endpoint_fields_must_be_nonempty_strings(field, value):
    with pytest.raises(ValueError, match=field):
        load_config(sim_profile_config(**{field: value}))


def test_simulator_transport_is_explicit():
    with pytest.raises(ValueError, match="transport"):
        load_config(sim_profile_config(transport="guessed_transport"))


@pytest.mark.parametrize("fixed_timestep_s", [0, -0.001, True, math.inf, math.nan])
def test_simulator_timestep_must_be_positive_and_finite(fixed_timestep_s):
    with pytest.raises(ValueError, match="fixed_timestep_s"):
        load_config(sim_profile_config(fixed_timestep_s=fixed_timestep_s))


@pytest.mark.parametrize("seed", [-1, 0.0, True])
def test_simulator_seed_must_be_a_non_negative_integer(seed):
    with pytest.raises(ValueError, match="seed"):
        load_config(sim_profile_config(seed=seed))


def test_simulator_version_is_optional_but_must_be_a_nonempty_string():
    assert "simulator_version" not in load_config(sim_profile_config())["simulator"]

    config = load_config(sim_profile_config(simulator_version="2.1.0post1"))
    assert config["simulator"]["simulator_version"] == "2.1.0post1"

    with pytest.raises(ValueError, match="simulator_version"):
        load_config(sim_profile_config(simulator_version=""))


def test_sim_config_does_not_claim_runtime_readiness():
    config = load_config(sim_profile_config())

    assert "adapter_ready" not in config
    assert "runtime_verified" not in config


def test_simulator_xml_path_is_resolved_relative_to_toml(tmp_path):
    path = tmp_path / "ig17.sim.toml"
    path.write_text(
        "[execution]\n"
        "profile = 'sim'\n"
        "backend = 'manufacturer_sim'\n"
        "[simulator]\n"
        "transport = 'dds'\n"
        "namespace = 'igris_c_IG17_SIM'\n"
        "domain_id = 0\n"
        "cyclonedds_xml = 'vendor/cyclonedds-sim.xml'\n"
        "lowcmd_topic = 'rt/lowcmd'\n"
        "lowstate_topic = 'rt/lowstate'\n"
        "robotstate_topic = 'rt/robotstate'\n"
        "fixed_timestep_s = 0.001\n"
        "seed = 0\n",
        encoding="utf-8",
    )

    config = load_config(path)

    assert config["simulator"]["cyclonedds_xml"] == str(
        (tmp_path / "vendor/cyclonedds-sim.xml").resolve()
    )
