from xml.etree import ElementTree

import yaml

from tow3_relay.config import SimulatorRole
from tow3_relay.runtime_files import prepare_runtime_files


def test_generated_robot_uses_tow3_endpoint_for_validation(tmp_path, config, baseline_robot):
    files = prepare_runtime_files(config, SimulatorRole.VALIDATION, "enx00051bc1636f",
                                  runtime_root=tmp_path / "validation", baseline_robot=baseline_robot)
    robot = yaml.safe_load(files.robot_yaml.read_text())
    network = robot["igris_c"]["network"]["cyclonedds"]
    assert network["domain_id"] == 0
    assert network["namespace"]["user_suffix"] == "IG17"
    assert network["uri_file"] == "file:///robros/cyclonedds_docker.xml"


def test_generated_robot_uses_target_endpoint_for_target(tmp_path, config, baseline_robot):
    files = prepare_runtime_files(config, SimulatorRole.TARGET, "enx00051bc1636f",
                                  runtime_root=tmp_path / "target", baseline_robot=baseline_robot)
    robot = yaml.safe_load(files.robot_yaml.read_text())
    network = robot["igris_c"]["network"]["cyclonedds"]
    assert network["domain_id"] == 42
    assert network["namespace"]["user_suffix"] == "IG17_sim"
    assert network["uri_file"] == "file:///robros/cyclonedds_docker.xml"


def test_generated_runtime_files_use_official_docker_filenames_and_interface(tmp_path, config, baseline_robot):
    files = prepare_runtime_files(config, SimulatorRole.TARGET, "enx00051bc1636f",
                                  runtime_root=tmp_path / "run", baseline_robot=baseline_robot)
    assert files.robot_yaml.name == "robot_docker.yaml"
    assert files.cyclonedds_xml.name == "cyclonedds_docker.xml"
    assert files.resolved_yaml.name == "resolved-config.yaml"
    assert files.log_dir.is_dir()
    root = ElementTree.parse(files.cyclonedds_xml).getroot()
    assert root.find(".//NetworkInterface").attrib == {"name": "enx00051bc1636f"}


def test_generated_robot_preserves_selected_rcv_hand_model_paths(tmp_path, config, baseline_robot):
    baseline = yaml.safe_load(baseline_robot.read_text())
    baseline["igris_c"]["description"] = {
        "urdf": {"robot_model_path": "/igris/igris_c_description_public/urdf/igris_c_rcv_hand_ctrl.urdf"},
        "mujoco": {"robot_model_path": "/igris/sim_local/igris_c_v2_rcv_hand.xml", "fixed": "false"},
    }
    baseline_robot.write_text(yaml.safe_dump(baseline), encoding="utf-8")

    files = prepare_runtime_files(config, SimulatorRole.VALIDATION, "auto",
                                  runtime_root=tmp_path / "run", baseline_robot=baseline_robot)

    description = yaml.safe_load(files.robot_yaml.read_text())["igris_c"]["description"]
    assert description["urdf"]["robot_model_path"] == "/igris/igris_c_description_public/urdf/igris_c_rcv_hand_ctrl.urdf"
    assert description["mujoco"]["robot_model_path"] == "/igris/sim_local/igris_c_v2_rcv_hand.xml"


def test_role_configs_use_distinct_tcp_ports_with_host_networking(tmp_path, config, baseline_robot):
    baseline = yaml.safe_load(baseline_robot.read_text())
    baseline["igris_c"]["network"]["cyclonedds"]["port"] = 9000
    baseline_robot.write_text(yaml.safe_dump(baseline), encoding="utf-8")

    validation = prepare_runtime_files(config, SimulatorRole.VALIDATION, "auto",
                                       runtime_root=tmp_path / "validation",
                                       baseline_robot=baseline_robot)
    target = prepare_runtime_files(config, SimulatorRole.TARGET, "auto",
                                   runtime_root=tmp_path / "target",
                                   baseline_robot=baseline_robot)

    validation_port = yaml.safe_load(validation.robot_yaml.read_text())["igris_c"]["network"]["cyclonedds"]["port"]
    target_port = yaml.safe_load(target.robot_yaml.read_text())["igris_c"]["network"]["cyclonedds"]["port"]
    assert validation_port == 9000
    assert target_port == 9001


def test_auto_interface_uses_cyclonedds_autodetection(tmp_path, config, baseline_robot):
    files = prepare_runtime_files(config, SimulatorRole.VALIDATION, "auto",
                                  runtime_root=tmp_path / "run", baseline_robot=baseline_robot)

    root = ElementTree.parse(files.cyclonedds_xml).getroot()

    assert root.find(".//NetworkInterface").attrib == {"autodetermine": "true"}


def test_resolved_config_records_selected_role_endpoint(tmp_path, config, baseline_robot):
    files = prepare_runtime_files(config, SimulatorRole.TARGET, "eth9",
                                  runtime_root=tmp_path / "target", baseline_robot=baseline_robot)
    resolved = yaml.safe_load(files.resolved_yaml.read_text())
    assert resolved["role"] == "target"
    assert resolved["interface"] == "eth9"
    assert resolved["endpoint"] == {"domain_id": 42, "namespace": "igris_c_IG17_sim"}


def test_generating_one_role_does_not_mutate_another_roles_endpoint(tmp_path, config, baseline_robot):
    validation = prepare_runtime_files(config, SimulatorRole.VALIDATION, "eth9",
                                       runtime_root=tmp_path / "validation", baseline_robot=baseline_robot)
    target = prepare_runtime_files(config, SimulatorRole.TARGET, "eth9",
                                   runtime_root=tmp_path / "target", baseline_robot=baseline_robot)
    validation_robot = yaml.safe_load(validation.robot_yaml.read_text())
    target_robot = yaml.safe_load(target.robot_yaml.read_text())
    assert validation_robot["igris_c"]["network"]["cyclonedds"]["domain_id"] == 0
    assert target_robot["igris_c"]["network"]["cyclonedds"]["domain_id"] == 42
