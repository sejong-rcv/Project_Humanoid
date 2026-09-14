from __future__ import annotations

from dataclasses import asdict, dataclass
import os
from pathlib import Path
from typing import Any

import yaml

from .config import RelayConfig, SimulatorRole, endpoint_for_role


@dataclass(frozen=True)
class RuntimeFiles:
    robot_yaml: Path
    cyclonedds_xml: Path
    resolved_yaml: Path
    log_dir: Path


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def prepare_worker_config(config_path: Path, *, runtime_root: Path) -> Path:
    destination = runtime_root / "relay-worker.yaml"
    _atomic_write(destination, Path(config_path).read_text(encoding="utf-8"))
    return destination


def _namespace_suffix(namespace: str) -> str:
    return namespace.removeprefix("igris_c_")


def prepare_runtime_files(config: RelayConfig, role: SimulatorRole, interface: str, *,
                          runtime_root: Path, baseline_robot: Path) -> RuntimeFiles:
    runtime_root.mkdir(parents=True, exist_ok=True)
    log_dir = runtime_root / "logs"
    log_dir.mkdir(exist_ok=True)
    try:
        robot: dict[str, Any] = yaml.safe_load(baseline_robot.read_text(encoding="utf-8"))
        cyclone = robot["igris_c"]["network"]["cyclonedds"]
    except (OSError, TypeError, KeyError, yaml.YAMLError) as exc:
        raise ValueError(f"invalid baseline robot config: {exc}") from exc
    endpoint = endpoint_for_role(config, role)
    cyclone["domain_id"] = endpoint.domain_id
    cyclone["namespace"]["suffix_policy"] = "custom"
    cyclone["namespace"]["user_suffix"] = _namespace_suffix(endpoint.namespace)
    cyclone["uri_file"] = "file:///robros/cyclonedds_docker.xml"
    if role is SimulatorRole.TARGET:
        cyclone["port"] = int(cyclone.get("port", 9000)) + 1
    robot_yaml = runtime_root / "robot_docker.yaml"
    cyclonedds_xml = runtime_root / "cyclonedds_docker.xml"
    resolved_yaml = runtime_root / "resolved-config.yaml"
    interface_xml = (
        '<NetworkInterface autodetermine="true" />'
        if interface == "auto"
        else f'<NetworkInterface name="{interface}" />'
    )
    xml = (
        "<CycloneDDS>\n"
        "  <Domain id=\"any\">\n"
        "    <General><Interfaces>"
        f"{interface_xml}"
        "</Interfaces></General>\n"
        "  </Domain>\n"
        "</CycloneDDS>\n"
    )
    resolved = {
        "role": role.value,
        "interface": interface,
        "endpoint": asdict(endpoint),
        "tow3": asdict(config.tow3),
        "target": asdict(config.target),
        "simulation": {
            "archive": str(config.simulation.archive),
            "image": config.simulation.image,
            "validation_container": config.simulation.validation_container,
            "target_container": config.simulation.target_container,
            "startup_timeout": config.simulation.startup_timeout,
        },
        "waist_hold": asdict(config.waist_hold),
        "buttons": asdict(config.buttons),
        "safety": asdict(config.safety),
    }
    _atomic_write(robot_yaml, yaml.safe_dump(robot, sort_keys=False))
    _atomic_write(cyclonedds_xml, xml)
    _atomic_write(resolved_yaml, yaml.safe_dump(resolved, sort_keys=False))
    return RuntimeFiles(robot_yaml, cyclonedds_xml, resolved_yaml, log_dir)
