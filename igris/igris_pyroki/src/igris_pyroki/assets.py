"""Packaged IGRIS-C RCV description and canonical pose loading."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from importlib.resources import as_file, files
import json
import math
from pathlib import Path
from types import MappingProxyType
from typing import Iterator, Mapping
import xml.etree.ElementTree as ET

from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.constants import URDF_JOINT_NAMES


PACKAGE_PREFIX = "package://igris_c_description/"
HAND_JOINT_NAMES = (
    "l_hand_dof_joint_cmc",
    "l_hand_dof_joint_mcp_thumb",
    "l_hand_dof_joint_mcp",
    "l_hand_dof_joint_dip",
    "r_hand_dof_joint_cmc",
    "r_hand_dof_joint_mcp_thumb",
    "r_hand_dof_joint_mcp",
    "r_hand_dof_joint_dip",
)
# The manufacturer calls this thumb actuator the thumb DIP.  The supplied
# RCV URDF names it ``*_hand_dof_joint_mcp_thumb`` (indices 1 and 5 here).
DEFAULT_HAND_Q = (
    0.0,
    math.radians(-48.0),
    0.0,
    0.0,
    0.0,
    math.radians(-48.0),
    0.0,
    0.0,
)


@dataclass(frozen=True)
class UrdfValidation:
    body_joint_names: tuple[str, ...]
    hand_joint_names: tuple[str, ...]
    joint_limits: Mapping[str, tuple[float, float]]
    missing_meshes: tuple[str, ...]
    mesh_reference_count: int
    stl_file_count: int


@contextmanager
def description_root() -> Iterator[Path]:
    """Yield a filesystem path for the complete packaged ROS description."""
    resource = files("igris_pyroki") / "data" / "igris_c_description"
    with as_file(resource) as path:
        yield Path(path)


@contextmanager
def urdf_path() -> Iterator[Path]:
    """Yield the packaged RCV pelvis URDF and keep its mesh tree available."""
    with description_root() as root:
        yield root / "urdf" / "igris_c_rcv_hand_pelvis.urdf"


def validate_urdf() -> UrdfValidation:
    """Validate topology, body limits, and all package mesh references."""
    with description_root() as package_root:
        path = package_root / "urdf" / "igris_c_rcv_hand_pelvis.urdf"
        root = ET.parse(path).getroot()
        actuated = tuple(
            joint.attrib["name"]
            for joint in root.findall("joint")
            if joint.attrib.get("type") != "fixed"
        )
        if len(actuated) != len(set(actuated)):
            raise ValueError("URDF contains duplicate actuated joint names")
        expected_body = set(URDF_JOINT_NAMES)
        expected_hand = set(HAND_JOINT_NAMES)
        actual = set(actuated)
        if actual != expected_body | expected_hand:
            missing = sorted((expected_body | expected_hand) - actual)
            extra = sorted(actual - (expected_body | expected_hand))
            raise ValueError(f"unexpected actuated joints: missing={missing}, extra={extra}")

        limits: dict[str, tuple[float, float]] = {}
        for joint in root.findall("joint"):
            name = joint.attrib["name"]
            if name not in expected_body:
                continue
            limit = joint.find("limit")
            if limit is None or limit.get("lower") is None or limit.get("upper") is None:
                raise ValueError(f"body joint has no finite limits: {name}")
            lower = float(limit.attrib["lower"])
            upper = float(limit.attrib["upper"])
            if not math.isfinite(lower) or not math.isfinite(upper) or lower >= upper:
                raise ValueError(f"invalid body joint limits: {name}")
            limits[name] = (lower, upper)

        meshes = list(root.findall(".//mesh"))
        missing_meshes: set[str] = set()
        for mesh in meshes:
            filename = mesh.attrib["filename"]
            if filename.startswith(PACKAGE_PREFIX):
                resolved = package_root / filename.removeprefix(PACKAGE_PREFIX)
            else:
                candidate = Path(filename)
                resolved = candidate if candidate.is_absolute() else path.parent / candidate
            if not resolved.is_file():
                missing_meshes.add(filename)
        return UrdfValidation(
            body_joint_names=tuple(URDF_JOINT_NAMES),
            hand_joint_names=HAND_JOINT_NAMES,
            joint_limits=MappingProxyType(limits),
            missing_meshes=tuple(sorted(missing_meshes)),
            mesh_reference_count=len(meshes),
            stl_file_count=sum(1 for path in package_root.rglob("*.stl") if path.is_file()),
        )


def load_default_pose() -> RobotConfiguration:
    """Load the canonical 31-axis pose after strict limit validation."""
    resource = files("igris_pyroki") / "data" / "default_pose.json"
    raw = json.loads(resource.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("default pose must be a joint-name mapping")
    configuration = RobotConfiguration.from_dict(raw)
    validation = validate_urdf()
    for name, value in configuration.to_dict().items():
        lower, upper = validation.joint_limits[name]
        if value < lower or value > upper:
            raise ValueError(f"default pose outside limits: {name}={value}")
    return configuration
