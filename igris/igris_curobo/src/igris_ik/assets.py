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

from igris_ik.configuration import RobotConfiguration
from igris_ik.constants import URDF_JOINT_NAMES


PACKAGE_PREFIX = "package://igris_c_description/"
HAND_TOOL_FRAMES = ("end_effector_left", "end_effector_right")
WRIST_FRAMES = ("l_wrist_connector", "r_wrist_connector")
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

# Fixed box-contact posture: 10-degree MCP bend; retract the thumb.
FIXED_HAND_JOINT_VALUES = {
    f"{side}_hand_dof_joint_{joint}": math.radians(degrees)
    for side in ("l", "r")
    for joint, degrees in (("mcp", 10), ("dip", 0), ("cmc", -60), ("mcp_thumb", -60))
}


def freeze_hand_joints(robot: ET.Element) -> None:
    """Bake the fixed finger angles into URDF origins, retaining 31 command axes."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    for joint in robot.findall("joint"):
        if joint.get("name") not in FIXED_HAND_JOINT_VALUES:
            continue
        origin = joint.find("origin")
        rotation = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" "))
        axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
        rotation *= Rotation.from_rotvec(axis * FIXED_HAND_JOINT_VALUES[joint.get("name")])
        origin.set("rpy", " ".join(map(str, rotation.as_euler("xyz"))))
        joint.set("type", "fixed")
        for tag in ("limit", "mimic"):
            element = joint.find(tag)
            if element is not None:
                joint.remove(element)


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
    resource = files("igris_ik") / "data" / "igris_c_description"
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
        for tag in ("link", "joint"):
            names = [element.get("name") for element in root.findall(tag)]
            if len(names) != len(set(names)):
                raise ValueError(f"URDF contains duplicate {tag} names")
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


def load_visual_urdf(*, load_meshes: bool = False):
    """Load the packaged RCV URDF with yourdfpy for kinematic or visual rendering."""
    import yourdfpy

    with description_root() as package_root:
        path = package_root / "urdf" / "igris_c_rcv_hand_pelvis.urdf"

        def filename_handler(fname: str) -> str:
            if fname.startswith(PACKAGE_PREFIX):
                return str(package_root / fname.removeprefix(PACKAGE_PREFIX))
            return yourdfpy.filename_handler_magic(fname, dir=path.parent)

        options: dict[str, object] = {
            "filename_handler": filename_handler,
            "load_meshes": load_meshes,
            "load_collision_meshes": False,
        }
        if load_meshes:
            options["build_scene_graph"] = True
        urdf = yourdfpy.URDF.load(path, **options)

    # The distal finger joints are mimic joints in the description; make them plain
    # revolute so every actuated joint carries a value in the visualization config.
    for name in ("l_hand_dof_joint_dip", "r_hand_dof_joint_dip"):
        joint = urdf.joint_map[name]
        joint.type = "revolute"
        joint.limit = yourdfpy.Limit(effort=10.0, velocity=1.0, lower=-math.pi, upper=math.pi)
    return urdf


def urdf_configuration(urdf, configuration: RobotConfiguration) -> list[float]:
    """Order a 31-axis configuration with the shared fixed finger posture."""
    values = {**FIXED_HAND_JOINT_VALUES, **configuration.to_dict()}
    return [float(values.get(name, 0.0)) for name in urdf.actuated_joint_names]


def hand_tool_transforms():
    """Wrist -> URDF end-effector transforms with the shared fixed hand posture."""
    urdf = load_visual_urdf()
    urdf.update_cfg(FIXED_HAND_JOINT_VALUES)
    return tuple(urdf.get_transform(tool, wrist).copy()
                 for tool, wrist in zip(HAND_TOOL_FRAMES, WRIST_FRAMES, strict=True))


def load_default_pose() -> RobotConfiguration:
    """Load the canonical 31-axis pose after strict limit validation."""
    resource = files("igris_ik") / "data" / "default_pose.json"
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
