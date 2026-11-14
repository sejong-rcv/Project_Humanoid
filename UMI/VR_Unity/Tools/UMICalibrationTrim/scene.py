from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from calibration import (
    ROLES, TRACKER_TO_UNITY, UNITY_TO_URDF, CalibratedHand, HomePose, InputError, Matrix,
)


def numbers(values: Sequence[float] | Matrix) -> str:
    return " ".join(f"{value:.12g}" for value in values)


def pose_attributes(pose: Matrix) -> dict[str, str]:
    xyzw = Rotation.from_matrix(pose[:3, :3]).as_quat()
    return {"pos": numbers(pose[:3, 3]), "quat": numbers(xyzw[[3, 0, 1, 2]])}


def origin_pose(node: ET.Element) -> Matrix:
    origin = node.find("origin")
    result = np.eye(4)
    if origin is not None:
        result[:3, 3] = np.array(origin.get("xyz", "0 0 0").split(), dtype=float)
        result[:3, :3] = Rotation.from_euler(
            "xyz", np.array(origin.get("rpy", "0 0 0").split(), dtype=float)
        ).as_matrix()
    return result


def add_axes(body: ET.Element, basis: Matrix, group: int) -> None:
    alpha = "0.25" if group == 3 else "1"
    for index, color in enumerate(("1 0 0", "0 1 0", "0 0 1")):
        ET.SubElement(body, "geom", type="capsule", size="0.002",
                      fromto="0 0 0 " + numbers(basis[:, index] * 0.14),
                      rgba=color + " " + alpha, group=str(group))


@dataclass(frozen=True, slots=True)
class RobotSource:
    urdf: Path
    mesh_directory: Path
    home: HomePose


def add_robot(root: ET.Element, source: RobotSource) -> None:
    urdf = ET.parse(source.urdf).getroot()
    asset = root.find("asset")
    world = root.find("worldbody")
    if asset is None or world is None:
        raise InputError("Scene requires asset and worldbody")
    links = {link.attrib["name"]: link for link in urdf.findall("link")}
    children: dict[str, list[ET.Element]] = {}
    child_names: set[str] = set()
    for joint in urdf.findall("joint"):
        parent, child = joint.find("parent"), joint.find("child")
        if parent is None or child is None:
            raise InputError(f"Incomplete URDF joint: {joint.attrib['name']}")
        children.setdefault(parent.attrib["link"], []).append(joint)
        child_names.add(child.attrib["link"])
    roots = set(links) - child_names
    if len(roots) != 1:
        raise InputError(f"Expected one URDF root, got {sorted(roots)}")
    unknown = set(source.home.qpos) - {joint.attrib["name"] for joint in urdf.findall("joint")}
    if unknown:
        raise InputError(f"HOME qpos joints missing from URDF: {sorted(unknown)}")
    offset = np.eye(4)
    offset[2, 3] = 0.86
    queue = [(roots.pop(), world, offset)]
    visited: set[str] = set()
    while queue:
        name, parent_body, pose = queue.pop()
        if name in visited:
            raise InputError(f"Repeated URDF link: {name}")
        visited.add(name)
        body = ET.SubElement(parent_body, "body", name=name, **pose_attributes(pose))
        for index, visual in enumerate(links[name].findall("visual")):
            geometry = visual.find("geometry")
            if geometry is None:
                continue
            attrs = pose_attributes(origin_pose(visual))
            color = visual.find("material/color")
            rgba = np.array((color.get("rgba", "0.6 0.65 0.7 1")
                             if color is not None else "0.6 0.65 0.7 1").split(), dtype=float)
            if max(rgba[:3]) < 0.15:
                rgba[:3] = [0.28, 0.31, 0.36]
            attrs["rgba"] = numbers(rgba)
            mesh, sphere = geometry.find("mesh"), geometry.find("sphere")
            if mesh is not None:
                filename = Path(mesh.attrib["filename"])
                mesh_path = filename if filename.is_absolute() else source.mesh_directory / filename
                if not mesh_path.is_file():
                    raise InputError(f"URDF mesh missing: {mesh_path}")
                mesh_name = f"{name}_visual_{index}"
                ET.SubElement(asset, "mesh", name=mesh_name, file=str(mesh_path.resolve()),
                              scale=mesh.get("scale", "1 1 1"))
                ET.SubElement(body, "geom", type="mesh", mesh=mesh_name, **attrs)
            elif sphere is not None:
                ET.SubElement(body, "geom", type="sphere", size=sphere.attrib["radius"], **attrs)
            else:
                raise InputError(f"Unsupported visual geometry in {name}")
        if name in ("end_effector_left", "end_effector_right"):
            add_axes(body, UNITY_TO_URDF, 1)
            ET.SubElement(body, "site", name=name + "_EE", size="0.003", rgba="1 1 1 1")
        for joint in children.get(name, []):
            child = joint.find("child")
            if child is None:
                raise InputError("URDF joint child missing")
            motion = np.eye(4)
            value = source.home.qpos.get(joint.attrib["name"], 0.)
            axis_node = joint.find("axis")
            axis = np.array(axis_node.get("xyz", "0 0 1").split() if axis_node is not None
                            else [0, 0, 1], dtype=float)
            kind = joint.attrib["type"]
            if kind in ("revolute", "continuous"):
                motion[:3, :3] = Rotation.from_rotvec(axis / np.linalg.norm(axis) * value).as_matrix()
            elif kind == "prismatic":
                motion[:3, 3] = axis * value
            elif kind != "fixed":
                raise InputError(f"Unsupported URDF joint type: {kind}")
            queue.append((child.attrib["link"], body, origin_pose(joint) @ motion))
    if visited != set(links):
        raise InputError("URDF contains unreachable links")


def build_scene(source: RobotSource, tracker_mesh: Path) -> mujoco.MjModel:
    root = ET.Element("mujoco", model="IGRIS-C UMI calibration + trim")
    ET.SubElement(root, "compiler", angle="radian", fusestatic="false")
    ET.SubElement(root, "option", gravity="0 0 0")
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth="1200", offheight="900")
    ET.SubElement(visual, "headlight", ambient="0.45 0.45 0.45",
                  diffuse="0.55 0.55 0.55", specular="0.1 0.1 0.1")
    default = ET.SubElement(root, "default")
    ET.SubElement(default, "geom", contype="0", conaffinity="0", group="0")
    asset = ET.SubElement(root, "asset")
    ET.SubElement(asset, "texture", name="skybox", type="skybox", builtin="gradient",
                  rgb1="0.22 0.27 0.34", rgb2="0.025 0.035 0.05", width="512", height="3072")
    ET.SubElement(asset, "mesh", name="vive_tracker", file=str(tracker_mesh.resolve()))
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", pos="1 -2 3", dir="-1 2 -3", directional="true")
    ET.SubElement(world, "geom", type="plane", size="3 3 0.05", rgba="0.22 0.25 0.29 1")
    add_robot(root, source)
    for role in ROLES:
        for variant, group in (("base", 3), ("trimmed", 2)):
            body = ET.SubElement(world, "body", name=f"{role}_{variant}", mocap="true")
            color = "0.8 0.8 0.8 0.25" if variant == "base" else (
                "1 0.55 0.12 1" if role == "RightUMI" else "0.1 0.8 0.9 1"
            )
            ET.SubElement(body, "geom", type="mesh", mesh="vive_tracker", rgba=color, group=str(group))
            add_axes(body, TRACKER_TO_UNITY, group)
            if variant == "trimmed":
                ET.SubElement(body, "site", name=role + "_trimmed", size="0.002", rgba=color)
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def place_trackers(model: mujoco.MjModel, data: mujoco.MjData,
                   hands: tuple[CalibratedHand, ...]) -> None:
    mujoco.mj_forward(model, data)
    for hand in hands:
        ee_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, hand.ee_link)
        if ee_id < 0:
            raise InputError(f"Robot EE body missing: {hand.ee_link}")
        world_ee = np.eye(4)
        world_ee[:3, :3] = data.xmat[ee_id].reshape(3, 3)
        world_ee[:3, 3] = data.xpos[ee_id]
        for variant, calibration in (("base", hand.base), ("trimmed", hand.trimmed)):
            tracker = world_ee @ np.linalg.inv(calibration)
            body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{hand.role}_{variant}")
            mocap_id = int(model.body_mocapid[body_id])
            data.mocap_pos[mocap_id] = tracker[:3, 3]
            xyzw = Rotation.from_matrix(tracker[:3, :3]).as_quat()
            data.mocap_quat[mocap_id] = xyzw[[3, 0, 1, 2]]
    mujoco.mj_forward(model, data)
