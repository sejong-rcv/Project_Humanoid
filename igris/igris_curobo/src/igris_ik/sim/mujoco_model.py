"""Build the deterministic fixed-hand 31-axis MuJoCo derivative."""

from __future__ import annotations

from dataclasses import dataclass
import tempfile
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from igris_ik.assets import HAND_JOINT_NAMES, PACKAGE_PREFIX, description_root
from igris_ik.constants import URDF_JOINT_NAMES
from igris_ik.geometry import Pose


PELVIS_WORLD_Z = 0.89064
TIMESTEP = 1.0 / 2100.0
ACTUATOR_TORQUE_LIMITS = {
    "waist_yaw": 60.0, "waist_roll": 60.0, "waist_pitch": 60.0,
    "l_hip_pitch": 150.0, "l_hip_roll": 120.0, "l_hip_yaw": 60.0,
    "l_knee_pitch": 150.0, "l_ankle_pitch": 90.0, "l_ankle_roll": 90.0,
    "r_hip_pitch": 150.0, "r_hip_roll": 120.0, "r_hip_yaw": 60.0,
    "r_knee_pitch": 150.0, "r_ankle_pitch": 90.0, "r_ankle_roll": 90.0,
    "l_shoulder_pitch": 60.0, "l_shoulder_roll": 60.0, "l_shoulder_yaw": 60.0,
    "l_elbow_pitch": 60.0, "l_wrist_yaw": 8.0, "l_wrist_roll": 8.0,
    "l_wrist_pitch": 8.0, "r_shoulder_pitch": 60.0, "r_shoulder_roll": 60.0,
    "r_shoulder_yaw": 60.0, "r_elbow_pitch": 60.0, "r_wrist_yaw": 8.0,
    "r_wrist_roll": 8.0, "r_wrist_pitch": 8.0, "neck_yaw": 7.0,
    "neck_pitch": 7.0,
}


@dataclass(frozen=True)
class MujocoModelBundle:
    model: mujoco.MjModel
    qpos_addresses: tuple[int, ...]
    dof_addresses: tuple[int, ...]
    actuator_ids: tuple[int, ...]


def _fixed_hand_urdf(package_root: Path, output: Path) -> None:
    source = package_root / "urdf" / "igris_c_rcv_hand_pelvis.urdf"
    tree = ET.parse(source)
    robot = tree.getroot()
    for mesh in robot.findall(".//mesh"):
        filename = mesh.attrib["filename"]
        if filename.startswith(PACKAGE_PREFIX):
            mesh.set(
                "filename",
                str((package_root / filename.removeprefix(PACKAGE_PREFIX)).resolve()),
            )
    for joint in robot.findall("joint"):
        if joint.attrib.get("name") in HAND_JOINT_NAMES:
            joint.set("type", "fixed")
            limit = joint.find("limit")
            if limit is not None:
                joint.remove(limit)
    extension = ET.SubElement(robot, "mujoco")
    ET.SubElement(
        extension, "compiler", {"discardvisual": "false", "fusestatic": "false"}
    )
    ET.indent(tree, space="  ")
    tree.write(output, encoding="utf-8", xml_declaration=True)


def _find_body(root: ET.Element, name: str) -> ET.Element:
    for body in root.findall(".//body"):
        if body.attrib.get("name") == name:
            return body
    raise ValueError(f"compiled model is missing body: {name}")


def _inject_runtime_elements(root: ET.Element) -> None:
    root.set("model", "igris_c_rcv_hand_mit_fixed")
    compiler = root.find("compiler")
    if compiler is None:
        compiler = ET.Element("compiler")
        root.insert(0, compiler)
    compiler.set("balanceinertia", "true")
    for mesh in root.findall("./asset/mesh"):
        mesh.attrib.pop("content_type", None)
    option = root.find("option")
    if option is None:
        option = ET.Element("option")
        root.insert(1, option)
    option.set("timestep", f"{TIMESTEP:.12g}")
    option.set("solver", "Newton")
    option.set("iterations", "100")

    worldbody = root.find("worldbody")
    if worldbody is None:
        raise ValueError("compiled model has no worldbody")
    for geom in worldbody.findall(".//geom"):
        geom.set("contype", "0")
        geom.set("conaffinity", "1")
    worldbody.insert(
        0,
        ET.Element(
            "geom",
            {
                "name": "floor", "type": "plane", "size": "10 10 0.05",
                "rgba": "0.85 0.85 0.85 1", "condim": "3",
                "friction": "1 0.005 0.0001", "contype": "1", "conaffinity": "0",
            },
        ),
    )
    _find_body(root, "base_link").set("pos", f"0 0 {PELVIS_WORLD_Z:.8g}")
    pelvis = _find_body(root, "pelvis")
    ET.SubElement(
        pelvis, "site", {"name": "imu-pelvis-site", "pos": "0 0 0", "size": "0.01"}
    )

    old_actuator = root.find("actuator")
    if old_actuator is not None:
        root.remove(old_actuator)
    actuator = ET.SubElement(root, "actuator")
    for name in URDF_JOINT_NAMES:
        limit = ACTUATOR_TORQUE_LIMITS[name]
        ET.SubElement(
            actuator,
            "motor",
            {
                "name": name, "joint": name, "ctrllimited": "true",
                "ctrlrange": f"{-limit:g} {limit:g}",
            },
        )

    old_sensor = root.find("sensor")
    if old_sensor is not None:
        root.remove(old_sensor)
    sensor = ET.SubElement(root, "sensor")
    ET.SubElement(sensor, "gyro", {"name": "imu-pelvis-angular-velocity", "site": "imu-pelvis-site"})
    ET.SubElement(sensor, "accelerometer", {"name": "imu-pelvis-linear-acceleration", "site": "imu-pelvis-site"})
    ET.SubElement(
        sensor,
        "framequat",
        {"name": "imu-pelvis-quat", "objtype": "site", "objname": "imu-pelvis-site"},
    )


def build_fixed_hand_model(output: Path) -> Path:
    """Build deterministic MJCF at a caller-owned output path."""
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with description_root() as package_root, tempfile.TemporaryDirectory(
        prefix="igris_ik_mjcf_"
    ) as directory:
        temporary = Path(directory)
        fixed_urdf = temporary / "fixed_hand.urdf"
        compiled = temporary / "compiled.xml"
        _fixed_hand_urdf(package_root, fixed_urdf)
        model = mujoco.MjModel.from_xml_path(str(fixed_urdf))
        mujoco.mj_saveLastXML(str(compiled), model)
        tree = ET.parse(compiled)
        _inject_runtime_elements(tree.getroot())
        ET.indent(tree, space="  ")
        rendered = ET.tostring(tree.getroot(), encoding="unicode")
    output.write_text(
        f'<?xml version="1.0" encoding="utf-8"?>\n{rendered}\n', encoding="utf-8"
    )
    return output


def load_fixed_hand_model() -> MujocoModelBundle:
    """Build in temporary storage and load the fixed-hand 31-axis model."""
    with tempfile.TemporaryDirectory(prefix="igris_ik_model_") as directory:
        path = build_fixed_hand_model(Path(directory) / "model.xml")
        model = mujoco.MjModel.from_xml_path(str(path))
    qpos: list[int] = []
    dofs: list[int] = []
    actuators: list[int] = []
    for name in URDF_JOINT_NAMES:
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        actuator_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        if joint_id < 0 or actuator_id < 0:
            raise ValueError(f"model is missing joint/actuator: {name}")
        qpos.append(int(model.jnt_qposadr[joint_id]))
        dofs.append(int(model.jnt_dofadr[joint_id]))
        actuators.append(int(actuator_id))
    if (model.nq, model.nv, model.nu) != (31, 31, 31):
        raise ValueError(
            f"model must expose 31 axes: nq={model.nq}, nv={model.nv}, nu={model.nu}"
        )
    return MujocoModelBundle(model, tuple(qpos), tuple(dofs), tuple(actuators))


def _add_pose_frame(
    scene: Any,
    pose: Pose,
    length: float,
    width: float,
    *,
    pelvis_offset: bool = True,
) -> None:
    rotation_flat = np.empty(9, dtype=np.float64)
    mujoco.mju_quat2Mat(rotation_flat, pose.wxyz)
    rotation = rotation_flat.reshape(3, 3)
    origin = pose.position.copy()
    if pelvis_offset:
        origin += np.asarray([0.0, 0.0, PELVIS_WORLD_Z])
    colors = (
        np.asarray([0.95, 0.08, 0.08, 1.0], dtype=np.float32),
        np.asarray([0.08, 0.95, 0.08, 1.0], dtype=np.float32),
        np.asarray([0.08, 0.08, 0.95, 1.0], dtype=np.float32),
    )
    for axis in range(3):
        if scene.ngeom >= scene.maxgeom:
            return
        geometry = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(
            geometry, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3), np.zeros(3),
            np.eye(3).reshape(9), colors[axis],
        )
        mujoco.mjv_connector(
            geometry, mujoco.mjtGeom.mjGEOM_LINE, width,
            origin, origin + length * rotation[:, axis],
        )
        scene.ngeom += 1
