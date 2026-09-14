"""cuRobo robot model for IGRIS-C: YAML/URDF patching, kinematics, solver factory."""

from __future__ import annotations

import copy
from importlib.resources import files
import math
from pathlib import Path
import tempfile
from typing import Mapping, Sequence
import xml.etree.ElementTree as ET

import numpy as np
import yaml

from igris_ik.assets import load_default_pose, freeze_hand_joints
from igris_ik.constants import URDF_JOINT_NAMES
from igris_ik.ik_config import WAIST_JOINTS, IKConfig
from igris_ik.vendor_limits import add_coupled_limits

ARM_JOINT_PREFIXES = ("l_shoulder", "l_elbow", "l_wrist", "r_shoulder", "r_elbow", "r_wrist")
NECK_JOINTS = ("neck_yaw", "neck_pitch")


def data_root() -> Path:
    return Path(str(files("igris_ik") / "data"))


def source_urdf() -> Path:
    return data_root() / "igris_c_description" / "urdf" / "igris_c_rcv_hand_pelvis.urdf"


def model_yaml() -> Path:
    return data_root() / "curobo" / "igris_c_rcv_hand_pelvis.yml"


def _joint_group(name: str) -> str | None:
    if name in WAIST_JOINTS:
        return "waist"
    if name.startswith(ARM_JOINT_PREFIXES):
        return "arm"
    if name in NECK_JOINTS:
        return "neck"
    return None


def write_patched_urdf(config: IKConfig, out_path: Path) -> Path:
    """Copy URDF joint bounds, intersecting the configured waist operating range."""
    tree = ET.parse(source_urdf())
    freeze_hand_joints(tree.getroot())
    for joint in tree.getroot().findall("joint"):
        name = joint.get("name")
        limit = joint.find("limit")
        if limit is None:
            continue
        if name in config.waist_limits_deg:
            lower, upper = config.waist_limits_deg[name]
            lower = max(math.radians(lower), float(limit.get('lower')))
            upper = min(math.radians(upper), float(limit.get('upper')))
            if lower >= upper:
                raise ValueError(f'{name}: configured and URDF joint limits do not overlap')
            limit.set('lower', repr(lower))
            limit.set('upper', repr(upper))
        group = _joint_group(name)
        if group is not None:
            limit.set("velocity", repr(float(config.velocity_limit_rad_s[group])))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tree.write(out_path, encoding="utf-8", xml_declaration=True)
    return out_path


def _null_space_weights(config: IKConfig, cspace: dict) -> list[float]:
    """Per-joint regularization weights over the YAML cspace joint order.

    cuRobo validates this list against ``cspace.default_joint_position`` (all 31 axes) and
    reindexes it to the active joints itself, so locked leg joints keep their packaged value.
    """
    weights = [float(value) for value in cspace["null_space_weight"]]
    for index, name in enumerate(cspace["joint_names"]):
        if name in WAIST_JOINTS:
            weights[index] = float(config.null_space_weight[name])
            continue
        group = _joint_group(name)
        if group is not None:
            weights[index] = float(config.null_space_weight[group])
    return weights


def build_robot_dict(
    config: IKConfig,
    urdf_path: Path,
    *,
    active_joints: Sequence[str] | None = None,
    tool_frames: Sequence[str] | None = None,
) -> dict:
    """Load the packaged cuRobo model and resolve the runtime paths and config-driven fields.

    ``active_joints`` names the only joints cuRobo may move; everything else is locked at the
    package default pose, superseding the packaged leg locks and the waist/neck modes. With
    ``tool_frames`` a caller can solve for other links than the packaged wrist connectors.
    """
    with model_yaml().open("r", encoding="utf-8") as stream:
        doc = yaml.safe_load(stream)
    k = doc["kinematics"]
    k["urdf_path"] = str(Path(urdf_path).resolve())
    k["asset_root_path"] = str(data_root())
    k["self_collision_buffer"] = {
        name: float(config.self_collision_buffer_m) for name in k["collision_link_names"]
    }
    k["cspace"]["null_space_weight"] = _null_space_weights(config, k["cspace"])
    default = load_default_pose().to_dict()
    # The builder wrote a generic retract posture, not the IGRIS-C default pose: arms folded
    # (l_shoulder_roll 1.4835 rad vs 0.1131) and legs up to 1.02 rad away from the very
    # lock_joints values that freeze them (l_hip_roll 1.0123 vs -0.0109). cuRobo reads this as
    # the robot's default/retract state, so replace it with the package pose in cspace order.
    k["cspace"]["default_joint_position"] = [
        float(default[name]) for name in k["cspace"]["joint_names"]
    ]
    if active_joints is not None:
        active = set(active_joints)
        lock = {name: float(default[name]) for name in URDF_JOINT_NAMES if name not in active}
    else:
        lock = dict(k.get("lock_joints") or {})
        if config.waist_mode == "fixed":
            for name in WAIST_JOINTS:
                lock[name] = float(default[name])
        if config.neck_mode == "fixed":
            # Same deal as the legs: locked here means the SDK input value passes through untouched.
            for name in NECK_JOINTS:
                lock[name] = float(default[name])
    k["lock_joints"] = lock
    if tool_frames is not None:
        k["tool_frames"] = list(tool_frames)
    if config.base_link == "torso":
        # The solver starts above all waist joints. Full-body command collision
        # is checked separately; lower-body posture cannot change the arm cost.
        joints = ET.parse(urdf_path).getroot().findall("joint")
        links = {"torso"}
        while True:
            children = {j.find("child").get("link") for j in joints
                        if j.find("parent").get("link") in links}
            if children <= links:
                break
            links |= children
        names = {j.get("name") for j in joints if j.find("parent").get("link") in links}
        k["base_link"] = "torso"
        for field in ("collision_link_names", "mesh_link_names"):
            k[field] = [name for name in k[field] if name in links]
        for field in ("collision_spheres", "self_collision_buffer"):
            k[field] = {name: value for name, value in k[field].items() if name in links}
        k["self_collision_ignore"] = {name: [v for v in values if v in links]
                                      for name, values in k["self_collision_ignore"].items() if name in links}
        order = [i for i, name in enumerate(k["cspace"]["joint_names"]) if name in names]
        k["cspace"] = {name: [value[i] for i in order] if isinstance(value, list) else value
                       for name, value in k["cspace"].items()}
        k["lock_joints"] = {name: value for name, value in lock.items() if name in names}
    return doc


class RobotModel:
    """Owns the patched URDF, the cuRobo robot dict, and a kinematics instance for FK."""

    def __init__(
        self,
        config: IKConfig,
        *,
        active_joints: Sequence[str] | None = None,
        tool_frames: Sequence[str] | None = None,
    ) -> None:
        from curobo.kinematics import Kinematics, KinematicsCfg
        from curobo.types import DeviceCfg

        self.config = config
        self._tmpdir = tempfile.TemporaryDirectory(prefix="igris_ik_")
        self.urdf_path = write_patched_urdf(
            config, Path(self._tmpdir.name) / "igris_c_rcv_hand_pelvis_ik.urdf"
        )
        self.robot_dict = build_robot_dict(
            config, self.urdf_path, active_joints=active_joints, tool_frames=tool_frames
        )
        self.device_cfg = DeviceCfg(device=config.device)
        self._kinematics = Kinematics(
            KinematicsCfg.from_robot_yaml_file(
                copy.deepcopy(self.robot_dict), device_cfg=self.device_cfg
            )
        )
        self.active_joint_names: tuple[str, ...] = tuple(self._kinematics.joint_names)
        self.tool_frames: tuple[str, ...] = tuple(self._kinematics.tool_frames)
        self.locked_joint_values: dict[str, float] = dict(self.robot_dict["kinematics"]["lock_joints"])
        self._lock_origins = {}
        self._joint_offsets = np.zeros(len(URDF_JOINT_NAMES))
        self._active_offset_links = {}
        self._base_joint_offset_map = self._kinematics.config.kinematics_config.joint_offset_map.clone()
        from scipy.spatial.transform import Rotation
        for joint in ET.parse(self.urdf_path).getroot().findall("joint"):
            name = joint.get("name")
            if name in self.active_joint_names:
                self._active_offset_links[name] = self._kinematics.config.kinematics_config.link_name_to_idx_map[joint.find("child").get("link")]
            if name not in self.locked_joint_values:
                continue
            if joint.get("type") not in ("revolute", "continuous") or joint.find("mimic") is not None:
                raise ValueError(f"IGRIS lock update requires an independent revolute joint: {name}")
            origin, axis = joint.find("origin"), joint.find("axis")
            transform = np.eye(4)
            transform[:3, :3] = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy", "0 0 0") if origin is not None else "0 0 0", sep=" ")).as_matrix()
            transform[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0") if origin is not None else "0 0 0", sep=" ")
            direction = np.fromstring(axis.get("xyz") if axis is not None else "1 0 0", sep=" ")
            self._lock_origins[name] = (joint.find("child").get("link"), transform, direction / np.linalg.norm(direction))
        limits = self._kinematics.get_joint_limits()
        self._lower = limits.position[0].detach().cpu().numpy().astype(np.float64)
        self._upper = limits.position[1].detach().cpu().numpy().astype(np.float64)
        self._full_kinematics = None

    def relock(self, values: Mapping[str, float], *, solvers=(), joint_offsets=None):
        """Move locked joints to new values and return the fresh ``KinematicsParams``.

        Update the locked joints' parent-to-child transforms from the cached URDF origins.
        Rebuilding KinematicsCfg here takes ~250 ms and trips the live reference watchdog.
        Copy the changed transforms into all solver rollouts without rebuilding the model.
        """
        import torch
        from scipy.spatial.transform import Rotation

        lock = self.robot_dict["kinematics"]["lock_joints"]
        for name in values:
            if name not in lock:
                raise ValueError(f"{name} is not a locked joint")
            if not math.isfinite(float(values[name])):
                raise ValueError(f"{name} must be finite")
        if joint_offsets is not None:
            offsets = np.asarray(joint_offsets, dtype=np.float64)
            if offsets.shape != (len(URDF_JOINT_NAMES),) or not np.isfinite(offsets).all():
                raise ValueError("joint_offsets must contain 31 finite angles in SDK order")
            self._joint_offsets = offsets.copy()
        new = self._kinematics.config.kinematics_config.clone()
        offset_map = self._base_joint_offset_map.clone()
        for name, index in self._active_offset_links.items():
            offset_map[2*index+1] += offset_map[2*index] * self._joint_offsets[URDF_JOINT_NAMES.index(name)]
        new.joint_offset_map.copy_(offset_map)
        for name, value in values.items():
            lock[name] = float(value)
            child, origin, axis = self._lock_origins[name]
            transform = origin.copy()
            transform[:3, :3] = origin[:3, :3] @ Rotation.from_rotvec(axis * (value + self._joint_offsets[URDF_JOINT_NAMES.index(name)])).as_matrix()
            index = new.link_name_to_idx_map[child]
            new.fixed_transforms[index].copy_(torch.as_tensor(transform[:3], device=new.fixed_transforms.device, dtype=new.fixed_transforms.dtype))
        jointstate = new.lock_jointstate
        jointstate.position.copy_(torch.as_tensor([lock[name] for name in jointstate.joint_names], device=jointstate.position.device, dtype=jointstate.position.dtype))
        self._kinematics.update_kinematics_config(new)
        self.locked_joint_values = dict(lock)
        seen = set()
        for solver in solvers:
            for rollout in solver.get_all_rollout_instances(include_optimizer_rollouts=True):
                robot_model = rollout.transition_model.robot_model
                key = id(robot_model.config.kinematics_config)
                if key not in seen:
                    seen.add(key)
                    robot_model.update_kinematics_config(new)
        return new

    def joint_limits(self) -> tuple[np.ndarray, np.ndarray]:
        return self._lower.copy(), self._upper.copy()

    def _tool_poses(self, kinematics, q_row: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        import torch

        q = torch.as_tensor(
            np.asarray(q_row, dtype=np.float32).reshape(1, -1), device=self.device_cfg.device
        )
        pose = kinematics.get_link_poses(q, list(self.tool_frames))
        position = pose.position[0].detach().cpu().numpy().astype(np.float64)
        quaternion = pose.quaternion[0].detach().cpu().numpy().astype(np.float64)
        return {
            name: (position[i].copy(), quaternion[i].copy())
            for i, name in enumerate(self.tool_frames)
        }

    def forward(self, q_active: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        return self._tool_poses(self._kinematics, q_active)

    def _all_joints_kinematics(self):
        """Kinematics with nothing locked, so every one of the 31 body joints is active."""
        if self._full_kinematics is None:
            from curobo.kinematics import Kinematics, KinematicsCfg

            # Full SDK limits and display FK remain independent of the solver root.
            from dataclasses import replace
            full = build_robot_dict(replace(self.config, base_link="base_link"), self.urdf_path,
                                    tool_frames=self.tool_frames)
            full["kinematics"]["lock_joints"] = {}
            self._full_kinematics = Kinematics(
                KinematicsCfg.from_robot_yaml_file(full, device_cfg=self.device_cfg)
            )
            self._full_order = [
                URDF_JOINT_NAMES.index(name) for name in self._full_kinematics.joint_names
            ]
            if len(self._full_order) != len(URDF_JOINT_NAMES):
                raise RuntimeError(
                    "unlocked cuRobo kinematics has "
                    f"{len(self._full_order)} joints, expected {len(URDF_JOINT_NAMES)}"
                )
        return self._full_kinematics

    def forward_full(self, q_sdk: Sequence[float]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """FK of the tool frames from the full 31-axis SDK pose, independent of the lock values."""
        kinematics = self._all_joints_kinematics()
        return self._tool_poses(kinematics, (np.asarray(q_sdk) + self._joint_offsets)[self._full_order])

    def full_joint_limits(self) -> tuple[np.ndarray, np.ndarray]:
        """Position limits of all 31 body joints in SDK order (waist from the patched URDF)."""
        limits = self._all_joints_kinematics().get_joint_limits()
        lower = np.empty(len(URDF_JOINT_NAMES), dtype=np.float64)
        upper = np.empty(len(URDF_JOINT_NAMES), dtype=np.float64)
        lower[self._full_order] = limits.position[0].detach().cpu().numpy()
        upper[self._full_order] = limits.position[1].detach().cpu().numpy()
        return lower, upper

    def make_ik_solver(
        self,
        *,
        num_seeds: int,
        optimizer_configs: list,
        optimization_dt: float | None,
        override_optimizer_num_iters: dict,
        velocity_regularization_weight: float | None,
        use_lm_seed: bool,
        exit_early: bool,
    ):
        from curobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg

        cfg = InverseKinematicsCfg.create(
            robot=copy.deepcopy(self.robot_dict),
            optimizer_configs=optimizer_configs,
            num_seeds=num_seeds,
            self_collision_check=self.config.self_collision_check,
            scene_model=self.config.scene_model,
            optimization_dt=optimization_dt,
            override_optimizer_num_iters=override_optimizer_num_iters,
            device_cfg=self.device_cfg,
            load_collision_spheres=True,  # never False: leg links would be pruned and leg lock_joints fail
            velocity_regularization_weight=velocity_regularization_weight,
            success_requires_convergence=False,
        )
        # IKSolverCfg.create() does not take these two; the solver reads them off cfg
        # (use_lm_seed gates the LM seed solver built in InverseKinematics.__init__),
        # so they must be set on cfg before construction.
        cfg.use_lm_seed = use_lm_seed
        cfg.exit_early = exit_early
        solver = InverseKinematics(cfg)
        add_coupled_limits(solver)
        return solver
