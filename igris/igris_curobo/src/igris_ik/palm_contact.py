"""Robot wrist, palm-contact, and box grasp-site geometry."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

from igris_ik.assets import urdf_configuration
from igris_ik.configuration import RobotConfiguration
from igris_ik.geometry import HandPoses, Pose
from igris_ik._rigid import (
    compose_pose,
    inverse_pose,
    quaternion_angle,
    relative_pose,
    rotate_vector,
)


def _vector3(value: Sequence[float], name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (3,) or not np.isfinite(result).all():
        raise ValueError(f"{name} must contain three finite values")
    return result


def _quaternion_from_matrix(rotation: np.ndarray) -> np.ndarray:
    """Convert a proper rotation matrix to normalized wxyz."""

    matrix = np.asarray(rotation, dtype=np.float64)
    trace = float(np.trace(matrix))
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        value = np.asarray(
            [
                0.25 * scale,
                (matrix[2, 1] - matrix[1, 2]) / scale,
                (matrix[0, 2] - matrix[2, 0]) / scale,
                (matrix[1, 0] - matrix[0, 1]) / scale,
            ]
        )
    else:
        axis = int(np.argmax(np.diag(matrix)))
        indices = ((1, 2), (2, 0), (0, 1))
        first, second = indices[axis]
        scale = math.sqrt(
            1.0
            + matrix[axis, axis]
            - matrix[first, first]
            - matrix[second, second]
        ) * 2.0
        value = np.zeros(4, dtype=np.float64)
        value[0] = (matrix[second, first] - matrix[first, second]) / scale
        value[axis + 1] = 0.25 * scale
        value[first + 1] = (matrix[axis, first] + matrix[first, axis]) / scale
        value[second + 1] = (
            matrix[axis, second] + matrix[second, axis]
        ) / scale
    return value / np.linalg.norm(value)


@dataclass(frozen=True)
class FrictionClampFrame:
    """One RCV hand contact frame expressed in its hand-root frame."""

    pose: Pose
    approach_axis: np.ndarray
    palm_normal: np.ndarray
    dip_hinge_axis: np.ndarray
    finger_axis: np.ndarray

    def __post_init__(self) -> None:
        if not isinstance(self.pose, Pose):
            raise ValueError("pose must be a Pose")
        for name in (
            "approach_axis",
            "palm_normal",
            "dip_hinge_axis",
            "finger_axis",
        ):
            value = _vector3(getattr(self, name), name).copy()
            norm = float(np.linalg.norm(value))
            if norm < 1e-12:
                raise ValueError(f"{name} has zero norm")
            value /= norm
            value.setflags(write=False)
            object.__setattr__(self, name, value)


@dataclass(frozen=True)
class RcvFrictionClampFrames:
    left: FrictionClampFrame
    right: FrictionClampFrame

    @property
    def poses(self) -> HandPoses:
        return HandPoses(self.left.pose, self.right.pose)


def friction_clamp_frame_from_landmarks(
    *,
    palm_mcp: Sequence[float],
    nonthumb_dip: Sequence[float],
    dip_hinge_axis: Sequence[float],
) -> FrictionClampFrame:
    """Build a clamp frame from 1-6, 1-4, and the DIP hinge axis.

    The contact origin is the midpoint from the non-thumb MCP/palm link 1-6
    to the non-thumb DIP link 1-4.  Local +Z follows that line and local +X
    is the palm normal obtained from the DIP hinge plane.  The thumb is not
    used to define the contact frame.
    """

    palm = _vector3(palm_mcp, "palm_mcp")
    dip = _vector3(nonthumb_dip, "nonthumb_dip")
    hinge = _vector3(dip_hinge_axis, "dip_hinge_axis").copy()
    finger = dip - palm
    finger_norm = float(np.linalg.norm(finger))
    if finger_norm < 1e-12:
        raise ValueError("palm_mcp and nonthumb_dip must be distinct")
    finger /= finger_norm
    center = 0.5 * (palm + dip)
    hinge -= finger * float(hinge @ finger)
    hinge_norm = float(np.linalg.norm(hinge))
    if hinge_norm < 1e-12:
        raise ValueError("dip_hinge_axis must not be parallel to the finger axis")
    hinge /= hinge_norm
    palm_normal = np.cross(finger, hinge)
    palm_normal /= np.linalg.norm(palm_normal)
    frame_y = np.cross(finger, palm_normal)
    rotation = np.column_stack((palm_normal, frame_y, finger))
    pose = Pose(center, _quaternion_from_matrix(rotation))
    return FrictionClampFrame(
        pose=pose,
        approach_axis=palm_normal,
        palm_normal=palm_normal,
        dip_hinge_axis=hinge,
        finger_axis=finger,
    )


def rcv_friction_clamp_frames(
    urdf, configuration: RobotConfiguration
) -> RcvFrictionClampFrames:
    """Compute left/right RCV clamp frames for the supplied hand joint pose."""

    if not hasattr(urdf, "update_cfg") or not hasattr(urdf, "get_transform"):
        raise ValueError("urdf must provide update_cfg and get_transform")
    urdf.update_cfg(urdf_configuration(urdf, configuration))

    def link_pose(name: str) -> Pose:
        try:
            matrix = np.asarray(urdf.get_transform(name, "base_link"), dtype=np.float64)
        except ValueError as exc:
            raise ValueError(f"missing RCV hand link: {name}") from exc
        return Pose(matrix[:3, 3], _quaternion_from_matrix(matrix[:3, :3]))

    def frame(side: str) -> FrictionClampFrame:
        root = link_pose(f"{side}_hand_root")

        def point(suffix: str) -> np.ndarray:
            return relative_pose(
                root, link_pose(f"{side}_hand_본체1_{suffix}")
            ).position

        palm_link = relative_pose(
            root, link_pose(f"{side}_hand_본체1_6")
        )
        dip_joint_name = f"{side}_hand_dof_joint_dip"
        try:
            dip_joint = urdf.joint_map[dip_joint_name]
        except (AttributeError, KeyError) as exc:
            raise ValueError(
                f"missing RCV hand joint: {dip_joint_name}"
            ) from exc
        # yourdfpy axes are given in the joint frame. Express the DIP angular
        # axis in the hand-root frame through parent link 1-6.
        raw_dip_axis = np.asarray(dip_joint.axis, dtype=np.float64)
        dip_hinge_axis = rotate_vector(palm_link.wxyz, raw_dip_axis)
        return friction_clamp_frame_from_landmarks(
            palm_mcp=point("6"),
            nonthumb_dip=point("4"),
            dip_hinge_axis=dip_hinge_axis,
        )

    return RcvFrictionClampFrames(left=frame("l"), right=frame("r"))


@dataclass(frozen=True)
class PalmContactConfig:
    """Fixed wrist contacts and object-relative nominal grasp sites."""

    wrist_palms: HandPoses
    object_grasp_sites: HandPoses

    def __post_init__(self) -> None:
        if not isinstance(self.wrist_palms, HandPoses):
            raise ValueError("wrist_palms must be a HandPoses value")
        if not isinstance(self.object_grasp_sites, HandPoses):
            raise ValueError("object_grasp_sites must be a HandPoses value")

    @classmethod
    def for_box(
        cls,
        dimensions_m: Sequence[float],
        *,
        wrist_palms: HandPoses | None = None,
    ) -> "PalmContactConfig":
        try:
            dimensions = np.asarray(dimensions_m, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                "dimensions_m must contain three finite values"
            ) from exc
        if dimensions.shape != (3,) or not np.isfinite(dimensions).all():
            raise ValueError("dimensions_m must contain three finite values")
        if np.any(dimensions <= 0.0):
            raise ValueError("dimensions_m values must be positive")
        identity = Pose([0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0])
        contacts = wrist_palms or HandPoses(identity, identity)
        if not isinstance(contacts, HandPoses):
            raise ValueError("wrist_palms must be a HandPoses value")
        half_y = float(dimensions[1] / 2.0)
        half_angle = math.pi / 4.0
        grasp_sites = HandPoses(
            Pose(
                [0.0, half_y, 0.0],
                [math.cos(half_angle), 0.0, 0.0, -math.sin(half_angle)],
            ),
            Pose(
                [0.0, -half_y, 0.0],
                [math.cos(half_angle), 0.0, 0.0, math.sin(half_angle)],
            ),
        )
        return cls(contacts, grasp_sites)

    @classmethod
    def for_igris_rcv_box(
        cls,
        dimensions_m: Sequence[float],
        *,
        wrist_palms: HandPoses | None = None,
    ) -> "PalmContactConfig":
        """Return box contacts expressed in the IGRIS RCV hand-root frames.

        Supply ``wrist_palms`` from :func:`rcv_friction_clamp_frames` to use
        the calibrated 1-6/1-4 midpoint and DIP hinge frame.  The fallback
        retains the legacy 55 mm hand-root approximation for callers without
        the RCV hand geometry.  A side grasp adds a local pi roll so both sets
        of fingers point down.
        """
        identity = [1.0, 0.0, 0.0, 0.0]
        wrist_palms = wrist_palms or HandPoses(
            Pose([0.0, 0.0, 0.055], identity),
            Pose([0.0, 0.0, 0.055], identity),
        )
        base = cls.for_box(dimensions_m, wrist_palms=wrist_palms)
        fingers_down = Pose(
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        )
        return cls(
            wrist_palms=wrist_palms,
            object_grasp_sites=HandPoses(
                compose_pose(base.object_grasp_sites.left, fingers_down),
                compose_pose(base.object_grasp_sites.right, fingers_down),
            ),
        )


@dataclass(frozen=True)
class PalmResidual:
    position_m: float
    orientation_rad: float

    def __post_init__(self) -> None:
        for name in ("position_m", "orientation_rad"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
            object.__setattr__(self, name, value)


@dataclass(frozen=True)
class BimanualPalmResiduals:
    left: PalmResidual
    right: PalmResidual

    def __post_init__(self) -> None:
        if not isinstance(self.left, PalmResidual) or not isinstance(
            self.right, PalmResidual
        ):
            raise ValueError("left and right must be PalmResidual values")

    @property
    def max_position_m(self) -> float:
        return max(self.left.position_m, self.right.position_m)

    @property
    def max_orientation_rad(self) -> float:
        return max(self.left.orientation_rad, self.right.orientation_rad)


class PalmContactModel:
    """Convert wrist FK to physical palm frames and nominal box contacts."""

    def __init__(self, config: PalmContactConfig) -> None:
        if not isinstance(config, PalmContactConfig):
            raise ValueError("config must be a PalmContactConfig")
        self.config = config

    def palms_from_wrists(self, wrists: HandPoses) -> HandPoses:
        if not isinstance(wrists, HandPoses):
            raise ValueError("wrists must be a HandPoses value")
        return HandPoses(
            compose_pose(wrists.left, self.config.wrist_palms.left),
            compose_pose(wrists.right, self.config.wrist_palms.right),
        )

    def wrists_from_palms(self, palms: HandPoses) -> HandPoses:
        if not isinstance(palms, HandPoses):
            raise ValueError("palms must be a HandPoses value")
        return HandPoses(
            compose_pose(palms.left, inverse_pose(self.config.wrist_palms.left)),
            compose_pose(palms.right, inverse_pose(self.config.wrist_palms.right)),
        )

    def grasp_palms(self, world_object: Pose) -> HandPoses:
        if not isinstance(world_object, Pose):
            raise ValueError("world_object must be a Pose")
        return HandPoses(
            compose_pose(world_object, self.config.object_grasp_sites.left),
            compose_pose(world_object, self.config.object_grasp_sites.right),
        )

    def pregrasp_palms(
        self, world_object: Pose, *, standoff_m: float
    ) -> HandPoses:
        """Return contact-aligned palms retracted along their outward normals."""

        standoff = float(standoff_m)
        if not math.isfinite(standoff) or standoff < 0.0:
            raise ValueError("standoff_m must be finite and non-negative")
        contacts = self.grasp_palms(world_object)

        def retract(contact: Pose) -> Pose:
            inward = rotate_vector(contact.wxyz, [1.0, 0.0, 0.0])
            return Pose(contact.position - standoff * inward, contact.wxyz)

        return HandPoses(retract(contacts.left), retract(contacts.right))

    def residuals(
        self, actual_palms: HandPoses, world_object: Pose
    ) -> BimanualPalmResiduals:
        if not isinstance(actual_palms, HandPoses):
            raise ValueError("actual_palms must be a HandPoses value")
        expected = self.grasp_palms(world_object)

        def error(actual: Pose, target: Pose) -> PalmResidual:
            return PalmResidual(
                position_m=float(
                    np.linalg.norm(actual.position - target.position)
                ),
                orientation_rad=quaternion_angle(actual.wxyz, target.wxyz),
            )

        return BimanualPalmResiduals(
            error(actual_palms.left, expected.left),
            error(actual_palms.right, expected.right),
        )
