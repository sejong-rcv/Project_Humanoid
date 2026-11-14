"""Read the same calibration/trim contracts and bases as Unity's UMI Trim scene."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Final, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator
from scipy.spatial.transform import Rotation

Matrix = NDArray[np.float64]
Vector3 = tuple[FiniteFloat, FiniteFloat, FiniteFloat]
Row4 = tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat]
Role = Literal["RightUMI", "LeftUMI"]
ROLES: Final[tuple[Role, Role]] = ("RightUMI", "LeftUMI")
RESOURCE: Final = "UMICalibrationTrim/umi_calibration_trim_base"
UNITY_TO_URDF: Final[Matrix] = np.array([[0., 0., 1.], [-1., 0., 0.], [0., 1., 0.]])
TRACKER_TO_UNITY: Final[Matrix] = np.diag([1., 1., -1.])


class InputError(ValueError):
    """Invalid calibration or model input, reported at the CLI boundary."""


class Record(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")


class Transform(Record):
    matrix: tuple[Row4, Row4, Row4, Row4]

    @model_validator(mode="after")
    def rigid(self) -> Transform:
        value = np.asarray(self.matrix)
        rotation = value[:3, :3]
        if not np.allclose(value[3], [0, 0, 0, 1], atol=1e-5, rtol=0):
            raise InputError("Invalid homogeneous transform row")
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=0.01, rtol=0):
            raise InputError("Calibration rotation is not orthonormal")
        if np.linalg.det(rotation) < 0.99:
            raise InputError("Calibration rotation has an invalid handedness")
        return self


class Hand(Record):
    tracker_serial: Annotated[str, Field(min_length=1)]
    end_effector_link: str
    tracker_from_ee: Transform = Field(alias="T_UMITracker_EndEffector")


class Hands(Record):
    right: Hand = Field(alias="RightUMI")
    left: Hand = Field(alias="LeftUMI")


class Calibration(Record):
    schema_version: Literal[3]
    mode: Literal["joint_right_left_umi_with_pelvis"]
    hands: Hands


class Trim(Record):
    translation_trim_m_xyz: Vector3
    rotation_trim_deg_xyz: Vector3

    @model_validator(mode="after")
    def within_unity_limits(self) -> Trim:
        if max(abs(v) for v in self.rotation_trim_deg_xyz) > 180:
            raise InputError("Rotation trim exceeds Unity's +/-180 degree limit")
        return self


ZERO_TRIM: Final = Trim(translation_trim_m_xyz=(0., 0., 0.), rotation_trim_deg_xyz=(0., 0., 0.))


class TrimFile(Record):
    schema_version: Literal[1]
    record_kind: Literal["umi_calibration_trim", "umi_calibration1_pose_trim"]
    base_resource: Literal[
        "UMICalibrationTrim/umi_calibration_trim_base",
        "Calibrations/joint_umi_calibration_clean_11-38_44-47_standard_ee_axes",
    ]
    right: Trim = Field(alias="RightUMI")
    left: Trim = Field(alias="LeftUMI")


class HomePose(Record):
    schema_name: Literal["robot_qpos_v1"] = Field(alias="schema")
    robot: Literal["igris_c"]
    qpos: dict[str, FiniteFloat]


class RobotProfile(Record):
    robot_id: Literal["igris_c"]
    qpos_streaming_relative_path: str
    urdf_streaming_relative_path: str


@dataclass(frozen=True, slots=True)
class CalibratedHand:
    role: Role
    serial: str
    ee_link: str
    base: Matrix
    trimmed: Matrix


def apply_trim(source: Matrix, trim: Trim) -> Matrix:
    """Unity loader -> tracker-local trim -> original SteamVR/URDF bases."""
    rotation = TRACKER_TO_UNITY @ source[:3, :3] @ UNITY_TO_URDF
    # Match Quaternion.LookRotation(z, y), including its orthogonalization.
    z_axis = rotation[:, 2] / np.linalg.norm(rotation[:, 2])
    x_axis = np.cross(rotation[:, 1], z_axis)
    x_axis /= np.linalg.norm(x_axis)
    rotation = np.column_stack((x_axis, np.cross(z_axis, x_axis), z_axis))
    x, y, z = trim.rotation_trim_deg_xyz
    # Unity Quaternion.Euler(x,y,z) applies Z, then X, then Y.
    delta = Rotation.from_euler("zxy", [z, x, y], degrees=True).as_matrix()
    result = np.eye(4)
    result[:3, :3] = TRACKER_TO_UNITY @ delta @ rotation @ UNITY_TO_URDF.T
    result[:3, 3] = source[:3, 3] + TRACKER_TO_UNITY @ np.asarray(trim.translation_trim_m_xyz)
    return result


def load_hands(calibration_path: Path, trim_path: Path | None) -> tuple[CalibratedHand, ...]:
    """Explicit trim paths must load successfully; never silently replace bad trim."""
    calibration = Calibration.model_validate_json(calibration_path.read_text(encoding="utf-8"))
    trims = None if trim_path is None else TrimFile.model_validate_json(
        trim_path.read_text(encoding="utf-8")
    )
    values: tuple[tuple[Role, Hand, Trim], ...] = (
        ("RightUMI", calibration.hands.right, trims.right if trims else ZERO_TRIM),
        ("LeftUMI", calibration.hands.left, trims.left if trims else ZERO_TRIM),
    )
    output: list[CalibratedHand] = []
    for role, hand, trim in values:
        expected_link = "end_effector_right" if role == "RightUMI" else "end_effector_left"
        if hand.end_effector_link != expected_link:
            raise InputError(f"{role}: expected {expected_link}, got {hand.end_effector_link}")
        source = np.asarray(hand.tracker_from_ee.matrix, dtype=np.float64)
        output.append(CalibratedHand(role, hand.tracker_serial, hand.end_effector_link,
                                     apply_trim(source, ZERO_TRIM), apply_trim(source, trim)))
    return tuple(output)
