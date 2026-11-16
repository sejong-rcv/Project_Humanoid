"""Read-only core LowState IMU -> the existing QP model's base axes.

R_A_B maps B coordinates into A. Raw LowState quaternion is R_W_I (wxyz).
The legacy SDK mounting assumption is R_T_I = Ry(+pi/2), NOT an IMU in
the pelvis. Require the caller to select the mounting rotation explicitly.
No DDS, websocket, core backend, or robot command is created here.
"""
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from igris_pyroki.bimanual_virtual_object import rotate_vector_wxyz
from igris_pyroki.palm_horizontal import unit_vector


LEGACY_TORSO_IMU_WXYZ = (np.sqrt(0.5), 0., np.sqrt(0.5), 0.)


def rotation_matrix(wxyz):
    q = np.asarray(wxyz, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-12:
        raise ValueError("finite nonzero wxyz quaternion required")
    q = q / np.linalg.norm(q)
    return np.column_stack([rotate_vector_wxyz(q, v) for v in np.eye(3)])


def pelvis_to_torso_rotation(q31):
    """URDF chain: Ry(-pitch) Rx(-roll) Rz(-yaw), SDK q[:3]=yaw,roll,pitch."""
    q = np.asarray(q31, dtype=float)
    if q.shape != (31,) or not np.isfinite(q).all():
        raise ValueError("finite SDK q31 required (use joint_q, not motor_q)")
    result = np.eye(3)
    for index, axis in ((2, [0., -1., 0.]), (1, [-1., 0., 0.]), (0, [0., 0., -1.])):
        half = q[index] / 2
        result = result @ rotation_matrix(np.r_[np.cos(half), np.sin(half) * np.asarray(axis)])
    return result


@dataclass(frozen=True)
class IgrisGravityAdapter:
    torso_to_imu_wxyz: tuple[float, float, float, float]
    max_lowstate_age_s: float = 0.5

    def __post_init__(self):
        rotation_matrix(self.torso_to_imu_wxyz)
        if not np.isfinite(self.max_lowstate_age_s) or self.max_lowstate_age_s <= 0:
            raise ValueError("positive finite LowState age limit required")

    def from_snapshot(self, snapshot: Mapping, *, qp_q31):
        """Consume a fresh Robot.status() taken for THIS update, no cache.

        Recover measured pelvis gravity, then re-express it in the existing
        frozen-waist QP model. If model and measured waist match, Q=P. This
        is necessary because the TOW3 integration overwrites output waist yaw
        after arm QP; changing its joint/FK convention is outside this task.
        """
        if not isinstance(snapshot, Mapping):
            raise ValueError("IGRIS LowState snapshot required")
        ages = snapshot.get("ages_s")
        if not isinstance(ages, Mapping):
            raise ValueError("IGRIS LowState age metadata required")
        age = ages.get("lowstate")
        if age is None or not np.isfinite(age) or not 0 <= age <= self.max_lowstate_age_s:
            raise ValueError("fresh IGRIS LowState gravity required")
        R_W_I = rotation_matrix(snapshot.get("imu_quaternion"))
        R_T_I = rotation_matrix(self.torso_to_imu_wxyz)
        R_P_T = pelvis_to_torso_rotation(snapshot.get("joint_q"))
        g_P = R_P_T @ R_T_I @ R_W_I.T @ np.array([0., 0., -1.])
        R_Q_P = pelvis_to_torso_rotation(qp_q31) @ R_P_T.T
        return unit_vector(R_Q_P @ g_P, "gravity_qp")
