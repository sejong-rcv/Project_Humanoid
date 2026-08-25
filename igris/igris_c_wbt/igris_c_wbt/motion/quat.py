"""xyzw 쿼터니언 torch 헬퍼 (Isaac Lab 3.0 규약). sim 비의존 — 테스트·NPZ 파생·관측 공식이 공유한다."""
from __future__ import annotations

import torch


def quat_conj(q):
    return torch.cat([-q[..., :3], q[..., 3:4]], dim=-1)


def quat_inv(q):
    return quat_conj(q) / (q * q).sum(-1, keepdim=True).clamp_min(1e-12)


def quat_mul(a, b):
    ax, ay, az, aw = a.unbind(-1)
    bx, by, bz, bw = b.unbind(-1)
    return torch.stack([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ], dim=-1)


def quat_apply(q, v):
    xyz, w = q[..., :3], q[..., 3:4]
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v + w * t + torch.cross(xyz, t, dim=-1)


def quat_apply_inverse(q, v):
    return quat_apply(quat_conj(q), v)


def yaw_quat(q):
    x, y, z, w = q.unbind(-1)
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    zeros = torch.zeros_like(yaw)
    return torch.stack([zeros, zeros, torch.sin(yaw / 2), torch.cos(yaw / 2)], dim=-1)


def matrix_from_quat(q):
    x, y, z, w = q.unbind(-1)
    two = 2.0 / (q * q).sum(-1)
    return torch.stack([
        torch.stack([1 - two * (y * y + z * z), two * (x * y - z * w), two * (x * z + y * w)], -1),
        torch.stack([two * (x * y + z * w), 1 - two * (x * x + z * z), two * (y * z - x * w)], -1),
        torch.stack([two * (x * z - y * w), two * (y * z + x * w), 1 - two * (x * x + y * y)], -1),
    ], dim=-2)


def quat_from_euler_xyz(roll, pitch, yaw):
    cy, sy = torch.cos(yaw * 0.5), torch.sin(yaw * 0.5)
    cr, sr = torch.cos(roll * 0.5), torch.sin(roll * 0.5)
    cp, sp = torch.cos(pitch * 0.5), torch.sin(pitch * 0.5)
    qw = cy * cr * cp + sy * sr * sp
    qx = cy * sr * cp - sy * cr * sp
    qy = cy * cr * sp + sy * sr * cp
    qz = sy * cr * cp - cy * sr * sp
    return torch.stack([qx, qy, qz, qw], dim=-1)


def wxyz_to_xyzw(q):
    return q[..., [1, 2, 3, 0]]


def xyzw_to_wxyz(q):
    return q[..., [3, 0, 1, 2]]


def rot6d(rot_mat):
    """회전행렬의 첫 두 열, 행 우선 → [R00,R01,R10,R11,R20,R21] (BeyondMimic·로브로스·C++ MotionRootState 동일)."""
    return rot_mat[..., :, :2].reshape(*rot_mat.shape[:-2], 6)


def relative_ori_6d(q_a, q_b):
    """b 를 a 프레임에서 본 상대 회전(q_a⁻¹ ⊗ q_b)의 6D — 교사 motion_anchor_ori_b / robot_body_ori_b."""
    return rot6d(matrix_from_quat(quat_mul(quat_inv(q_a), q_b)))


def anchor_ori_yawfree_6d(q_ref, q_rob):
    """로브로스 motion_anchor_ori_b == C++ MotionRootState: 양쪽 yaw 를 제거한 뒤 로봇 기준 레퍼런스 상대 회전 6D."""
    ref_local = quat_mul(quat_inv(yaw_quat(q_ref)), q_ref)
    rob_local = quat_mul(quat_inv(yaw_quat(q_rob)), q_rob)
    return rot6d(matrix_from_quat(quat_mul(quat_inv(rob_local), ref_local)))
