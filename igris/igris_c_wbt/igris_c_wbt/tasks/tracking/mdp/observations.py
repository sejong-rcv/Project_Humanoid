"""교사(BeyondMimic) 관측과 학생(로브로스 배포 계약) 관측. 쿼터니언 xyzw."""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from igris_c_wbt.motion import quat as Q

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from .commands import MotionCommand


def _cmd(env: "ManagerBasedRLEnv", name: str) -> "MotionCommand":
    return env.command_manager.get_term(name)


# ---- 교사 (BeyondMimic PolicyCfg / PrivilegedCfg)
def motion_anchor_pos_b(env, command_name: str = "motion") -> torch.Tensor:
    c = _cmd(env, command_name)
    pos_b, _ = math_utils.subtract_frame_transforms(c.robot_anchor_pos_w, c.robot_anchor_quat_w, c.anchor_pos_w, c.anchor_quat_w)
    return pos_b


def motion_anchor_ori_b(env, command_name: str = "motion") -> torch.Tensor:
    c = _cmd(env, command_name)
    return Q.relative_ori_6d(c.robot_anchor_quat_w, c.anchor_quat_w)


def robot_body_pos_b(env, command_name: str = "motion") -> torch.Tensor:
    c = _cmd(env, command_name)
    n_b = c.robot_body_pos_w.shape[1]
    pos_b = Q.quat_apply_inverse(c.robot_anchor_quat_w[:, None, :].expand(-1, n_b, -1),
                                 c.robot_body_pos_w - c.robot_anchor_pos_w[:, None, :])
    return pos_b.reshape(env.num_envs, -1)


def robot_body_ori_b(env, command_name: str = "motion") -> torch.Tensor:
    c = _cmd(env, command_name)
    n_b = c.robot_body_quat_w.shape[1]
    six = Q.relative_ori_6d(c.robot_anchor_quat_w[:, None, :].expand(-1, n_b, -1), c.robot_body_quat_w)
    return six.reshape(env.num_envs, -1)


# ---- 학생 (robros_lab reference_observations / C++ obs.yaml)
def motion_joint_pos(env, command_name: str = "motion") -> torch.Tensor:
    return _cmd(env, command_name).joint_pos


def motion_joint_vel(env, command_name: str = "motion") -> torch.Tensor:
    return _cmd(env, command_name).joint_vel


def motion_anchor_pos_z(env, command_name: str = "motion") -> torch.Tensor:
    return _cmd(env, command_name).anchor_pos_z


def motion_anchor_ori_b_yawfree(env, command_name: str = "motion") -> torch.Tensor:
    c = _cmd(env, command_name)
    return Q.anchor_ori_yawfree_6d(c.anchor_quat_w, c.robot_anchor_quat_w)


def motion_body_pos_b(env, command_name: str = "motion") -> torch.Tensor:
    return _cmd(env, command_name).body_pos_b.reshape(env.num_envs, -1)


def motion_anchor_lin_vel_b(env, command_name: str = "motion") -> torch.Tensor:
    return _cmd(env, command_name).anchor_lin_vel_b


def motion_anchor_ang_vel_b(env, command_name: str = "motion") -> torch.Tensor:
    return _cmd(env, command_name).anchor_ang_vel_b
