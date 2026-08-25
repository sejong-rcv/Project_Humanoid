"""BeyondMimic rewards.py 이식. 전부 exp(−err²/std²)."""
from __future__ import annotations

import torch

import isaaclab.utils.math as math_utils


def _cmd(env, name):
    return env.command_manager.get_term(name)


def _body_idx(command, body_names):
    return [i for i, n in enumerate(command.cfg.body_names) if body_names is None or n in body_names]


def motion_global_anchor_position_error_exp(env, command_name: str, std: float) -> torch.Tensor:
    c = _cmd(env, command_name)
    err = torch.sum((c.anchor_pos_w - c.robot_anchor_pos_w) ** 2, dim=-1)
    return torch.exp(-err / std**2)


def motion_global_anchor_orientation_error_exp(env, command_name: str, std: float) -> torch.Tensor:
    c = _cmd(env, command_name)
    err = math_utils.quat_error_magnitude(c.anchor_quat_w, c.robot_anchor_quat_w) ** 2
    return torch.exp(-err / std**2)


def motion_relative_body_position_error_exp(env, command_name: str, std: float, body_names=None) -> torch.Tensor:
    c = _cmd(env, command_name)
    idx = _body_idx(c, body_names)
    err = torch.sum((c.body_pos_relative_w[:, idx] - c.robot_body_pos_w[:, idx]) ** 2, dim=-1)
    return torch.exp(-err.mean(-1) / std**2)


def motion_relative_body_orientation_error_exp(env, command_name: str, std: float, body_names=None) -> torch.Tensor:
    c = _cmd(env, command_name)
    idx = _body_idx(c, body_names)
    err = math_utils.quat_error_magnitude(c.body_quat_relative_w[:, idx], c.robot_body_quat_w[:, idx]) ** 2
    return torch.exp(-err.mean(-1) / std**2)


def motion_global_body_linear_velocity_error_exp(env, command_name: str, std: float, body_names=None) -> torch.Tensor:
    c = _cmd(env, command_name)
    idx = _body_idx(c, body_names)
    err = torch.sum((c.body_lin_vel_w[:, idx] - c.robot_body_lin_vel_w[:, idx]) ** 2, dim=-1)
    return torch.exp(-err.mean(-1) / std**2)


def motion_global_body_angular_velocity_error_exp(env, command_name: str, std: float, body_names=None) -> torch.Tensor:
    c = _cmd(env, command_name)
    idx = _body_idx(c, body_names)
    err = torch.sum((c.body_ang_vel_w[:, idx] - c.robot_body_ang_vel_w[:, idx]) ** 2, dim=-1)
    return torch.exp(-err.mean(-1) / std**2)
