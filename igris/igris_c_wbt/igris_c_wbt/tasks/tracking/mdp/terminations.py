"""BeyondMimic terminations.py 이식 (xyzw, .torch)."""
from __future__ import annotations

import torch

from isaaclab.managers import SceneEntityCfg
from igris_c_wbt.motion import quat as Q


def _cmd(env, name):
    return env.command_manager.get_term(name)


def bad_anchor_pos_z_only(env, command_name: str, threshold: float) -> torch.Tensor:
    c = _cmd(env, command_name)
    return torch.abs(c.anchor_pos_w[:, 2] - c.robot_anchor_pos_w[:, 2]) > threshold


def bad_anchor_ori(env, asset_cfg: SceneEntityCfg, command_name: str, threshold: float) -> torch.Tensor:
    c = _cmd(env, command_name)
    g = env.scene[asset_cfg.name].data.GRAVITY_VEC_W.torch
    g_ref = Q.quat_apply_inverse(c.anchor_quat_w, g)
    g_rob = Q.quat_apply_inverse(c.robot_anchor_quat_w, g)
    return torch.abs(g_ref[:, 2] - g_rob[:, 2]) > threshold


def bad_motion_body_pos_z_only(env, command_name: str, threshold: float, body_names=None) -> torch.Tensor:
    c = _cmd(env, command_name)
    idx = [i for i, n in enumerate(c.cfg.body_names) if body_names is None or n in body_names]
    err = torch.abs(c.body_pos_relative_w[:, idx, 2] - c.robot_body_pos_w[:, idx, 2])
    return torch.any(err > threshold, dim=-1)
