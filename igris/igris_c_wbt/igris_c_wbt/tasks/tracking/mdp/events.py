"""BeyondMimic randomize_joint_default_pos 이식. default_joint_pos_nominal 을 남기고(내보내기가 읽음),
액션 항의 default offset 을 동기화한다. base COM 은 Isaac Lab 3.0 내장 randomize_rigid_body_com 을 쓴다."""
from __future__ import annotations

import torch

from isaaclab.envs.mdp.events import _randomize_prop_by_op
from isaaclab.managers import SceneEntityCfg


def _joint_ids_tensor(asset, joint_ids):
    if isinstance(joint_ids, slice):
        return torch.arange(asset.num_joints, device=asset.device)
    return torch.as_tensor(joint_ids, device=asset.device, dtype=torch.long)


def randomize_joint_default_pos(env, env_ids, asset_cfg: SceneEntityCfg, pos_distribution_params=None,
                                operation: str = "abs", distribution: str = "uniform"):
    asset = env.scene[asset_cfg.name]
    default = asset.data.default_joint_pos
    buf = default.torch if hasattr(default, "torch") else default
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device=asset.device)
    if not hasattr(asset.data, "default_joint_pos_nominal"):
        asset.data.default_joint_pos_nominal = buf[0].clone()
    joint_ids = _joint_ids_tensor(asset, asset_cfg.joint_ids)
    if pos_distribution_params is not None:
        pos = buf.clone()
        _randomize_prop_by_op(pos, pos_distribution_params, env_ids, joint_ids, operation=operation, distribution=distribution)
        buf[env_ids] = pos[env_ids]
    term = env.action_manager.get_term("joint_pos")
    term._offset[env_ids] = buf[env_ids][:, term._joint_ids]
