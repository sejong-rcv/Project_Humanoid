"""C++ 배포 노드의 1차 LPF 를 학생 관측에 재현한다. y ← y + α(x − y), α = 1 − exp(−2π f_c · step_dt).
리셋된 env 는 다음 호출에서 y ← x 로 초기화한다. 관측 매니저가 __call__ 시그니처로 파라미터를 검증하므로
서브클래스마다 명시적 시그니처를 둔다."""
from __future__ import annotations

import math

import torch

from isaaclab.managers import ManagerTermBase, SceneEntityCfg


class _LowPassTerm(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._y = None
        self._pending = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids=None, **kwargs):
        if env_ids is None:
            self._pending[:] = True
        else:
            self._pending[torch.as_tensor(env_ids, device=self._pending.device)] = True

    def _filter(self, env, x: torch.Tensor, cutoff_hz: float) -> torch.Tensor:
        if self._y is None:
            self._y = x.clone()
        if self._pending.any():
            self._y[self._pending] = x[self._pending]
            self._pending[:] = False
        alpha = 1.0 - math.exp(-2.0 * math.pi * cutoff_hz * env.step_dt)
        self._y = self._y + alpha * (x - self._y)
        return self._y.clone()


class joint_vel_lpf(_LowPassTerm):
    def __call__(self, env, cutoff_hz: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
        return self._filter(env, env.scene[asset_cfg.name].data.joint_vel.torch[:, asset_cfg.joint_ids], cutoff_hz)


class base_ang_vel_lpf(_LowPassTerm):
    def __call__(self, env, cutoff_hz: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
        return self._filter(env, env.scene[asset_cfg.name].data.root_ang_vel_b.torch, cutoff_hz)


class motion_joint_vel_lpf(_LowPassTerm):
    def __call__(self, env, cutoff_hz: float, command_name: str = "motion") -> torch.Tensor:
        return self._filter(env, env.command_manager.get_term(command_name).joint_vel, cutoff_hz)


class motion_anchor_lin_vel_b_lpf(_LowPassTerm):
    def __call__(self, env, cutoff_hz: float, command_name: str = "motion") -> torch.Tensor:
        return self._filter(env, env.command_manager.get_term(command_name).anchor_lin_vel_b, cutoff_hz)


class motion_anchor_ang_vel_b_lpf(_LowPassTerm):
    def __call__(self, env, cutoff_hz: float, command_name: str = "motion") -> torch.Tensor:
        return self._filter(env, env.command_manager.get_term(command_name).anchor_ang_vel_b, cutoff_hz)
