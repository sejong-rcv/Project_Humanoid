"""BeyondMimic MotionCommand 의 Isaac Lab 3.0 / 다중 clip 이식.

- 관측·보상이 쓰는 프로퍼티 이름은 BeyondMimic 과 동일하게 유지한다.
- 쿼터니언은 전부 xyzw, 로봇 데이터는 link 프레임(.torch).
- clip 끝에 도달한 env 는 샘플러로 새 프레임을 받고 상태를 다시 쓴다(BeyondMimic 동일).
"""
from __future__ import annotations

from dataclasses import MISSING
from typing import TYPE_CHECKING, Sequence

import torch

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.utils import configclass

from igris_c_wbt.motion import quat as Q
from igris_c_wbt.motion.npz_motion import MultiClipMotion
from igris_c_wbt.motion.sampler import AdaptiveClipSampler

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class MotionCommand(CommandTerm):
    cfg: "MotionCommandCfg"

    def __init__(self, cfg: "MotionCommandCfg", env: "ManagerBasedRLEnv"):
        super().__init__(cfg, env)
        self.robot: Articulation = env.scene[cfg.asset_name]
        bm = dict(cfg.body_name_map or {})
        root_name = bm.get(cfg.reset_root_body_name or cfg.anchor_body_name, cfg.reset_root_body_name or cfg.anchor_body_name)
        if cfg.body_names[0] != cfg.anchor_body_name or root_name != self.robot.body_names[0]:
            raise ValueError(f"body_names[0]={cfg.body_names[0]} 는 앵커({cfg.anchor_body_name})여야 하고, 리셋 루트 "
                             f"{root_name} 는 articulation root({self.robot.body_names[0]}) 여야 한다")
        policy_fps = 1.0 / (env.cfg.decimation * env.cfg.sim.dt)
        self.motion = MultiClipMotion(cfg.motion_file, self.robot.joint_names, self.robot.body_names, list(cfg.body_names),
                                      anchor_body_name=cfg.anchor_body_name, device=self.device, expected_fps=policy_fps,
                                      joint_name_map=cfg.joint_name_map, body_name_map=cfg.body_name_map,
                                      reset_root_body_name=cfg.reset_root_body_name)
        self.joint_ids = self.motion.joint_ids
        self.body_ids = self.motion.body_ids
        self.anchor_idx = self.motion.anchor_idx
        self.robot_anchor_body_index = self.robot.body_names.index(bm.get(cfg.anchor_body_name, cfg.anchor_body_name))
        self.sampler = AdaptiveClipSampler(self.motion.clip_offsets, self.motion.clip_weights, fps=self.motion.fps,
                                           bin_seconds=cfg.adaptive_bin_seconds, uniform_ratio=cfg.adaptive_uniform_ratio,
                                           alpha=cfg.adaptive_alpha, device=self.device)
        n_b = len(cfg.body_names)
        self.time_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.body_pos_relative_w = torch.zeros(self.num_envs, n_b, 3, device=self.device)
        self.body_quat_relative_w = torch.zeros(self.num_envs, n_b, 4, device=self.device)
        self.body_quat_relative_w[:, :, 3] = 1.0
        for k in ("error_anchor_pos", "error_anchor_rot", "error_anchor_lin_vel", "error_anchor_ang_vel",
                  "error_body_pos", "error_body_rot", "error_body_lin_vel", "error_body_ang_vel",
                  "error_joint_pos", "error_joint_vel", "sampling_entropy", "sampling_top1_prob", "sampling_top1_bin"):
            self.metrics[k] = torch.zeros(self.num_envs, device=self.device)

    # ------------------------------------------------------------ reference (motion) side
    @property
    def command(self) -> torch.Tensor:
        return torch.cat([self.joint_pos, self.joint_vel], dim=1)

    @property
    def joint_pos(self): return self.motion.joint_pos[self.time_steps]
    @property
    def joint_vel(self): return self.motion.joint_vel[self.time_steps]
    @property
    def body_pos_w(self): return self.motion.body_pos_w[self.time_steps] + self._env.scene.env_origins[:, None, :]
    @property
    def body_quat_w(self): return self.motion.body_quat_w[self.time_steps]
    @property
    def body_lin_vel_w(self): return self.motion.body_lin_vel_w[self.time_steps]
    @property
    def body_ang_vel_w(self): return self.motion.body_ang_vel_w[self.time_steps]
    @property
    def anchor_pos_w(self): return self.motion.body_pos_w[self.time_steps, self.anchor_idx] + self._env.scene.env_origins
    @property
    def anchor_quat_w(self): return self.motion.body_quat_w[self.time_steps, self.anchor_idx]
    @property
    def anchor_lin_vel_w(self): return self.motion.body_lin_vel_w[self.time_steps, self.anchor_idx]
    @property
    def anchor_ang_vel_w(self): return self.motion.body_ang_vel_w[self.time_steps, self.anchor_idx]
    @property
    def anchor_pos_z(self): return self.motion.body_pos_w[self.time_steps, self.anchor_idx, 2:3]
    @property
    def body_pos_b(self): return self.motion.body_pos_b[self.time_steps]
    @property
    def anchor_lin_vel_b(self): return self.motion.anchor_lin_vel_b[self.time_steps]
    @property
    def anchor_ang_vel_b(self): return self.motion.anchor_ang_vel_b[self.time_steps]

    # ------------------------------------------------------------ robot side (link frames, xyzw)
    @property
    def robot_joint_pos(self): return self.robot.data.joint_pos.torch[:, self.joint_ids]
    @property
    def robot_joint_vel(self): return self.robot.data.joint_vel.torch[:, self.joint_ids]
    @property
    def robot_body_pos_w(self): return self.robot.data.body_link_pos_w.torch[:, self.body_ids]
    @property
    def robot_body_quat_w(self): return self.robot.data.body_link_quat_w.torch[:, self.body_ids]
    @property
    def robot_body_lin_vel_w(self): return self.robot.data.body_link_lin_vel_w.torch[:, self.body_ids]
    @property
    def robot_body_ang_vel_w(self): return self.robot.data.body_link_ang_vel_w.torch[:, self.body_ids]
    @property
    def robot_anchor_pos_w(self): return self.robot.data.body_link_pos_w.torch[:, self.robot_anchor_body_index]
    @property
    def robot_anchor_quat_w(self): return self.robot.data.body_link_quat_w.torch[:, self.robot_anchor_body_index]
    @property
    def robot_anchor_lin_vel_w(self): return self.robot.data.body_link_lin_vel_w.torch[:, self.robot_anchor_body_index]
    @property
    def robot_anchor_ang_vel_w(self): return self.robot.data.body_link_ang_vel_w.torch[:, self.robot_anchor_body_index]

    # ------------------------------------------------------------ CommandTerm hooks
    def _update_metrics(self):
        self.metrics["error_anchor_pos"] = torch.norm(self.anchor_pos_w - self.robot_anchor_pos_w, dim=-1)
        self.metrics["error_anchor_rot"] = math_utils.quat_error_magnitude(self.anchor_quat_w, self.robot_anchor_quat_w)
        self.metrics["error_anchor_lin_vel"] = torch.norm(self.anchor_lin_vel_w - self.robot_anchor_lin_vel_w, dim=-1)
        self.metrics["error_anchor_ang_vel"] = torch.norm(self.anchor_ang_vel_w - self.robot_anchor_ang_vel_w, dim=-1)
        self.metrics["error_body_pos"] = torch.norm(self.body_pos_relative_w - self.robot_body_pos_w, dim=-1).mean(-1)
        self.metrics["error_body_rot"] = math_utils.quat_error_magnitude(self.body_quat_relative_w, self.robot_body_quat_w).mean(-1)
        self.metrics["error_body_lin_vel"] = torch.norm(self.body_lin_vel_w - self.robot_body_lin_vel_w, dim=-1).mean(-1)
        self.metrics["error_body_ang_vel"] = torch.norm(self.body_ang_vel_w - self.robot_body_ang_vel_w, dim=-1).mean(-1)
        self.metrics["error_joint_pos"] = torch.norm(self.joint_pos - self.robot_joint_pos, dim=-1)
        self.metrics["error_joint_vel"] = torch.norm(self.joint_vel - self.robot_joint_vel, dim=-1)
        m = self.sampler.metrics()
        for k, v in m.items():
            self.metrics[f"sampling_{k}"][:] = v

    def _resample_command(self, env_ids: Sequence[int], record_failures: bool = True):
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        if env_ids.numel() == 0:
            return
        n = env_ids.numel()
        tm = getattr(self._env, "termination_manager", None)
        if record_failures and tm is not None and not self.cfg.eval_mode:
            failed = tm.terminated[env_ids]
            if failed.any():
                frames_failed = self.time_steps[env_ids][failed].clamp_(0, self.motion.num_frames - 1)
                self.sampler.record_failures(frames_failed)
        if self.cfg.eval_mode:
            k = self.motion.clip_offsets.numel() - 1
            frames = self.motion.clip_offsets[env_ids % k]
        else:
            frames = self.sampler.sample(n)
        self.time_steps[env_ids] = frames

        origins = self._env.scene.env_origins[env_ids]
        root_pos = self.motion.root_pos_w[frames] + origins
        root_quat = self.motion.root_quat_w[frames].clone()
        root_lin = self.motion.root_lin_vel_w[frames].clone()
        root_ang = self.motion.root_ang_vel_w[frames].clone()
        joint_pos = self.motion.joint_pos[frames].clone()
        joint_vel = self.motion.joint_vel[frames].clone()
        if not self.cfg.eval_mode:
            rng = torch.tensor([self.cfg.pose_range.get(k, (0.0, 0.0)) for k in ("x", "y", "z", "roll", "pitch", "yaw")], device=self.device)
            s = math_utils.sample_uniform(rng[:, 0], rng[:, 1], (n, 6), device=self.device)
            root_pos = root_pos + s[:, :3]
            root_quat = Q.quat_mul(Q.quat_from_euler_xyz(s[:, 3], s[:, 4], s[:, 5]), root_quat)
            rng = torch.tensor([self.cfg.velocity_range.get(k, (0.0, 0.0)) for k in ("x", "y", "z", "roll", "pitch", "yaw")], device=self.device)
            s = math_utils.sample_uniform(rng[:, 0], rng[:, 1], (n, 6), device=self.device)
            root_lin, root_ang = root_lin + s[:, :3], root_ang + s[:, 3:]
            lo, hi = self.cfg.joint_position_range
            joint_pos = joint_pos + math_utils.sample_uniform(lo, hi, joint_pos.shape, device=self.device)
        limits = self.robot.data.soft_joint_pos_limits.torch[env_ids][:, self.joint_ids]
        joint_pos = torch.clamp(joint_pos, limits[..., 0], limits[..., 1])
        full_pos = self.robot.data.default_joint_pos.torch[env_ids].clone()
        full_vel = torch.zeros_like(full_pos)
        full_pos[:, self.joint_ids] = joint_pos
        full_vel[:, self.joint_ids] = joint_vel
        self.robot.write_joint_position_to_sim_index(position=full_pos, env_ids=env_ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=full_vel, env_ids=env_ids)
        self.robot.write_root_pose_to_sim_index(root_pose=torch.cat([root_pos, root_quat], dim=-1), env_ids=env_ids)
        self.robot.write_root_link_velocity_to_sim_index(root_velocity=torch.cat([root_lin, root_ang], dim=-1), env_ids=env_ids)
        # 리셋 직후 첫 스텝의 종료/보상은 _update_command 전에 계산된다 → 재앵커 버퍼를 레퍼런스 자체로 초기화
        self.body_pos_relative_w[env_ids] = self.motion.body_pos_w[frames] + origins[:, None, :]
        self.body_quat_relative_w[env_ids] = self.motion.body_quat_w[frames]

    def _update_command(self):
        self.time_steps += 1
        ended = self.time_steps >= self.motion.clip_end[self.time_steps - 1]
        if self.cfg.eval_mode:
            self.time_steps = torch.where(ended, self.time_steps - 1, self.time_steps)     # 끝 프레임 홀드
        else:
            ids = torch.nonzero(ended).flatten()
            if ids.numel() > 0:
                self._resample_command(ids, record_failures=False)     # clip 끝 = 실패 아님 (time_steps 는 이미 범위 밖)
        n_b = self.body_pos_relative_w.shape[1]
        rob_pos = self.robot_anchor_pos_w[:, None, :].expand(-1, n_b, -1)
        rob_quat = self.robot_anchor_quat_w[:, None, :].expand(-1, n_b, -1)
        ref_pos = self.anchor_pos_w[:, None, :].expand(-1, n_b, -1)
        ref_quat = self.anchor_quat_w[:, None, :].expand(-1, n_b, -1)
        delta_pos_w = rob_pos.clone()
        delta_pos_w[..., 2] = ref_pos[..., 2]
        delta_ori_w = Q.yaw_quat(Q.quat_mul(rob_quat, Q.quat_inv(ref_quat)))
        self.body_quat_relative_w = Q.quat_mul(delta_ori_w, self.body_quat_w)
        self.body_pos_relative_w = delta_pos_w + Q.quat_apply(delta_ori_w, self.body_pos_w - ref_pos)
        if not self.cfg.eval_mode:
            self.sampler.update_ema()


@configclass
class MotionCommandCfg(CommandTermCfg):
    class_type: type = MotionCommand
    asset_name: str = "robot"
    motion_file: str = MISSING
    anchor_body_name: str = "base_link"
    body_names: list[str] = MISSING
    # 다른 USD 자산(예: 골반 루트 RCV 손 USD)용: NPZ 계약 이름 → 로봇 이름, 리셋 시 루트에 쓸 NPZ 바디(기본 앵커)
    joint_name_map: dict[str, str] | None = None
    body_name_map: dict[str, str] | None = None
    reset_root_body_name: str | None = None
    pose_range: dict[str, tuple[float, float]] = {}
    velocity_range: dict[str, tuple[float, float]] = {}
    joint_position_range: tuple[float, float] = (-0.1, 0.1)
    adaptive_bin_seconds: float = 1.0
    adaptive_uniform_ratio: float = 0.1
    adaptive_alpha: float = 0.001
    eval_mode: bool = False
    resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)
    debug_vis: bool = False
