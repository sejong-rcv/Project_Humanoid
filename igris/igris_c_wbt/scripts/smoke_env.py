"""env 를 만들고 N 스텝 돌려 관측 그룹 차원·종료율·리셋 경로를 확인한다.
    ~/IsaacLab/isaaclab.sh -p scripts/smoke_env.py --headless --num_envs 16 --motion_file /home/rcv/workspace/Project_Humanoid/igris/retargeting/npz/box_pickup_clean.npz
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Igris-Tracking-Flat-Eval-v0")
parser.add_argument("--motion_file", required=True)
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--steps", type=int, default=200)
parser.add_argument("--random", action="store_true", help="무작위 액션(기본: 0 액션 = default 자세 홀드)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args)
simulation_app = app.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import igris_c_wbt.tasks  # noqa: E402,F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
env_cfg.commands.motion.motion_file = args.motion_file
env = gym.make(args.task, cfg=env_cfg).unwrapped
obs, _ = env.reset()
for g, t in obs.items():
    print(f"obs[{g}] {tuple(t.shape)}")
cmd = env.command_manager.get_term("motion")
print("motion frames", cmd.motion.num_frames, "clips", len(cmd.motion.clip_names), "joint_ids", cmd.joint_ids.tolist()[:5], "body_ids", cmd.body_ids.tolist())
dones = torch.zeros(args.num_envs, device=env.device)
for i in range(args.steps):
    act = torch.rand(args.num_envs, env.action_manager.total_action_dim, device=env.device) * 2 - 1 if args.random else torch.zeros(args.num_envs, env.action_manager.total_action_dim, device=env.device)
    obs, rew, terminated, truncated, info = env.step(act)
    dones += terminated.float()
    if i % 50 == 0:
        m = env.command_manager.get_term("motion").metrics
        print(f"step {i}: reward {rew.mean().item():.3f}  err_anchor_pos {m['error_anchor_pos'].mean().item():.3f}  err_body_pos {m['error_body_pos'].mean().item():.3f}  terminated {int(terminated.sum())}")
print("total terminations", int(dones.sum()), "of", args.num_envs * args.steps, "env-steps")
env.close()
simulation_app.close()
