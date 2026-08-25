"""학생 정책으로 Eval env 를 돌리며 obs[student](1601)·actions 를 npz 로 저장 — C++ 노드 로그와 항별 비교용.
    ~/IsaacLab/isaaclab.sh -p scripts/dump_obs.py --headless --motion_file <npz> --checkpoint <student pt> --out <npz>
"""
import argparse
import os
from importlib import metadata

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Igris-Tracking-Flat-Eval-v0")
parser.add_argument("--motion_file", required=True)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--steps", type=int, default=300)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args)
simulation_app = app.app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import DistillationRunner  # noqa: E402

import igris_c_wbt.tasks  # noqa: E402,F401
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
env_cfg.commands.motion.motion_file = os.path.abspath(args.motion_file)
env_cfg.observations.student.enable_corruption = False           # 노이즈 없이
agent_cfg = handle_deprecated_rsl_rl_cfg(load_cfg_from_registry(args.task, "rsl_rl_distillation_cfg_entry_point"), metadata.version("rsl-rl-lib"))
env = RslRlVecEnvWrapper(gym.make(args.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
runner.load(args.checkpoint, load_cfg={"student": True, "teacher": True})
policy = runner.get_inference_policy(device=env.unwrapped.device)
raw = env.unwrapped
names = list(raw.observation_manager.active_terms["student"])
dims = [tuple(d) for d in raw.observation_manager.group_obs_term_dim["student"]]
obs, _ = env.reset()
O, A, Q = [], [], []
for t in range(args.steps):
    with torch.inference_mode():
        act = policy(obs)
    O.append(obs["student"][0].cpu().numpy()); A.append(act[0].cpu().numpy())
    Q.append(raw.scene["robot"].data.joint_pos.torch[0].cpu().numpy())
    obs, _, dones, _ = env.step(act)
    policy.reset(dones)
np.savez(args.out, obs=np.stack(O), actions=np.stack(A), joint_pos=np.stack(Q), term_names=np.array(names), term_dims=np.array([int(np.prod(d)) for d in dims]))
print("DUMP", args.out, len(O), "steps; terms", list(zip(names, [int(np.prod(d)) for d in dims])))
env.close(); simulation_app.close()
