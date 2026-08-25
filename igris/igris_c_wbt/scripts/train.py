"""교사 PPO / 학생 증류 학습 (Isaac Lab 3.0 train_rsl_rl.py 흐름, hydra 없이).
    교사: ~/IsaacLab/isaaclab.sh -p scripts/train.py --headless --task Igris-Tracking-Flat-v0 --motion_file <npz> --run_name box_teacher
    증류: ~/IsaacLab/isaaclab.sh -p scripts/train.py --headless --task Igris-Tracking-Flat-Distill-v0 --distill --motion_file <npz> \
             --load_run <교사 run 디렉터리명> --load_checkpoint model_3000.pt --run_name box_student
"""
import argparse
import os
from datetime import datetime
from importlib import metadata

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Igris-Tracking-Flat-v0")
parser.add_argument("--motion_file", required=True)
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument("--max_iterations", type=int, default=None)
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--run_name", default="")
parser.add_argument("--distill", action="store_true", help="rsl_rl_distillation_cfg_entry_point 사용, 교사 체크포인트 로드")
parser.add_argument("--load_run", default=".*", help="교사(또는 재개) run 디렉터리 정규식 — 실험 디렉터리 기준")
parser.add_argument("--load_experiment", default="igris_c_tracking", help="교사 체크포인트가 있는 experiment_name")
parser.add_argument("--load_checkpoint", default="model_.*.pt")
parser.add_argument("--resume", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args)
simulation_app = app.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import DistillationRunner, OnPolicyRunner  # noqa: E402

import igris_c_wbt  # noqa: E402
import igris_c_wbt.tasks  # noqa: E402,F401
from isaaclab.utils.io import dump_yaml  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa: E402
from isaaclab_tasks.utils import get_checkpoint_path, parse_env_cfg  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

entry = "rsl_rl_distillation_cfg_entry_point" if args.distill else "rsl_rl_cfg_entry_point"
env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
agent_cfg = load_cfg_from_registry(args.task, entry)
if args.seed is not None:
    agent_cfg.seed = args.seed
if args.max_iterations is not None:
    agent_cfg.max_iterations = args.max_iterations
agent_cfg.run_name = args.run_name
agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))
env_cfg.seed = agent_cfg.seed
env_cfg.commands.motion.motion_file = os.path.abspath(args.motion_file)

log_root = str(igris_c_wbt.LOG_ROOT / agent_cfg.experiment_name)
run_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + (f"_{args.run_name}" if args.run_name else "")
log_dir = os.path.join(log_root, run_dir)
os.makedirs(log_dir, exist_ok=True)
env_cfg.log_dir = log_dir

resume_path = None
if args.distill or args.resume:
    src_root = str(igris_c_wbt.LOG_ROOT / (args.load_experiment if args.distill else agent_cfg.experiment_name))
    resume_path = get_checkpoint_path(src_root, args.load_run, args.load_checkpoint)
    print(f"[train] 체크포인트 로드: {resume_path}")

env = gym.make(args.task, cfg=env_cfg)
env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
Runner = DistillationRunner if args.distill else OnPolicyRunner
runner = Runner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
if resume_path is not None:
    runner.load(resume_path)
dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
print(f"[train] log_dir={log_dir} iterations={agent_cfg.max_iterations} envs={env.num_envs}", flush=True)
runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
env.close()
simulation_app.close()
