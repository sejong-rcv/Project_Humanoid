"""체크포인트 평가(clip 처음부터 결정적 재생) + 학생 ONNX 내보내기.
    교사: ~/IsaacLab/isaaclab.sh -p scripts/play.py --headless --motion_file <npz> --checkpoint logs/.../model_3000.pt
    학생: ... --distill --checkpoint logs/.../igris_c_tracking_student/<run>/model_1500.pt --export exports/<run>/student.onnx
"""
import argparse
import json
import os
from importlib import metadata

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Igris-Tracking-Flat-Eval-v0")
parser.add_argument("--motion_file", required=True)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--distill", action="store_true", help="학생 체크포인트 평가(student 그룹으로 행동)")
parser.add_argument("--num_envs", type=int, default=100)
parser.add_argument("--export", default=None, help="학생 ONNX 경로 (--distill 전용)")
parser.add_argument("--episodes", type=int, default=1)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args)
simulation_app = app.app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import DistillationRunner, OnPolicyRunner  # noqa: E402

import igris_c_wbt.tasks  # noqa: E402,F401
from igris_c_wbt.utils.exporter import build_metadata, export_student_onnx  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

entry = "rsl_rl_distillation_cfg_entry_point" if args.distill else "rsl_rl_cfg_entry_point"
env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
env_cfg.commands.motion.motion_file = os.path.abspath(args.motion_file)
agent_cfg = handle_deprecated_rsl_rl_cfg(load_cfg_from_registry(args.task, entry), metadata.version("rsl-rl-lib"))
d = np.load(args.motion_file, allow_pickle=False)
clip_len = int(np.diff(d["clip_offsets"]).max())
env_cfg.episode_length_s = clip_len / float(d["fps"])          # clip 길이만큼 한 에피소드 (Eval env 는 끝 프레임 홀드)
env = gym.make(args.task, cfg=env_cfg)
env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
Runner = DistillationRunner if args.distill else OnPolicyRunner
runner = Runner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
runner.load(args.checkpoint, load_cfg={"student": True, "teacher": True} if args.distill else None)
policy = runner.get_inference_policy(device=env.unwrapped.device)
raw = env.unwrapped
cmd = raw.command_manager.get_term("motion")
results = []
for ep in range(args.episodes):
    obs, _ = env.reset()
    survived = torch.ones(args.num_envs, dtype=torch.bool, device=raw.device)
    errs = {k: [] for k in ("error_anchor_pos", "error_body_pos", "error_joint_pos")}
    for t in range(clip_len):
        with torch.inference_mode():
            act = policy(obs)
            obs, rew, dones, extras = env.step(act)
            policy.reset(dones)
        terminated = raw.termination_manager.terminated
        survived &= ~terminated
        for k in errs:
            errs[k].append(cmd.metrics[k][survived].mean().item() if survived.any() else float("nan"))
    results.append({"survival": survived.float().mean().item(), **{k: float(np.nanmean(v)) for k, v in errs.items()}})
summary = {k: float(np.mean([r[k] for r in results])) for k in results[0]}
print("EVAL " + json.dumps({"checkpoint": args.checkpoint, "clip_len": clip_len, "num_envs": args.num_envs, **summary}), flush=True)
if args.export:
    if not args.distill:
        raise SystemExit("--export 는 --distill 학생 체크포인트에만")
    meta = build_metadata(raw, args.checkpoint)
    path = export_student_onnx(policy, args.export, meta)
    print(f"EXPORT {path}", flush=True)
env.close()
simulation_app.close()
