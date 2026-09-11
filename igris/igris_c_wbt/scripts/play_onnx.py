"""임의의 학생 ONNX(obs[1601]→actions[23])를 Isaac env 에서 정책으로 재생 — 배포 정책을 우리 학습 sim 에서
교차검증하기 위한 것. student_130 이 우리 env 에서 서면 env 는 배포와 일치(문제는 정책), 무너지면 env≠배포.
    ~/IsaacLab/isaaclab.sh -p scripts/play_onnx.py --headless --task Igris-Tracking-Flat-Eval-DC-v0 --onnx <onnx> --motion_file <npz>
"""
import argparse
import json
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Igris-Tracking-Flat-Eval-DC-v0")
parser.add_argument("--onnx", required=True)
parser.add_argument("--motion_file", required=True)
parser.add_argument("--num_envs", type=int, default=100)
parser.add_argument("--hold_s", type=float, default=0.0, help="clip 끝난 뒤 끝 프레임 홀드로 더 재생할 초 (배포 퍼블리셔의 --no-loop 홀드 재현)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args)
simulation_app = app.app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
import torch  # noqa: E402

import igris_c_wbt.tasks  # noqa: E402,F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
env_cfg.commands.motion.motion_file = os.path.abspath(args.motion_file)
env_cfg.observations.student.enable_corruption = False
d = np.load(args.motion_file, allow_pickle=False)
clip_len = int(np.diff(d["clip_offsets"]).max())
hold_steps = int(round(args.hold_s * float(d["fps"])))
env_cfg.episode_length_s = (clip_len + hold_steps) / float(d["fps"])
env = gym.make(args.task, cfg=env_cfg).unwrapped
sess = ort.InferenceSession(args.onnx)
iname = sess.get_inputs()[0].name
cmd = env.command_manager.get_term("motion")
obs_dict, _ = env.reset()
survived = torch.ones(args.num_envs, dtype=torch.bool, device=env.device)
errs = {k: [] for k in ("error_anchor_pos", "error_body_pos")}
for t in range(clip_len + hold_steps):
    o = obs_dict["student"].cpu().numpy().astype(np.float32)
    a = np.stack([sess.run(None, {iname: o[i:i+1]})[0][0] for i in range(len(o))])
    obs_dict, _, terminated, truncated, _ = env.step(torch.as_tensor(a, device=env.device))
    survived &= ~terminated
    for k in errs:
        errs[k].append(cmd.metrics[k][survived].mean().item() if survived.any() else float("nan"))
print("ONNX_EVAL " + json.dumps({"onnx": args.onnx, "task": args.task, "hold_s": args.hold_s, "survival": survived.float().mean().item(),
                                 **{k: float(np.nanmean(v)) for k, v in errs.items()}}))
env.close(); simulation_app.close()
