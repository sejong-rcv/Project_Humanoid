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
parser.add_argument("--start_default", action="store_true", help="인계 에뮬레이션: 레퍼런스 자세가 아니라 default(HOME) 자세·기립 높이에서 시작")
parser.add_argument("--action_delay", type=int, default=0, help="정책 출력을 k 스텝 지연해 적용 (지연 강건성 시험)")
parser.add_argument("--video", action="store_true", help="env 0 을 따라가는 뷰어 시점으로 mp4 녹화 (--enable_cameras 자동)")
parser.add_argument("--video_dir", default=None, help="영상 폴더 (기본 videos/<체크포인트 run 이름>)")
parser.add_argument("--no_self_collision", action="store_true", help="articulation 자기충돌 OFF (충돌 모델 진단용)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.video:
    args.enable_cameras = True
parser_video_eye = (3.2, 2.4, 1.2)   # 로봇 루트 기준 카메라 위치 (전신이 보이게)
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
if args.no_self_collision:
    env_cfg.scene.robot.spawn.articulation_props.enabled_self_collisions = False
if args.video:
    env_cfg.viewer.eye = parser_video_eye
    env_cfg.viewer.lookat = (0.0, 0.0, -0.3)
env = gym.make(args.task, cfg=env_cfg, render_mode="rgb_array" if args.video else None)
if args.video:
    video_dir = args.video_dir or os.path.join("videos", os.path.basename(os.path.dirname(args.checkpoint)))
    env = gym.wrappers.RecordVideo(env, video_folder=video_dir, step_trigger=lambda step: step == 0,
                                   video_length=clip_len * args.episodes, disable_logger=True)
    print(f"[INFO] video -> {video_dir}", flush=True)
env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
Runner = DistillationRunner if args.distill else OnPolicyRunner
runner = Runner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
runner.load(args.checkpoint, load_cfg={"student": True, "teacher": True} if args.distill else None)
policy = runner.get_inference_policy(device=env.unwrapped.device)
raw = env.unwrapped
cmd = raw.command_manager.get_term("motion")
results = []
robot = raw.scene["robot"]
for ep in range(args.episodes):
    obs, _ = env.reset()
    if args.start_default:
        ids = torch.arange(args.num_envs, device=raw.device)
        dp = robot.data.default_joint_pos.torch.clone()
        robot.write_joint_position_to_sim_index(position=dp, env_ids=ids)
        robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(dp), env_ids=ids)
        root = torch.zeros(args.num_envs, 7, device=raw.device); root[:, :3] = raw.scene.env_origins; root[:, 2] += 0.961; root[:, 6] = 1.0
        robot.write_root_pose_to_sim_index(root_pose=root, env_ids=ids)
        robot.write_root_link_velocity_to_sim_index(root_velocity=torch.zeros(args.num_envs, 6, device=raw.device), env_ids=ids)
        obs, _, _, _ = env.step(torch.zeros(args.num_envs, env.num_actions, device=raw.device))   # 한 스텝 정착 + 관측 갱신
    survived = torch.ones(args.num_envs, dtype=torch.bool, device=raw.device)
    errs = {k: [] for k in ("error_anchor_pos", "error_body_pos", "error_joint_pos")}
    queue = []
    for t in range(clip_len):
        with torch.inference_mode():
            act = policy(obs)
            if args.action_delay > 0:
                queue.append(act.clone())
                act = queue.pop(0) if len(queue) > args.action_delay else torch.zeros_like(act)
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
