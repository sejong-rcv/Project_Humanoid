"""tensorboard 이벤트 파일의 최신 스칼라를 표로. 백그라운드 학습 모니터용 (sim 불필요).
    ~/IsaacLab/isaaclab.sh -p scripts/tail_tb.py logs/rsl_rl/igris_c_tracking/<run> [--every 100]
"""
import argparse
import glob
import os

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

DEFAULT_TAGS = ["Train/mean_reward", "Train/mean_episode_length", "Loss/value", "Loss/surrogate", "Loss/behavior",
                "Policy/mean_std", "Episode_Termination/anchor_pos", "Episode_Termination/anchor_ori",
                "Episode_Termination/ee_body_pos", "Episode_Termination/time_out",
                "Metrics/motion/error_anchor_pos", "Metrics/motion/error_body_pos", "Metrics/motion/error_joint_pos",
                "Metrics/motion/sampling_entropy", "Perf/total_fps"]

ap = argparse.ArgumentParser()
ap.add_argument("run_dir")
ap.add_argument("--tags", nargs="*", default=DEFAULT_TAGS)
ap.add_argument("--every", type=int, default=0, help="N iter 간격 히스토리 (0=최신만)")
args = ap.parse_args()
files = sorted(glob.glob(os.path.join(args.run_dir, "events.out.tfevents.*")))
if not files:
    raise SystemExit(f"이벤트 파일 없음: {args.run_dir}")
acc = EventAccumulator(args.run_dir, size_guidance={"scalars": 0})
acc.Reload()
have = set(acc.Tags()["scalars"])
for tag in args.tags:
    if tag not in have:
        continue
    ev = acc.Scalars(tag)
    if args.every:
        pts = [e for e in ev if e.step % args.every == 0] or ev[-1:]
        print(f"{tag}: " + "  ".join(f"{e.step}:{e.value:.3f}" for e in pts[-12:]))
    else:
        print(f"{tag:45s} step {ev[-1].step:6d}  {ev[-1].value:.4f}")
