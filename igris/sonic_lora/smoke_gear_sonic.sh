#!/usr/bin/env bash
# S3 P2.2.0 — gear_sonic Isaac Lab training SMOKE launcher.
# De-risking probe: does the SONIC RL training env boot / build / step / start PPO on this box?
# NOT a real training run. Uses NVIDIA's ~4MB sample motion data (1 walking seq), num_envs=8, 3 iters.
set -eo pipefail

# --- env ---
source ~/miniconda3/etc/profile.d/conda.sh
conda activate env_isaaclab_2.3.2

# Repo (the Project_Humanoid clone). train_agent_trl.py's sys.path shim makes
# `import gear_sonic` resolve to THIS clone when launched from here.
REPO=/home/rcv/workspace/Project_Humanoid/igris/GR00T-WholeBodyControl
cd "$REPO"

# Vendor sample motion data (downloaded via `python download_from_hf.py --sample`).
# Already present in the editable-install clone; reference by absolute path (no re-download).
SAMPLE=/home/rcv/workspace/GR00T-WholeBodyControl/sample_data

export WANDB_MODE=offline
export LOGURU_LEVEL=INFO

python gear_sonic/train_agent_trl.py \
  +exp=manager/universal_token/all_modes/sonic_release \
  num_envs=8 headless=True use_wandb=false \
  ++algo.config.num_learning_iterations=3 \
  ++manager_env.commands.motion.motion_lib_cfg.motion_file="$SAMPLE/robot_filtered" \
  ++manager_env.commands.motion.motion_lib_cfg.smpl_motion_file="$SAMPLE/smpl_filtered"
