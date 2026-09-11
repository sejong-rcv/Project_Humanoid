#!/usr/bin/env bash
# 안전 Isaac 런처: launch 전 잔여 kit 정리 + GPU-free 가드 + timeout + headless + 작은 num_envs.
# 자동재시작 background 서브에이전트로 돌리지 말 것 — 프로세스 스택 → GPU/RAM 고갈 → 머신 프리즈(2026-08-27 관측).
# 사용: ./safe_isaac.sh <exp> <num_envs> <timeout_s> [extra hydra args...]
set -u
EXP="${1:?exp}"; NENV="${2:-8}"; TMO="${3:-300}"; shift 3 || true
GS=/home/rcv/workspace/Project_Humanoid/igris/GR00T-WholeBodyControl
pkill -9 -f "train_agent_tr[l]" 2>/dev/null || true
pkill -9 -f "python.*gear_soni[c]" 2>/dev/null || true
sleep 2
FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
if [ "${FREE:-0}" -lt 15000 ]; then
  echo "GPU free ${FREE}MiB < 15000 — 다른 프로세스가 GPU 점유, 중단"
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
  exit 3
fi
echo "[safe_isaac] exp=$EXP num_envs=$NENV timeout=${TMO}s GPU_free=${FREE}MiB"
cd "$GS"
PYTHONPATH="$GS:${PYTHONPATH:-}" timeout --signal=KILL "$TMO" \
  conda run --no-capture-output -n env_isaaclab_2.3.2 python gear_sonic/train_agent_trl.py \
  +exp="$EXP" num_envs="$NENV" headless=True use_wandb=false "$@"
RC=$?
pkill -9 -f "train_agent_tr[l]" 2>/dev/null || true
pkill -9 -f "python.*gear_soni[c]" 2>/dev/null || true
echo "[safe_isaac] exit=$RC (124/137=timeout)"
