#!/usr/bin/env bash
set -euo pipefail
source_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
project_root=$(cd -- "$source_dir/../../.." && pwd)
runtime_dir=${ROBOJEV_RUNTIME_DIR:-$project_root/.local/robojev}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export VLLM_CACHE_ROOT="$runtime_dir/cache/vllm"
export CUDA_CACHE_PATH="$runtime_dir/cache/cuda"
export TRITON_CACHE_DIR="$runtime_dir/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$runtime_dir/cache/torchinductor"
export HF_HUB_OFFLINE=1
export VLLM_NO_USAGE_STATS=1
export TOKENIZERS_PARALLELISM=false
unset PYTHONHOME PYTHONPATH
mkdir -p "$VLLM_CACHE_ROOT" "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"
exec "$runtime_dir/venv/bin/vllm" serve "$runtime_dir/model" \
  --host 127.0.0.1 --port "${ROBOJEV_PORT:-8000}" \
  --served-model-name robojev --dtype bfloat16 \
  --max-model-len 32768 --max-num-seqs 1 \
  --gpu-memory-utilization 0.90 \
  --limit-mm-per-prompt '{"image": 16, "video": 0}' \
  --logprobs-mode processed_logprobs --trust-request-chat-template \
  "$@"
