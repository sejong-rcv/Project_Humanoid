#!/usr/bin/env bash
# Read-only LowState/IMU preview. Does not start a LowCmd publisher.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
export IGRIS_PYTHON="${IGRIS_GPU_PYTHON:-/tmp/igris-jax-gpu-20260909.nGRgrI/bin/python}"
if [[ ! -x "$IGRIS_PYTHON" ]]; then
  echo "Set IGRIS_GPU_PYTHON to the isolated SDK-compatible CUDA JAX Python." >&2
  exit 1
fi
# The CUDA plugin uses its own libraries. Preserve the SDK installation.
unset LD_LIBRARY_PATH
export IGRIS_SKIP_SDK_LIBRARY_PATH=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_PLATFORMS=cuda,cpu
# Keep Python set ordering stable across fresh JAX compilation processes.
export PYTHONHASHSEED=0
exec bash "$SCRIPT_DIR/run_real_palm_align_viser.sh" \
  --approach-backend hybrid --detour-candidates "${IGRIS_DETOUR_CANDIDATES:-16}" "$@"
