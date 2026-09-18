#!/usr/bin/env bash
# Run boot hand pose once (used by systemd or manual start).
# Resolves/installs the pixi env on first run if needed.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if ! command -v pixi >/dev/null 2>&1; then
  echo "pixi not found in PATH. Install: https://pixi.sh" >&2
  echo "or: curl -fsSL https://pixi.sh/install.sh | bash" >&2
  exit 127
fi

exec pixi run --manifest-path "$ROOT/pixi.toml" boot-pose "$@"
