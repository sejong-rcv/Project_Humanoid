#!/usr/bin/env bash
set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir"

docker build --network host \
  -f Dockerfile.pyroki-runtime \
  -t igris-c-pyroki-dev:0.1 .
