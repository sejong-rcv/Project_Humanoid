#!/usr/bin/env bash
set -euo pipefail

bundle_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PATH="/opt/homebrew/bin:/opt/homebrew/sbin:$PATH"
export PYTHONPATH="$bundle_dir/lerobot/src"
export UV_PROJECT_ENVIRONMENT="$bundle_dir/lerobot/.venv"
export HZDB_BIN="$bundle_dir/.quest-tools/node_modules/.bin/hzdb"
export HF_LEROBOT_HOME="${HF_LEROBOT_HOME:-$bundle_dir/datasets}"
config="$bundle_dir/record_umi_macos.yaml"
python_command=(uv run --project "$bundle_dir/lerobot" --no-sync python)

command_name="${1:-help}"
if [[ $# -gt 0 ]]; then shift; fi

case "$command_name" in
    help|--help|-h)
        printf '%s\n' \
            'Usage: bash umi_macos.sh <setup|connect|preview|record> [arguments]' \
            '  setup    Install tools and the bundled LeRobot environment (internet required).' \
            '  connect  Relay Windows VIVE to Quest USB; forward Quest EE poses to this Mac.' \
            '           Set WINDOWS_HOST to the Windows IPv4 address. Add --wifi for Wi-Fi.' \
            '  preview  Show the three cameras and two tactile sensors at http://127.0.0.1:8130.' \
            '  record   Collect episodes using record_umi_macos.yaml.' \
            '           Example: bash umi_macos.sh record --dataset.num_episodes=1 --dataset.episode_time_s=5' \
            'Stop preview with Ctrl+C before recording. Keep the connect terminal running.'
        exit 0
        ;;
    setup)
        [[ "$(uname -s)" == Darwin && "$(uname -m)" == arm64 ]] || {
            printf 'This bundle requires Apple Silicon macOS. Use an arm64 Terminal, without Rosetta.\n' >&2
            exit 1
        }
        command -v brew >/dev/null 2>&1 || {
            printf 'Install Homebrew from https://brew.sh, then rerun: bash umi_macos.sh setup\n' >&2
            exit 1
        }
        brew install node socat uv ffmpeg
        if ! command -v adb >/dev/null 2>&1; then
            brew install --cask android-platform-tools
        fi
        npm install --prefix "$bundle_dir/.quest-tools" --ignore-scripts --no-audit --no-fund \
            --save-exact @meta-quest/hzdb@1.10.0
        "$HZDB_BIN" --help >/dev/null
        uv sync --project "$bundle_dir/lerobot" --locked --python 3.12 \
            --no-dev --extra core_scripts --extra pyzmq-dep
        "${python_command[@]}" -m lerobot.scripts.lerobot_record --help >/dev/null
        printf '\nSetup complete. Edit record_umi_macos.yaml, then follow README.md.\n'
        exit 0
        ;;
    connect)
        [[ -n "${WINDOWS_HOST:-}" ]] || {
            printf 'Set the actual Windows IPv4 address: WINDOWS_HOST=192.168.50.195 bash umi_macos.sh connect --wifi\n' >&2
            exit 2
        }
        [[ -x "$HZDB_BIN" ]] || {
            printf 'Run first: bash umi_macos.sh setup\n' >&2
            exit 1
        }
        exec bash "$bundle_dir/connect_quest_usb.sh" "$@"
        ;;
    preview|record)
        command -v uv >/dev/null 2>&1 && [[ -x "$UV_PROJECT_ENVIRONMENT/bin/python" ]] || {
            printf 'Run first: bash umi_macos.sh setup\n' >&2
            exit 1
        }
        if [[ "$command_name" == preview ]]; then
            exec "${python_command[@]}" "$bundle_dir/lerobot/examples/igris/port_visualizer.py" \
                --transport usb --config "$config" "$@"
        fi
        printf 'Dataset base directory: %s\n' "$HF_LEROBOT_HOME"
        printf 'Recording starts after EE and all sensors connect. Esc stops recording and saves.\n'
        exec "${python_command[@]}" -m lerobot.scripts.lerobot_record \
            --config_path="$config" "$@"
        ;;
    *)
        printf 'Unknown command: %s. Run: bash umi_macos.sh help\n' "$command_name" >&2
        exit 2
        ;;
esac
