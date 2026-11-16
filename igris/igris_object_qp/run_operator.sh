#!/usr/bin/env bash
set -euo pipefail
unset IGRIS_TEST_PARALLEL_HANDOVER IGRIS_TEST_TOW_OFFSET
export PYTHONDONTWRITEBYTECODE=1
cd -- "$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")"
export PYTHONPATH="$PWD/src:$PWD/modules/igris_core:$PWD/modules/igris_pyroki/src:$PWD/modules/igris_teleop:$PWD/modules/rcv_hand/src"
exec "${IGRIS_OPERATOR_PYTHON:-$PWD/.venv/bin/python}" -m igris_object_qp.operator_gui --config config/operator_record_tow_entry_8127.json --host 0.0.0.0 --port 8127 --allow-real-hold "$@"
