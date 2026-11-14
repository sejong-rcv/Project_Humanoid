#!/usr/bin/env bash
set -euo pipefail
source_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$source_dir/lerobot"
export DEVICE=cpu CUDA_VISIBLE_DEVICES="" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
unset LEROBOT_TEST_ROS2_GUI

bash "$source_dir/run.sh" -m pytest -q --tb=short \
  tests/robots/test_igris*.py tests/robots/test_act*.py tests/robots/test_ros2*.py \
  tests/robots/test_sensor_diagnostics.py tests/robots/test_unified_policy_gains.py \
  tests/robots/test_serial_tactile.py tests/robots/test_prepare_umi_act_dataset.py \
  tests/robots/test_convert_joint_dataset_to_ee.py tests/robots/test_pi05_tactile_runtime.py \
  tests/robots/test_umi*.py tests/robots/test_vive_umi.py tests/robots/test_quest_pose.py \
  examples/igris/test_port_visualizer*.py examples/igris/pick_place_web/test_*.py \
  tests/datasets/test_cumulative.py tests/datasets/test_igris_schema.py \
  tests/datasets/test_aggregate.py tests/datasets/test_sampler.py tests/datasets/test_visualize_dataset.py \
  tests/processor/test_image_crop_resize_processor.py tests/utils/test_feature_utils.py \
  tests/utils/test_cycle_timer.py tests/utils/test_rerun_visualization.py \
  tests/scripts/test_lerobot_train_dataloaders.py tests/cameras/test_gopro.py \
  tests/cameras/test_camera_only_record.py tests/cameras/test_camera_alignment.py "$@"
bash "$source_dir/run.sh" -m pytest -q --tb=short ../skill_orchestration "$@"

robojev_runtime=${ROBOJEV_RUNTIME_DIR:-$source_dir/../../.local/robojev}
if [[ -x "$robojev_runtime/venv/bin/python" ]]; then
  env -u PYTHONPATH -u PYTHONHOME "$robojev_runtime/venv/bin/python" \
    -m pytest -q --tb=short "$source_dir/robojev" "$@"
else
  echo "RoboJev tests skipped: install its separate environment with robojev/setup.sh."
fi
