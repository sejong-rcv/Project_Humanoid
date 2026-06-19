# VR_UMI_data_converter

MetaQuest VR 녹화(고정 헤드캠 RGB + 양손 컨트롤러 6-DoF pose)를 **UMI 학습용
replay buffer(`dataset.zarr.zip`)** 로 변환하는 도구입니다. Quest가 metric
6-DoF pose를 직접 주므로 **GoPro + ORB-SLAM3 프론트엔드를 대체**합니다 (UMI의
SLAM 단계 `00`–`06` 및 step `07`의 ArUco/그리퍼 마스킹 미사용).

This folder bundles the **UMI codebase as a git submodule** plus a small set of
**add-on files** (the converter, helpers, task config, tests, and docs) that
turn MetaQuest recordings into a UMI replay buffer trainable with the bimanual
diffusion policy.

## Layout

```
VR_UMI_data_converter/
├── universal_manipulation_interface/        # git submodule -> real-stanford/UMI @ d095ba9 (clean upstream)
│
├── umi/common/vr_util.py                     # add-on: parse trajectory.json, Unity LH->RH frame conversion,
│                                             #         output clock, nearest-image match, pose resampling
├── scripts_vr_pipeline/
│   ├── 00_generate_replay_buffer_vr.py       # add-on: the converter (recordings -> dataset.zarr.zip)
│   └── README.md                             # full pipeline documentation (read this for details)
├── run_vr_pipeline.py                        # add-on: session runner over recording_* dirs
├── diffusion_policy/config/task/
│   └── umi_bimanual_vr.yaml                   # add-on: single-camera bimanual task config
├── tests/
│   ├── test_vr_util.py                        # add-on: unit tests
│   ├── test_vr_converter.py                   # add-on: converter integration test
│   └── test_vr_dataset_integration.py         # add-on: UmiDataset load test
└── docs/superpowers/
    ├── specs/...-design.md                    # design spec
    └── plans/...-framework.md                 # implementation plan
```

The add-on files mirror UMI's directory structure on purpose: each is a
**drop-in addition** to the UMI repo (the submodule). They reference the UMI
package (`umi.common.*`, `diffusion_policy.*`), so they run from **inside** the
UMI tree.

## Setup & usage

```bash
# 0) Get the UMI submodule
git submodule update --init VR_UMI_data_converter/universal_manipulation_interface

cd VR_UMI_data_converter

# 1) Overlay the add-on files onto the UMI submodule (merges into existing dirs)
cp -r umi scripts_vr_pipeline tests diffusion_policy run_vr_pipeline.py \
      universal_manipulation_interface/

cd universal_manipulation_interface

# 2) Build the UMI conda env, then apply two required version pins
conda env create -f conda_environment.yaml          # env name: umi
conda run -n umi pip install "huggingface_hub==0.16.4" "protobuf==3.20.3"
#   huggingface_hub 0.16.4 -> diffusers 0.18.2 needs cached_download (removed in newer hub)
#   protobuf 3.20.3        -> wandb 0.15.8 pb2 is incompatible with protobuf >= 4
conda activate umi

# 3) Put your recordings under vr_dataset/ (each recording_NNN/ = one episode):
#      vr_dataset/recording_000/trajectory.json
#      vr_dataset/recording_000/left_camera/000000.png ...

# 4) Convert -> replay buffer
python run_vr_pipeline.py vr_dataset --target_hz 30 --gripper_width 0.0
#   -> vr_dataset/dataset.zarr.zip

# 5) Train the bimanual diffusion policy
python train.py --config-name=train_diffusion_unet_umi_bimanual_workspace \
                task=umi_bimanual_vr

# (optional) run the tests
python -m pytest tests/test_vr_util.py tests/test_vr_converter.py \
  tests/test_vr_dataset_integration.py -v -p no:launch_testing -p no:launch_ros
```

> If you prefer not to copy files into the submodule, instead run from this
> folder with `PYTHONPATH=universal_manipulation_interface` and point the
> scripts at the submodule — but copying (step 1) is simplest.

## Key facts

- **Bimanual**: `robot0` = left controller, `robot1` = right controller; single
  shared `camera0_rgb` (head view).
- **Frame**: Unity left-handed (+Y up) → right-handed robot base via
  `S = diag(1,1,-1)`; poses stored absolute.
- **Timestamps**: each pose is matched to the image whose *capture* time
  coincides with it (≈ −32 ms residual on the sample data, vs ~152 ms naive).
- **Gripper**: constant placeholder `0.0` (closed) — replace with a real
  trigger channel before training a grasping task.
- **Data not included**: provide your own `vr_dataset/` recordings; the large
  `dataset.zarr.zip` is regenerable.

See [`scripts_vr_pipeline/README.md`](scripts_vr_pipeline/README.md) for the
full pipeline reference, and `docs/superpowers/` for the design spec and plan.
