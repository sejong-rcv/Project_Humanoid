# VR → UMI Dataset Pipeline

Convert **MetaQuest VR recordings** (a fixed head-camera RGB stream + two 6-DoF
controller poses) into a **UMI-style replay buffer** (`dataset.zarr.zip`) that
trains directly with this repo's bimanual diffusion-policy pipeline
(`train.py` + `diffusion_policy.dataset.umi_dataset.UmiDataset`).

Because the Quest already provides metric 6-DoF controller poses, this pipeline
**replaces the entire GoPro + ORB-SLAM3 front-end** — the SLAM steps
(`scripts_slam_pipeline/00`–`06`) and the ArUco/gripper-mask logic in step `07`
are **not used**. A single converter reads the raw recordings and writes the
replay buffer directly.

- Design spec: [`docs/superpowers/specs/2026-06-12-vr-to-umi-dataset-design.md`](../docs/superpowers/specs/2026-06-12-vr-to-umi-dataset-design.md)
- Implementation plan: [`docs/superpowers/plans/2026-06-12-vr-to-umi-dataset-framework.md`](../docs/superpowers/plans/2026-06-12-vr-to-umi-dataset-framework.md)

---

## Quickstart

```bash
conda activate umi

# 1) Convert a session (a folder of recording_* dirs) into a replay buffer
python run_vr_pipeline.py vr_dataset --target_hz 30 --gripper_width 0.0
#   -> writes vr_dataset/dataset.zarr.zip

# 2) Train the bimanual diffusion policy on it
python train.py \
  --config-name=train_diffusion_unet_umi_bimanual_workspace \
  task=umi_bimanual_vr
```

---

## Input format

One session is a folder of recordings; each recording is one episode:

```
vr_dataset/
  recording_000/
    trajectory.json
    left_camera/000000.png … 000053.png   # 1280x960 PNG, one per sample
  recording_001/
    ...
```

`trajectory.json` (per recording):

- Top level: `session_id`, `recording_index`, `saved_camera` (`"left"`),
  `sample_count`, and `trajectory` — a list with one entry per sample.
- Each trajectory entry contains: `left_controller`, `right_controller`
  (both with `position{x,y,z}` in meters + `rotation_xyzw` quaternion, in
  **Unity left-handed, +Y up** coordinates), `head`, `left_camera`,
  `right_camera`, and `saved_camera_image` (the saved PNG's path + timestamps).
  `target_controller` is ignored.
- Clocks used: each stream carries `recording_time_since_start` (the master
  clock). The saved image's true capture time comes from the saved camera's
  `camera_time_since_record_start` (see [Timestamp matching](#timestamp-matching)).

## Output format (the UMI replay-buffer contract)

`dataset.zarr.zip` holds, per timestep across all episodes (`robot0` = **left**
controller, `robot1` = **right**):

| Key | Shape | dtype | Notes |
|---|---|---|---|
| `camera0_rgb` | `(N, 224, 224, 3)` | uint8 | single shared head view, JpegXL-compressed |
| `robot{0,1}_eef_pos` | `(N, 3)` | float32 | base-frame position (m) |
| `robot{0,1}_eef_rot_axis_angle` | `(N, 3)` | float32 | axis-angle rotation |
| `robot{0,1}_gripper_width` | `(N, 1)` | float32 | constant placeholder (`--gripper_width`) |
| `robot{0,1}_demo_start_pose` / `_demo_end_pose` | `(N, 6)` | float32 | episode start/end eef pose |

The 20-dim action (`2 × [3 pos + 6D rot + 1 gripper]`) and the cross-arm
`_wrt0/_wrt1` features are **derived at load time** by `UmiDataset` /
`SequenceSampler` — the converter does **not** store an `action` key.

---

## How it works

`scripts_vr_pipeline/00_generate_replay_buffer_vr.py`, per recording:

1. **Parse** `trajectory.json` (`umi.common.vr_util.load_vr_trajectory`).
2. **Build a uniform output clock** at `--target_hz` over the window common to
   both controllers and the image stream.
3. **Resample controller poses** onto that clock with `PoseInterpolator`
   (Slerp for rotation), after converting Unity → robot base frame.
4. **Match the nearest image** to each output step by capture time and
   **hold/copy** it (decoded once); resize `1280x960 → 224x224`
   (`get_image_transform`, center-crop) and JpegXL-compress.
5. **Gripper width** = constant (`--gripper_width`, default `0.0` = closed).
6. **Write** one episode per recording into the `ReplayBuffer`, with
   `demo_start/end_pose` = the episode's first/last eef pose.

`run_vr_pipeline.py` is a thin wrapper that globs `recording_*` in a session
and invokes the converter, writing `<session>/dataset.zarr.zip`.

### Coordinate frame (Unity → robot base)

Unity is left-handed (+X right, +Y up, +Z forward); the robot base is
right-handed. Conversion negates Z via `S = diag(1, 1, -1)`, applied to both
position (`p → Sp`) and rotation (`R → S R S`) — a proper rotation that
preserves the relation `S·(R·v) == (SRS)·(S·v)`. An optional `tx_base_unity`
rigid transform (default identity, applied **after** the flip, in the
right-handed frame) can align the world origin to your robot base. Poses are
stored **absolute** in this frame; `obs_pose_repr` / `action_pose_repr` (abs
vs relative) are chosen at train time in the task config.

### Timestamp matching

The Quest logs poses and images on the master clock, but a saved image is
captured slightly **before** its trajectory entry's pose is sampled (~150 ms on
the sample data). The converter matches each output pose to the image whose
**capture** time coincides with it (`camera_time_since_record_start`), which
pulls the correctly-aligned (usually forward) frame. On the sample recording
this yields a real pose↔image content lag of **≈ −32 ms mean** (effectively
aligned), versus ~152 ms for naive same-index pairing. The task config sets
`dataset_frequeny: 0`, so UMI's latency-step compensation is off and the stored
image/pose pairing is used as-is — hence we align them directly at conversion.

---

## CLI / options

`scripts_vr_pipeline/00_generate_replay_buffer_vr.py`:

| Option | Default | Meaning |
|---|---|---|
| `INPUT...` | — | one or more recording dirs (positional) |
| `-o, --output` | required | output `.zarr.zip` path |
| `--target_hz` | `30.0` | output sample rate in Hz (e.g. 15 or 30) |
| `-or, --out_res` | `224,224` | image output resolution (keep 224; the task config hard-codes `[3,224,224]`) |
| `--gripper_width` | `0.0` | constant gripper width in meters (`0.0` = closed) |
| `--robot0` | `left` | which controller maps to `robot0` |

`run_vr_pipeline.py SESSION_DIR [--target_hz 30] [--gripper_width 0.0]`.

## Task config

`diffusion_policy/config/task/umi_bimanual_vr.yaml` is a single-camera bimanual
config: it is `umi_bimanual.yaml` with `camera1_rgb` removed (one shared
`camera0_rgb`) and `dataset_path: vr_dataset/dataset.zarr.zip`. Action shape is
`[20]`; dataset target is `umi_dataset.UmiDataset`.

---

## Files

| Path | Responsibility |
|---|---|
| `umi/common/vr_util.py` | Parsing + Unity→base conversion + output clock + nearest-image matching + pose resampling (pure functions) |
| `scripts_vr_pipeline/00_generate_replay_buffer_vr.py` | The converter |
| `run_vr_pipeline.py` | Session runner |
| `diffusion_policy/config/task/umi_bimanual_vr.yaml` | Single-camera bimanual task config |
| `tests/test_vr_util.py` | Unit tests for `vr_util` |
| `tests/test_vr_converter.py` | Converter integration test (produces + validates a zarr) |
| `tests/test_vr_dataset_integration.py` | Loads the zarr through `UmiDataset`; asserts batch shapes |

## Testing

```bash
conda activate umi
python -m pytest tests/test_vr_util.py tests/test_vr_converter.py \
  tests/test_vr_dataset_integration.py -v \
  -p no:launch_testing -p no:launch_ros
```

> The `-p no:launch_testing -p no:launch_ros` flags suppress stray ROS 2 pytest
> plugins that may be present in the env; omit them if you don't have ROS 2
> installed. The standalone `python tests/<file>.py` form needs no flags.

## Environment notes

Built from the repo's `conda_environment.yaml` (`conda env create -f
conda_environment.yaml`, env name `umi`). Two version pins are required on top
of that yaml so the training stack imports cleanly:

```bash
conda run -n umi pip install "huggingface_hub==0.16.4" "protobuf==3.20.3"
```

- `huggingface_hub==0.16.4` — `diffusers 0.18.2` imports `cached_download`,
  removed in newer hub versions.
- `protobuf==3.20.3` — `wandb 0.15.8`'s generated protobuf is incompatible with
  protobuf ≥ 4 (`wandb_internal_pb2 has no attribute 'Result'`).

(The remaining pip-resolver warnings about google-api libs wanting protobuf ≥ 4
are harmless — those packages are not used by data conversion or training.)

---

## Limitations & production notes

- **Gripper is a constant placeholder** (`0.0`, closed). A policy trained this
  way cannot actuate a gripper. Add a real analog trigger/grip channel to the
  capture and map it to `gripper_width` before training a grasping task.
- **Capture rate**: the sample clip is ~5 Hz; at `--target_hz 30` each image is
  held across ~6 output steps (upsampling). Capture at 15–30 Hz for real
  datasets.
- **Fixed-camera assumption**: the policy sees a fixed view and grounds it to
  absolute poses, so the camera↔base relationship must stay consistent within
  and across recordings. Keep the Quest head still / mounted. (The per-frame
  head/camera pose is parsed and available if a camera-relative mode is added
  later.)
- **Single recording → empty validation split** (`val_ratio` rounds to 0 val
  episodes). Provide multiple recordings for a real train/val split.
- **Real-robot deployment is out of scope.** The trained policy consumes the
  obs dict (same keys as training) and emits the 20-dim action; executing that
  on a physical robot is handled separately.
