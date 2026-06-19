# VR → UMI Dataset Framework — Design

**Date:** 2026-06-12
**Status:** Approved design (pre-implementation)
**Scope owner:** Yeongkyu Kim

## 1. Goal

Convert raw MetaQuest VR recordings (fixed-camera RGB images + two 6-DoF
controller poses) into a UMI-style replay buffer (`dataset.zarr.zip`) that
trains directly with this repo's bimanual diffusion-policy pipeline
(`train.py` + `umi_dataset.UmiDataset`), and whose observation/action
conventions are suitable for inference with the trained policy.

The VR rig replaces the GoPro + ORB-SLAM3 front-end: because the Quest already
provides metric 6-DoF controller poses, **the entire SLAM pipeline (steps
00–06) and the ArUco/gripper-mask logic in step 07 are bypassed.**

## 2. Scope

**In scope**
- Parse VR recordings and produce a valid UMI bimanual `dataset.zarr.zip`.
- Time-align images to controller poses; resample to a configurable rate.
- Unity → robot coordinate-frame conversion into a fixed world base frame.
- A single-camera bimanual task config so `train.py` consumes the output.
- A documented inference observation format (what `obs_dict` the trained
  policy expects), so it can be wired into an external execution stack.

**Out of scope**
- Real-robot runtime / execution (driving the arms, real-time control loop,
  robot drivers, camera capture at deploy time). The user handles robot
  execution elsewhere; this project only produces data + the obs/action
  contract.
- A real gripper signal (none exists in the current capture — see §10).

## 3. Target format (the contract this must satisfy)

`train.py` with `config/task/umi_bimanual_vr.yaml` (new, §12) loads a
`dataset.zarr.zip` via `diffusion_policy.dataset.umi_dataset.UmiDataset`.
The dataset class **derives** `action` (shape `[20]` = 2 × [3 pos + 6D rot +
1 gripper]), the cross-arm `_wrt0/_wrt1` features, and the `_wrt_start`
features on the fly. Therefore the replay buffer only needs the **raw
per-arm keys** below (mirroring exactly what `scripts_slam_pipeline/07_*`
writes):

Per concatenated timestep across all episodes:

| Key | Shape | dtype | Notes |
|---|---|---|---|
| `camera0_rgb` | `(N, 224, 224, 3)` | uint8 | JpegXl-compressed, single shared view |
| `robot0_eef_pos` | `(N, 3)` | float32 | left controller, base frame, meters |
| `robot0_eef_rot_axis_angle` | `(N, 3)` | float32 | axis-angle (rotvec) |
| `robot0_gripper_width` | `(N, 1)` | float32 | constant placeholder (§10) |
| `robot0_demo_start_pose` | `(N, 6)` | float32 | episode-start eef pose, broadcast |
| `robot0_demo_end_pose` | `(N, 6)` | float32 | episode-end eef pose, broadcast |
| `robot1_*` | same | | right controller |

Episode boundaries are stored by `ReplayBuffer` (`meta/episode_ends`). The
replay buffer does **not** store `action` — when absent, the `SequenceSampler`
constructs it (per arm) by concatenating `[eef_pos, eef_rot_axis_angle,
gripper_width]` → 7 per robot (14 total for bimanual), which the dataset later
expands to the 20-dim `rotation_6d` action. So the converter writes only the
raw keys above; `action` is synthesized automatically.

## 4. Input format (observed in `vr_dataset/recording_000/`)

```
vr_dataset/
  recording_000/
    trajectory.json
    left_camera/000000.png … 000053.png   # 1280×960 PNG
```

`trajectory.json`:
- Top level: `session_id`, `recording_index`, `started_utc`, `saved_camera`
  (`"left"`), `sample_count`, `trajectory` (list, one entry per sample).
- Each trajectory entry contains sub-objects: `left_controller`,
  `right_controller` (both `valid`), `head`, `left_camera`, `right_camera`,
  `saved_camera_image`. (`target_controller` is always invalid → ignored.)
- Each controller/camera sub-object: `position{x,y,z}` (meters) +
  `rotation_xyzw` quaternion, in **Unity coordinates (left-handed, +Y up,
  +Z forward)**. Multiple clocks: `recording_time_since_start` (master),
  `realtime_since_startup`, UTC strings.
- `saved_camera_image`: `image_png` (path), `width=1280`, `height=960`, and
  the frame's true capture time `camera_time_since_record_start` /
  `timestamp_seconds_monotonic`.

**Measured characteristics of the sample clip** (used to justify the design):
- ~5.2 Hz, 54 frames / 10.16 s (production will be 15 or 30 Hz).
- Image capture precedes its sample's controller pose by **mean ~152 ms**
  (range 36–190 ms) → must be re-aligned.
- Head/camera moved ~10–21 cm during the clip — the camera is **not**
  perfectly fixed in practice; the design assumes a fixed base frame but
  notes this as a data-collection requirement (§8).
- **No gripper/trigger/button signal anywhere** in the JSON (§10).

## 5. Key decisions

| # | Decision | Choice |
|---|---|---|
| D1 | Insertion point | Direct VR → `ReplayBuffer` converter; bypass SLAM 00–06 and step-07 tag/mask logic |
| D2 | Arms | Bimanual; `robot0 = left_controller`, `robot1 = right_controller` (configurable) |
| D3 | Camera | Single shared `camera0_rgb` (custom bimanual config, not two cams) |
| D4 | Base frame | Fixed world base frame; poses stored **absolute** in it (abs/rel chosen at train time via `pose_repr`) |
| D5 | Frame conversion | Unity LH (+Y up) → robot RH base; one configurable `tx_base_unity` rigid transform |
| D6 | Time alignment | Interpolate controller poses onto a uniform output clock; nearest image **copied/held** per output step |
| D7 | Output rate | Configurable `--target_hz` (15 or 30) |
| D8 | Gripper | Fixed to **0.0 (closed)**; converter ready to accept a real trigger channel later |
| D9 | Image resize | `get_image_transform((1280,960),(224,224))` → center-crop 960×960 then resize; JpegXl compress |
| D10 | Episode | One `recording_XXX/` = one episode |

## 6. Architecture

New files (no existing files modified except adding one config):

- **`umi/common/vr_util.py`** — pure helpers:
  - `load_vr_trajectory(json_path)` → structured arrays (per-stream timestamps,
    positions, quaternions, image paths + capture times).
  - `unity_pose_to_base(pos, quat_xyzw, tx_base_unity)` → `(N,6)` pose
    (pos + axis-angle) in the robot base frame, including the LH→RH
    handedness conversion.
  - Reuses `umi.common.pose_util` (`pose_to_mat`/`mat_to_pose`) and
    `umi.common.interpolation_util.PoseInterpolator`.
- **`scripts_vr_pipeline/00_generate_replay_buffer_vr.py`** — the converter
  (mirrors `scripts_slam_pipeline/07_*` use of `ReplayBuffer` + `JpegXl`).
- **`run_vr_pipeline.py`** — thin runner over a `vr_dataset/` of recordings
  (analogous to `run_slam_pipeline.py`).
- **`diffusion_policy/config/task/umi_bimanual_vr.yaml`** — single-camera
  bimanual task config (§12).

## 7. Pipeline (per recording)

1. **Parse** `trajectory.json` via `vr_util.load_vr_trajectory`. Master clock
   = `recording_time_since_start`.
2. **Build pose interpolators**: `PoseInterpolator(t_left, poses_left)` and
   `PoseInterpolator(t_right, poses_right)`, where `poses_*` are converted to
   base-frame `(N,6)` pose (pos + axis-angle) first (§8). Each uses its own
   per-stream timestamps.
3. **Uniform output clock**: `t_out = arange(t_start, t_end, 1/target_hz)`.
4. **Per output step `t_k`**:
   - `robot0_pose`, `robot1_pose` = interpolators sampled at `t_k`.
   - `gripper_width` = constant (`--gripper_width`).
   - **Image**: choose the recording image whose `camera_time_since_record_start`
     is nearest `t_k`; **copy/hold** it (the same PNG may map to multiple
     output steps when the camera is slower than `target_hz`). Resize +
     compress (§9).
5. **Assemble episode_data** with the keys in §3; `demo_start_pose` /
   `demo_end_pose` = the first / last output-step eef pose (per arm),
   broadcast to `(N,6)`.
6. `out_replay_buffer.add_episode(data=episode_data, compressors=...)`.
7. After all recordings: `ReplayBuffer.save_to_store(zarr.ZipStore(output))`.

Image arrays are created with `require_dataset(name='camera0_rgb', shape=(N,
224,224,3), chunks=(1,224,224,3), compressor=JpegXl(level=99), dtype=uint8)`,
exactly as step 07 does.

## 8. Coordinate-frame handling

- **Unity → robot base**: Unity is left-handed (+X right, +Y up, +Z forward);
  the robot base is right-handed. Apply a handedness conversion (axis
  negation) to both `position` and `rotation_xyzw`, then optionally compose a
  fixed `tx_base_unity` rigid transform (default: identity after handedness
  flip) to align the world origin/orientation to the robot base. The exact
  axis-negation convention will be **validated empirically** during
  implementation (e.g., moving a controller "+forward" must map to a
  consistent base-frame axis) and unit-tested.
- **Controller → TCP offset**: optional fixed transform from the controller
  grip pose to the commanded end-effector (default: identity / 0). Exposed as
  a constant so it can be tuned to the real gripper geometry later.
- **Fixed-base assumption / data-collection requirement**: because the policy
  sees a fixed view and grounds it to absolute poses, the camera↔base
  relationship must be **consistent across all recordings**. The Quest head
  must be held still (or mounted) during capture. The per-frame camera pose is
  parsed and available if a camera-relative mode is ever needed, but that mode
  is **not** built now (YAGNI).

## 9. Image handling

- Load PNG (1280×960), apply `get_image_transform(in_res=(1280,960),
  out_res=(224,224))` → center-crop to 960×960, resize to 224×224 (INTER_AREA).
- Compress with `JpegXl(level=99)` into the `camera0_rgb` array (same codec
  registration as step 07: `register_codecs()`).
- No tag inpainting and no gripper masking (irrelevant to a head/external cam).

## 10. Gripper handling

The current capture has **no gripper/trigger signal**. `gripper_width` is
**fixed to 0.0 (closed)** for every frame (`--gripper_width`, meters, default
`0.0`). This is safe with the sampler's `gripper_width_threshold = 0.08` m: a
constant `0.0 < 0.08` only sets the `before_first_grasp` flag to `False` for
all frames, and that flag is consumed in exactly one place
(`sampler.py:181`) — gating the optional `repeat_frame` augmentation, which is
`repeat_frame_prob: 0.0` (disabled) in the bimanual config. **No frames are
skipped and nothing breaks.** The converter is structured so that, when a
per-controller analog trigger/grip value is added to the JSON later, it can be
mapped to `gripper_width` via a calibration with no architectural change.
**A fixed gripper means the trained policy cannot actuate a gripper** —
acceptable for validating training mechanics, but a real grasping policy
requires the real signal.

## 11. CLI / configuration

`scripts_vr_pipeline/00_generate_replay_buffer_vr.py`:
- `input` (one or more `vr_dataset` roots or `recording_XXX` dirs)
- `-o/--output` (zarr path)
- `--target_hz` (default 30; 15 supported)
- `-or/--out_res` (default `224,224`)
- `--gripper_width` (constant placeholder)
- `--robot0` (`left`|`right`, default `left`)
- `-n/--num_workers`

## 12. Task config — `umi_bimanual_vr.yaml`

Derived from `config/task/umi_bimanual.yaml` with **one** camera:
- `obs`: `camera0_rgb`, `robot0_eef_pos`, `robot0_eef_rot_axis_angle`,
  `robot0_gripper_width`, `robot1_eef_pos`, `robot1_eef_rot_axis_angle`,
  `robot1_gripper_width`, plus the derived `_wrt0/_wrt1` and `_wrt_start`
  keys (unchanged from the stock bimanual config).
- Remove `camera1_rgb`.
- `action.shape: [20]`; `dataset._target_: umi_dataset.UmiDataset`;
  `dataset_path` → the converter output.
- `pose_repr`: start from the repo default (`relative`); trying `abs` is
  recommended given the fixed camera, and is a pure train-time toggle (no
  data regeneration needed).

## 13. Inference observation format (for the user's external execution)

So the trained policy can be driven elsewhere, the `obs_dict` it consumes is
the same keys as training, each as a short temporal stack
(`low_dim_obs_horizon`/`img_obs_horizon`, default 2):
`camera0_rgb` `(T,3,224,224)` float [0,1]; `robot0_eef_pos` `(T,3)`,
`robot0_eef_rot_axis_angle` `(T,3 or 6 per rotation_rep)`,
`robot0_gripper_width` `(T,1)`, and the `robot1_*` equivalents — all in the
**same base frame, units, and conventions** produced by the converter. The
policy outputs a `(action_horizon, 20)` tensor decoded as 2 × [3 pos + 6D rot
+ 1 gripper] under the configured `pose_repr`. Producing robot motion from
that action is out of scope.

## 14. Verification / success criteria

1. **Unit test** (`tests/`): synthetic controller trajectory + offset image
   timestamps → assert the converter's interpolation reduces image/pose
   misalignment to interpolation error (≪ the raw ~152 ms).
2. **Frame test**: a controller motion along a known Unity axis maps to the
   expected base-frame axis (locks the LH→RH convention).
3. **Smoke test**: run the converter on `vr_dataset/recording_000` → produce
   `dataset.zarr.zip` → load with `UmiDataset` (no shape/key errors) → run
   `train.py task=umi_bimanual_vr` for a few steps and confirm a loss is
   produced and decreases. (Single 54-frame episode is enough to prove
   plumbing, not to learn a task.)

## 15. Open items / future work

- Add a real gripper channel to the capture and a trigger→width calibration.
- Domain gap between Quest passthrough imagery and any real deployment camera.
- Optional camera-relative pose mode (per-frame camera pose already parsed).
- Higher capture rate (≥15–30 Hz) for production datasets.
