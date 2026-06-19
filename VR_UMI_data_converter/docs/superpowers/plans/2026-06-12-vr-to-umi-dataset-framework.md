# VR → UMI Dataset Framework Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Convert MetaQuest bimanual VR recordings (fixed-camera PNGs + two 6-DoF controller poses) into a UMI replay buffer (`dataset.zarr.zip`) that trains directly with `umi_dataset.UmiDataset` and the bimanual diffusion-policy workspace.

**Architecture:** A small pure-function helper module (`umi/common/vr_util.py`) does JSON parsing, Unity→robot frame conversion, and timestamp resampling/image-matching. A single converter script writes the replay buffer directly via UMI's `ReplayBuffer` API (bypassing SLAM steps 00–06 and step-07 tag/mask logic). A thin runner globs recordings; a custom single-camera bimanual task config makes `train.py` consume the output.

**Tech Stack:** Python, NumPy, SciPy (`scipy.spatial.transform`, `scipy.interpolate`), OpenCV, Zarr + numcodecs (JpegXl), Click, Hydra/OmegaConf, PyTorch (existing UMI/diffusion_policy stack in the `umi` conda env).

> **Note on commits:** The user has deprioritized git ("don't mind about git"). Commit steps below are **optional checkpoints** — run them if you want history, skip them otherwise. Nothing in the plan depends on committing.

> **Reference — the exact replay-buffer contract** (from `scripts_slam_pipeline/07_generate_replay_buffer.py` and `diffusion_policy/common/sampler.py`): the converter writes, per episode, only these raw keys. `action` is **not** stored — the `SequenceSampler` builds it from `[eef_pos, eef_rot_axis_angle, gripper_width]`.
> - `camera0_rgb` `(N,224,224,3)` uint8 (JpegXl)
> - `robot{0,1}_eef_pos` `(N,3)` f32 · `robot{0,1}_eef_rot_axis_angle` `(N,3)` f32 (axis-angle)
> - `robot{0,1}_gripper_width` `(N,1)` f32 · `robot{0,1}_demo_start_pose` / `_demo_end_pose` `(N,6)` f32

---

## File Structure

| Path | Responsibility | Action |
|---|---|---|
| `umi/common/vr_util.py` | Pure helpers: parse trajectory.json, Unity→base frame conversion, output clock, nearest-image matching, pose resampling | Create |
| `tests/test_vr_util.py` | Unit tests for every `vr_util` function | Create |
| `scripts_vr_pipeline/00_generate_replay_buffer_vr.py` | Converter: recordings → `dataset.zarr.zip` | Create |
| `tests/test_vr_converter.py` | Integration test: run converter, validate zarr | Create |
| `run_vr_pipeline.py` | Thin runner: glob `recording_*`, invoke converter | Create |
| `diffusion_policy/config/task/umi_bimanual_vr.yaml` | Single-camera bimanual task config | Create |
| `tests/test_vr_dataset_integration.py` | Load produced zarr with `UmiDataset`, assert batch shapes | Create |

**Mapping convention (decision D2):** `robot0 = left_controller`, `robot1 = right_controller` (configurable via `--robot0`).

**Environment:** all commands run from repo root in the `umi` conda env (`conda activate umi`). Tests are plain `pytest`-discoverable functions (pytest 6.2.5 is installed) that also run standalone via `python tests/<file>.py`.

---

## Task 1: `vr_util.load_vr_trajectory`

Parse a recording's `trajectory.json` into per-stream NumPy arrays. Image paths in the JSON (`saved_camera_image.image_png`, e.g. `"recording_000/left_camera/000000.png"`) are relative to the **parent** of the recording dir.

**Files:**
- Create: `umi/common/vr_util.py`
- Test: `tests/test_vr_util.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_vr_util.py`:

```python
# %%
import sys
import os
ROOT_DIR = os.path.dirname(os.path.dirname(__file__))
sys.path.append(ROOT_DIR)
os.chdir(ROOT_DIR)

import numpy as np
import scipy.spatial.transform as st
from umi.common.vr_util import load_vr_trajectory


def test_load_vr_trajectory():
    data = load_vr_trajectory('vr_dataset/recording_000')
    N = 54
    assert data['left_pos'].shape == (N, 3)
    assert data['left_quat'].shape == (N, 4)
    assert data['right_pos'].shape == (N, 3)
    assert data['right_quat'].shape == (N, 4)
    assert data['left_t'].shape == (N,)
    assert data['right_t'].shape == (N,)
    assert data['img_t'].shape == (N,)
    assert len(data['img_paths']) == N
    # controller timestamps strictly increasing
    assert np.all(np.diff(data['left_t']) > 0)
    # quaternions are roughly unit norm
    assert np.allclose(np.linalg.norm(data['left_quat'], axis=-1), 1.0, atol=1e-3)
    # every referenced image file exists
    assert all(os.path.isfile(p) for p in data['img_paths'])


if __name__ == "__main__":
    test_load_vr_trajectory()
    print("ok")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python tests/test_vr_util.py`
Expected: FAIL with `ModuleNotFoundError: No module named 'umi.common.vr_util'`

- [ ] **Step 3: Write minimal implementation**

Create `umi/common/vr_util.py`:

```python
import os
import json
import pathlib
import numpy as np


def load_vr_trajectory(recording_dir):
    """Parse one VR recording's trajectory.json into per-stream arrays.

    Returns a dict with:
      left_pos/right_pos   (N,3)  Unity position (meters)
      left_quat/right_quat (N,4)  Unity rotation, xyzw
      left_t/right_t       (N,)   per-controller recording_time_since_start
      img_paths            list[str] absolute paths to the saved PNGs
      img_t                (N,)   image capture time in the recording clock
    """
    recording_dir = pathlib.Path(os.path.expanduser(recording_dir)).absolute()
    d = json.load(open(recording_dir / 'trajectory.json'))
    traj = d['trajectory']
    # image_png paths are relative to the parent of the recording dir
    img_root = recording_dir.parent
    cam_key = d['saved_camera'] + '_camera'  # e.g. 'left_camera'

    def vec3(o):
        return [o['x'], o['y'], o['z']]

    def quat(o):
        return [o['x'], o['y'], o['z'], o['w']]

    out = {
        'left_pos': [], 'left_quat': [], 'left_t': [],
        'right_pos': [], 'right_quat': [], 'right_t': [],
        'img_paths': [], 'img_t': [],
    }
    for e in traj:
        for name in ('left', 'right'):
            c = e[name + '_controller']
            out[name + '_pos'].append(vec3(c['position']))
            out[name + '_quat'].append(quat(c['rotation_xyzw']))
            out[name + '_t'].append(c['recording_time_since_start'])
        out['img_paths'].append(str(img_root / e['saved_camera_image']['image_png']))
        cam = e[cam_key]
        if cam.get('has_camera_time_since_record_start', False):
            out['img_t'].append(cam['camera_time_since_record_start'])
        else:
            out['img_t'].append(e['saved_camera_image']['recording_time_since_start'])

    for k in ('left_pos', 'left_quat', 'left_t',
              'right_pos', 'right_quat', 'right_t', 'img_t'):
        out[k] = np.asarray(out[k], dtype=np.float64)
    return out
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python tests/test_vr_util.py`
Expected: prints `ok`

- [ ] **Step 5 (optional): Commit**

```bash
git add umi/common/vr_util.py tests/test_vr_util.py
git commit -m "feat(vr): parse MetaQuest trajectory.json into per-stream arrays"
```

---

## Task 2: `vr_util.unity_pose_to_base`

Convert Unity (left-handed, +Y up) controller poses to a right-handed robot base frame, returning `(N,6)` pose = position + axis-angle. Handedness is flipped by negating Z via `S = diag(1,1,-1)`, applied to both position (`p → S p`) and rotation (`R → S R S`), which preserves the defining property `S·(R·v) == (S R S)·(S·v)`. An optional `tx_base_unity` 4×4 rigid transform re-aligns the world to the robot base (default: identity).

**Files:**
- Modify: `umi/common/vr_util.py`
- Test: `tests/test_vr_util.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_vr_util.py` (add before the `__main__` block, and add the calls into `__main__`):

```python
def test_unity_pose_to_base_identity():
    from umi.common.vr_util import unity_pose_to_base
    pos = np.array([[1.0, 2.0, 3.0]])
    quat = np.array([[0.0, 0.0, 0.0, 1.0]])  # identity, xyzw
    pose = unity_pose_to_base(pos, quat)
    assert pose.shape == (1, 6)
    assert np.allclose(pose[0, :3], [1.0, 2.0, -3.0])   # z negated
    assert np.allclose(pose[0, 3:], [0.0, 0.0, 0.0])    # identity rotation


def test_unity_pose_to_base_consistency():
    from umi.common.vr_util import unity_pose_to_base
    rng = np.random.default_rng(0)
    quat = st.Rotation.random(5, random_state=0).as_quat()  # xyzw
    pos = rng.normal(size=(5, 3))
    pose = unity_pose_to_base(pos, quat)
    S = np.diag([1.0, 1.0, -1.0])
    v = rng.normal(size=3)
    R_u = st.Rotation.from_quat(quat).as_matrix()             # (5,3,3)
    R_rh = st.Rotation.from_rotvec(pose[:, 3:]).as_matrix()   # (5,3,3)
    lhs = np.einsum('nij,j->ni', R_u, v) @ S.T               # S @ (R_u v)
    rhs = np.einsum('nij,j->ni', R_rh, S @ v)                # R_rh @ (S v)
    assert np.allclose(lhs, rhs)
    assert np.allclose(pose[:, :3], pos @ S.T)


def test_unity_pose_to_base_tx():
    from umi.common.vr_util import unity_pose_to_base
    pos = np.array([[1.0, 2.0, 3.0]])
    quat = np.array([[0.0, 0.0, 0.0, 1.0]])
    tx = np.eye(4)
    tx[:3, 3] = [10.0, 0.0, 0.0]  # pure translation
    pose = unity_pose_to_base(pos, quat, tx_base_unity=tx)
    assert np.allclose(pose[0, :3], [11.0, 2.0, -3.0])
```

Update the `__main__` block to:

```python
if __name__ == "__main__":
    test_load_vr_trajectory()
    test_unity_pose_to_base_identity()
    test_unity_pose_to_base_consistency()
    test_unity_pose_to_base_tx()
    print("ok")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python tests/test_vr_util.py`
Expected: FAIL with `ImportError: cannot import name 'unity_pose_to_base'`

- [ ] **Step 3: Write minimal implementation**

Append to `umi/common/vr_util.py` (and add the import at the top):

```python
import scipy.spatial.transform as st
from umi.common.pose_util import pos_rot_to_mat, mat_to_pose, transform_pose

UNITY_TO_RH = np.diag([1.0, 1.0, -1.0])  # flip Z: left-handed -> right-handed


def unity_pose_to_base(pos, quat_xyzw, tx_base_unity=None):
    """Unity (LH, +Y up) pose -> (N,6) pos+axis_angle in the robot base frame."""
    pos = np.asarray(pos, dtype=np.float64).reshape(-1, 3)
    quat_xyzw = np.asarray(quat_xyzw, dtype=np.float64).reshape(-1, 4)
    S = UNITY_TO_RH
    pos_rh = pos @ S.T
    R_u = st.Rotation.from_quat(quat_xyzw).as_matrix()   # (N,3,3)
    R_rh = S[None] @ R_u @ S[None]                       # S R S
    pose = mat_to_pose(pos_rot_to_mat(pos_rh, st.Rotation.from_matrix(R_rh)))
    if tx_base_unity is not None:
        pose = transform_pose(np.asarray(tx_base_unity), pose)
    return pose
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python tests/test_vr_util.py`
Expected: prints `ok`

- [ ] **Step 5 (optional): Commit**

```bash
git add umi/common/vr_util.py tests/test_vr_util.py
git commit -m "feat(vr): Unity LH->RH base-frame pose conversion"
```

---

## Task 3: `vr_util` resampling helpers (`build_output_clock`, `match_nearest_image`, `resample_poses`)

These three functions implement the timestamp matching: a uniform output clock, nearest-image selection (copy/hold), and pose interpolation onto the output clock at the image-aligned times.

**Files:**
- Modify: `umi/common/vr_util.py`
- Test: `tests/test_vr_util.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_vr_util.py` (before `__main__`, and add the calls):

```python
def test_build_output_clock():
    from umi.common.vr_util import build_output_clock
    t = build_output_clock(0.0, 1.0, 10.0)
    assert len(t) == 11
    assert np.isclose(t[0], 0.0) and np.isclose(t[-1], 1.0)
    assert np.allclose(np.diff(t), 0.1)


def test_match_nearest_image():
    from umi.common.vr_util import match_nearest_image
    img_t = np.array([0.0, 0.2, 0.4])
    out_t = np.array([0.0, 0.05, 0.15, 0.21, 0.39, 0.5])
    idx = match_nearest_image(img_t, out_t)
    assert list(idx) == [0, 0, 1, 1, 2, 2]   # held/copied to nearest


def test_resample_poses_aligns_to_query_time():
    from umi.common.vr_util import resample_poses
    # linear-in-time trajectory: x(t) = t
    t = np.linspace(0.0, 10.0, 51)
    pos = np.stack([t, np.zeros_like(t), np.zeros_like(t)], axis=-1)
    poses = np.concatenate([pos, np.zeros((len(t), 3))], axis=-1)
    out_t = np.array([3.15])  # a time between samples (the image time)
    out = resample_poses(t, poses, out_t)
    assert out.shape == (1, 6)
    assert np.isclose(out[0, 0], 3.15, atol=1e-6)  # sampled at the query time
```

Update `__main__` to also call `test_build_output_clock()`, `test_match_nearest_image()`, `test_resample_poses_aligns_to_query_time()`.

- [ ] **Step 2: Run test to verify it fails**

Run: `python tests/test_vr_util.py`
Expected: FAIL with `ImportError: cannot import name 'build_output_clock'`

- [ ] **Step 3: Write minimal implementation**

Append to `umi/common/vr_util.py` (add the import at the top):

```python
from umi.common.interpolation_util import PoseInterpolator


def build_output_clock(t_start, t_end, hz):
    """Uniform timeline [t_start, t_end] at `hz` samples/sec (inclusive of t_end)."""
    n = int(np.floor((t_end - t_start) * hz)) + 1
    return t_start + np.arange(n) / hz


def match_nearest_image(img_t, out_t):
    """For each output time, index of the nearest image-capture time (copy/hold)."""
    img_t = np.asarray(img_t)
    out_t = np.asarray(out_t)
    idx = np.searchsorted(img_t, out_t)
    idx = np.clip(idx, 1, len(img_t) - 1)
    left_closer = np.abs(out_t - img_t[idx - 1]) <= np.abs(out_t - img_t[idx])
    idx = np.where(left_closer, idx - 1, idx)
    return idx.astype(np.int64)


def resample_poses(pose_t, poses6, out_t):
    """Interpolate (N,6) pos+axis_angle poses onto out_t (Slerp rotation)."""
    interp = PoseInterpolator(np.asarray(pose_t), np.asarray(poses6))
    return interp(np.asarray(out_t))
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python tests/test_vr_util.py`
Expected: prints `ok`

- [ ] **Step 5: Run all vr_util tests under pytest**

Run: `python -m pytest tests/test_vr_util.py -v`
Expected: 6 passed (`test_load_vr_trajectory`, `test_unity_pose_to_base_identity`, `test_unity_pose_to_base_consistency`, `test_unity_pose_to_base_tx`, `test_build_output_clock`, `test_match_nearest_image`, `test_resample_poses_aligns_to_query_time` — 7 passed total)

- [ ] **Step 6 (optional): Commit**

```bash
git add umi/common/vr_util.py tests/test_vr_util.py
git commit -m "feat(vr): output clock, nearest-image matching, pose resampling"
```

---

## Task 4: Converter script `00_generate_replay_buffer_vr.py`

Reads one or more recording dirs, resamples to `--target_hz`, holds the nearest image per output step, converts poses to the base frame, fixes gripper to `--gripper_width` (default `0.0`), and writes a UMI `ReplayBuffer` to `dataset.zarr.zip` — one episode per recording dir.

**Files:**
- Create: `scripts_vr_pipeline/00_generate_replay_buffer_vr.py`
- Test: `tests/test_vr_converter.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_vr_converter.py`:

```python
# %%
import sys
import os
ROOT_DIR = os.path.dirname(os.path.dirname(__file__))
sys.path.append(ROOT_DIR)
os.chdir(ROOT_DIR)

import subprocess
import numpy as np
import zarr
from diffusion_policy.common.replay_buffer import ReplayBuffer
from diffusion_policy.codecs.imagecodecs_numcodecs import register_codecs
register_codecs()

OUT = 'vr_dataset/_test_out.zarr.zip'


def test_converter_produces_valid_zarr():
    if os.path.exists(OUT):
        os.remove(OUT)
    r = subprocess.run([
        'python', 'scripts_vr_pipeline/00_generate_replay_buffer_vr.py',
        'vr_dataset/recording_000',
        '-o', OUT,
        '--target_hz', '15',
        '--gripper_width', '0.0',
    ])
    assert r.returncode == 0
    assert os.path.exists(OUT)

    with zarr.ZipStore(OUT, mode='r') as zs:
        rb = ReplayBuffer.copy_from_store(src_store=zs, store=zarr.MemoryStore())

    assert rb.n_episodes == 1
    required = [
        'camera0_rgb',
        'robot0_eef_pos', 'robot0_eef_rot_axis_angle', 'robot0_gripper_width',
        'robot0_demo_start_pose', 'robot0_demo_end_pose',
        'robot1_eef_pos', 'robot1_eef_rot_axis_angle', 'robot1_gripper_width',
        'robot1_demo_start_pose', 'robot1_demo_end_pose',
    ]
    for k in required:
        assert k in rb.keys(), f"missing key {k}"

    N = rb['camera0_rgb'].shape[0]
    assert N > 0
    assert rb['camera0_rgb'].shape == (N, 224, 224, 3)
    assert rb['camera0_rgb'].dtype == np.uint8
    assert rb['robot0_eef_pos'].shape == (N, 3)
    assert rb['robot0_eef_rot_axis_angle'].shape == (N, 3)
    assert rb['robot0_gripper_width'].shape == (N, 1)
    assert np.all(rb['robot0_gripper_width'][:] == 0.0)   # closed
    assert np.all(rb['robot1_gripper_width'][:] == 0.0)
    assert rb['robot0_demo_start_pose'].shape == (N, 6)
    # demo_start/end are constant across the episode
    assert np.allclose(rb['robot0_demo_start_pose'][:], rb['robot0_demo_start_pose'][0])

    os.remove(OUT)


if __name__ == "__main__":
    test_converter_produces_valid_zarr()
    print("ok")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python tests/test_vr_converter.py`
Expected: FAIL — converter script does not exist yet (subprocess returns non-zero / `can't open file`).

- [ ] **Step 3: Write the converter**

Create `scripts_vr_pipeline/00_generate_replay_buffer_vr.py`:

```python
# %%
import sys
import os
ROOT_DIR = os.path.dirname(os.path.dirname(__file__))
sys.path.append(ROOT_DIR)
os.chdir(ROOT_DIR)

# %%
import pathlib
import click
import numpy as np
import cv2
import zarr
from tqdm import tqdm

from umi.common.vr_util import (
    load_vr_trajectory,
    unity_pose_to_base,
    build_output_clock,
    match_nearest_image,
    resample_poses,
)
from umi.common.cv_util import get_image_transform
from diffusion_policy.common.replay_buffer import ReplayBuffer
from diffusion_policy.codecs.imagecodecs_numcodecs import register_codecs, JpegXl
register_codecs()


# %%
@click.command()
@click.argument('input', nargs=-1)
@click.option('-o', '--output', required=True, help='Output zarr.zip path')
@click.option('--target_hz', type=float, default=30.0, help='Output sample rate (15 or 30)')
@click.option('-or', '--out_res', type=str, default='224,224')
@click.option('--gripper_width', type=float, default=0.0, help='Constant gripper width (meters); 0.0 = closed')
@click.option('--robot0', type=click.Choice(['left', 'right']), default='left',
              help='Which controller maps to robot0')
def main(input, output, target_hz, out_res, gripper_width, robot0):
    assert len(input) > 0, "provide at least one recording dir"
    out_res = tuple(int(x) for x in out_res.split(','))   # (W, H)
    ow, oh = out_res
    cv2.setNumThreads(1)
    img_tf = get_image_transform(in_res=(1280, 960), out_res=out_res, bgr_to_rgb=True)

    robot0_stream = robot0
    robot1_stream = 'right' if robot0 == 'left' else 'left'

    rb = ReplayBuffer.create_empty_zarr(storage=zarr.MemoryStore())

    for rec in input:
        rec = pathlib.Path(os.path.expanduser(rec)).absolute()
        data = load_vr_trajectory(rec)

        # common valid window across both controllers and the image stream
        t_start = max(data['left_t'][0], data['right_t'][0], data['img_t'][0])
        t_end = min(data['left_t'][-1], data['right_t'][-1], data['img_t'][-1])
        out_t = build_output_clock(t_start, t_end, target_hz)
        N = len(out_t)
        assert N > 0, f"empty output window for {rec.name}"

        # poses -> base frame -> resample onto out_t
        streams = dict()
        for name in ('left', 'right'):
            poses6 = unity_pose_to_base(data[f'{name}_pos'], data[f'{name}_quat'])
            streams[name] = resample_poses(data[f'{name}_t'], poses6, out_t)

        # images: nearest by capture time, decoded once and held/copied
        img_idx = match_nearest_image(data['img_t'], out_t)
        imgs = np.empty((N, oh, ow, 3), dtype=np.uint8)
        last_j = -1
        cached = None
        for k, j in enumerate(tqdm(img_idx, desc=rec.name, leave=False)):
            if j != last_j:
                bgr = cv2.imread(data['img_paths'][int(j)])
                assert bgr is not None, f"failed to read {data['img_paths'][int(j)]}"
                cached = img_tf(bgr)
                last_j = int(j)
            imgs[k] = cached

        ep = {'camera0_rgb': imgs}
        for rid, sname in [(0, robot0_stream), (1, robot1_stream)]:
            p = streams[sname]
            ep[f'robot{rid}_eef_pos'] = p[:, :3].astype(np.float32)
            ep[f'robot{rid}_eef_rot_axis_angle'] = p[:, 3:].astype(np.float32)
            ep[f'robot{rid}_gripper_width'] = np.full((N, 1), gripper_width, dtype=np.float32)
            ep[f'robot{rid}_demo_start_pose'] = np.broadcast_to(
                p[0], (N, 6)).astype(np.float32).copy()
            ep[f'robot{rid}_demo_end_pose'] = np.broadcast_to(
                p[-1], (N, 6)).astype(np.float32).copy()

        rb.add_episode(
            data=ep,
            chunks={'camera0_rgb': (1, oh, ow, 3)},
            compressors={'camera0_rgb': JpegXl(level=99, numthreads=1)},
        )
        print(f"{rec.name}: {N} steps @ {target_hz} Hz")

    if os.path.isfile(output):
        click.confirm(f'Output {output} exists! Overwrite?', abort=True)
    with zarr.ZipStore(output, mode='w') as zip_store:
        rb.save_to_store(store=zip_store)
    print(f"Saved {rb.n_episodes} episodes, {rb.n_steps} steps -> {output}")


# %%
if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python tests/test_vr_converter.py`
Expected: prints `ok` (and `recording_000: <N> steps @ 15.0 Hz` from the converter).

- [ ] **Step 5: Sanity-run the converter at the default rate**

Run: `python scripts_vr_pipeline/00_generate_replay_buffer_vr.py vr_dataset/recording_000 -o vr_dataset/dataset.zarr.zip --target_hz 30 --gripper_width 0.0`
Expected: prints `Saved 1 episodes, <N> steps -> vr_dataset/dataset.zarr.zip` and the file exists.

- [ ] **Step 6 (optional): Commit**

```bash
git add scripts_vr_pipeline/00_generate_replay_buffer_vr.py tests/test_vr_converter.py
git commit -m "feat(vr): direct converter VR recordings -> UMI replay buffer"
```

---

## Task 5: Runner `run_vr_pipeline.py`

Convenience entrypoint mirroring `run_slam_pipeline.py`: globs `recording_*` dirs in a session and invokes the converter, writing `<session>/dataset.zarr.zip`.

**Files:**
- Create: `run_vr_pipeline.py`
- Test: manual (Step 2)

- [ ] **Step 1: Write the runner**

Create `run_vr_pipeline.py`:

```python
"""
Convert a VR session (folder of recording_* dirs) into a UMI replay buffer.
python run_vr_pipeline.py vr_dataset
"""
import sys
import os
ROOT_DIR = os.path.dirname(__file__)
sys.path.append(ROOT_DIR)
os.chdir(ROOT_DIR)

import pathlib
import click
import subprocess


@click.command()
@click.argument('session_dir')
@click.option('--target_hz', type=float, default=30.0)
@click.option('--gripper_width', type=float, default=0.0)
def main(session_dir, target_hz, gripper_width):
    session = pathlib.Path(os.path.expanduser(session_dir)).absolute()
    recordings = sorted(str(p) for p in session.glob('recording_*') if p.is_dir())
    assert len(recordings) > 0, f"no recording_* dirs in {session}"
    output = str(session / 'dataset.zarr.zip')
    script = pathlib.Path(ROOT_DIR).joinpath(
        'scripts_vr_pipeline', '00_generate_replay_buffer_vr.py')
    assert script.is_file()
    cmd = ['python', str(script), *recordings,
           '-o', output,
           '--target_hz', str(target_hz),
           '--gripper_width', str(gripper_width)]
    result = subprocess.run(cmd)
    assert result.returncode == 0
    print(f"Done -> {output}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run the runner end-to-end**

Run: `python run_vr_pipeline.py vr_dataset --target_hz 30 --gripper_width 0.0`
Expected: prints `recording_000: <N> steps @ 30.0 Hz`, then `Saved 1 episodes ...`, then `Done -> .../vr_dataset/dataset.zarr.zip`.

- [ ] **Step 3 (optional): Commit**

```bash
git add run_vr_pipeline.py
git commit -m "feat(vr): session runner over recording_* dirs"
```

---

## Task 6: Task config `umi_bimanual_vr.yaml`

A single-camera bimanual task config: identical to `umi_bimanual.yaml` but with `camera1_rgb` removed and `dataset_path` pointing at the converter output. Action stays `[20]`; dataset stays `umi_dataset.UmiDataset`.

**Files:**
- Create: `diffusion_policy/config/task/umi_bimanual_vr.yaml`
- Test: covered by Task 7

- [ ] **Step 1: Create the config**

Create `diffusion_policy/config/task/umi_bimanual_vr.yaml`:

```yaml
name: umi

camera_obs_latency: 0.125
robot_obs_latency: 0.0001
gripper_obs_latency: 0.02
dataset_frequeny: 0 #59.94
obs_down_sample_steps: 3 # 3, 1

low_dim_obs_horizon: 2
img_obs_horizon: 2
action_horizon: 16
ignore_proprioception: False

shape_meta: &shape_meta
  # acceptable types: rgb, low_dim
  obs:
    camera0_rgb:
      shape: [3, 224, 224]
      horizon: ${task.img_obs_horizon} # int
      latency_steps: 0 # float
      down_sample_steps: ${task.obs_down_sample_steps} # int
      type: rgb
      ignore_by_policy: False
    robot0_eef_pos:
      shape: [3]
      horizon: ${task.low_dim_obs_horizon} # int
      latency_steps: ${eval:'(${task.camera_obs_latency} - ${task.robot_obs_latency}) * ${task.dataset_frequeny}'} # float
      down_sample_steps: ${task.obs_down_sample_steps} # float
      type: low_dim
      ignore_by_policy: ${task.ignore_proprioception}
    robot0_eef_rot_axis_angle:
      raw_shape: [3]
      shape: [6]
      horizon: ${task.low_dim_obs_horizon} # int
      latency_steps: ${eval:'(${task.camera_obs_latency} - ${task.robot_obs_latency}) * ${task.dataset_frequeny}'} # float
      down_sample_steps: ${task.obs_down_sample_steps} # float
      type: low_dim
      rotation_rep: rotation_6d
      ignore_by_policy: ${task.ignore_proprioception}
    robot0_gripper_width:
      shape: [1]
      horizon: ${task.low_dim_obs_horizon} # int
      latency_steps: ${eval:'(${task.camera_obs_latency} - ${task.gripper_obs_latency}) * ${task.dataset_frequeny}'} # float
      down_sample_steps: ${task.obs_down_sample_steps} # float
      type: low_dim
      ignore_by_policy: ${task.ignore_proprioception}
    robot1_eef_pos:
      shape: [3]
      horizon: ${task.low_dim_obs_horizon} # int
      latency_steps: ${eval:'(${task.camera_obs_latency} - ${task.robot_obs_latency}) * ${task.dataset_frequeny}'} # float
      down_sample_steps: ${task.obs_down_sample_steps} # float
      type: low_dim
      ignore_by_policy: ${task.ignore_proprioception}
    robot1_eef_rot_axis_angle:
      raw_shape: [3]
      shape: [6]
      horizon: ${task.low_dim_obs_horizon} # int
      latency_steps: ${eval:'(${task.camera_obs_latency} - ${task.robot_obs_latency}) * ${task.dataset_frequeny}'} # float
      down_sample_steps: ${task.obs_down_sample_steps} # float
      type: low_dim
      rotation_rep: rotation_6d
      ignore_by_policy: ${task.ignore_proprioception}
    robot1_gripper_width:
      shape: [1]
      horizon: ${task.low_dim_obs_horizon} # int
      latency_steps: ${eval:'(${task.camera_obs_latency} - ${task.gripper_obs_latency}) * ${task.dataset_frequeny}'} # float
      down_sample_steps: ${task.obs_down_sample_steps} # float
      type: low_dim
      ignore_by_policy: ${task.ignore_proprioception}

    robot0_eef_pos_wrt1:
      shape: [3]
      horizon: ${task.low_dim_obs_horizon} # int
      latency_steps: ${eval:'(${task.camera_obs_latency} - ${task.robot_obs_latency}) * ${task.dataset_frequeny}'} # float
      down_sample_steps: ${task.obs_down_sample_steps} # float
      type: low_dim
      ignore_by_policy: ${task.ignore_proprioception}
    robot0_eef_rot_axis_angle_wrt1:
      raw_shape: [3]
      shape: [6]
      horizon: ${task.low_dim_obs_horizon} # int
      latency_steps: ${eval:'(${task.camera_obs_latency} - ${task.robot_obs_latency}) * ${task.dataset_frequeny}'} # float
      down_sample_steps: ${task.obs_down_sample_steps} # float
      type: low_dim
      ignore_by_policy: ${task.ignore_proprioception}
    robot1_eef_pos_wrt0:
      shape: [3]
      horizon: ${task.low_dim_obs_horizon} # int
      latency_steps: ${eval:'(${task.camera_obs_latency} - ${task.robot_obs_latency}) * ${task.dataset_frequeny}'} # float
      down_sample_steps: ${task.obs_down_sample_steps} # float
      type: low_dim
      ignore_by_policy: ${task.ignore_proprioception}
    robot1_eef_rot_axis_angle_wrt0:
      raw_shape: [3]
      shape: [6]
      horizon: ${task.low_dim_obs_horizon} # int
      latency_steps: ${eval:'(${task.camera_obs_latency} - ${task.robot_obs_latency}) * ${task.dataset_frequeny}'} # float
      down_sample_steps: ${task.obs_down_sample_steps} # float
      type: low_dim
      ignore_by_policy: ${task.ignore_proprioception}

  action:
    shape: [20]
    horizon: ${task.action_horizon}
    latency_steps: 0 # float
    down_sample_steps: ${task.obs_down_sample_steps} # int
    rotation_rep: rotation_6d

task_name: &task_name umi
dataset_path: &dataset_path vr_dataset/dataset.zarr.zip
pose_repr: &pose_repr
  obs_pose_repr: relative # abs or rel
  action_pose_repr: relative # abs or rel or delta

env_runner:
  _target_: diffusion_policy.env_runner.real_pusht_image_runner.RealPushTImageRunner

dataset:
  _target_: diffusion_policy.dataset.umi_dataset.UmiDataset
  shape_meta: *shape_meta
  dataset_path: *dataset_path
  cache_dir: null
  pose_repr: *pose_repr
  action_padding: False
  temporally_independent_normalization: False
  repeat_frame_prob: 0.0
  seed: 42
  val_ratio: 0.05
```

- [ ] **Step 2: Sanity-check the YAML parses and resolves**

Run:
```bash
python -c "
from omegaconf import OmegaConf
OmegaConf.register_new_resolver('eval', eval, replace=True)
cfg = OmegaConf.load('diffusion_policy/config/task/umi_bimanual_vr.yaml')
cfg = OmegaConf.create({'task': cfg})
OmegaConf.resolve(cfg)
sm = OmegaConf.to_container(cfg.task.shape_meta, resolve=True)
assert 'camera1_rgb' not in sm['obs']
assert sm['action']['shape'] == [20]
assert sm['obs']['camera0_rgb']['shape'] == [3,224,224]
print('config ok')
"
```
Expected: prints `config ok`.

- [ ] **Step 3 (optional): Commit**

```bash
git add diffusion_policy/config/task/umi_bimanual_vr.yaml
git commit -m "feat(vr): single-camera bimanual task config"
```

---

## Task 7: Dataset integration test + training smoke test

Prove the produced zarr loads through `UmiDataset` with the new config and yields correctly-shaped batches, then run `train.py` for a few steps.

**Files:**
- Create: `tests/test_vr_dataset_integration.py`
- Prereq: `vr_dataset/dataset.zarr.zip` exists (Task 4 Step 5 or Task 5 Step 2)

- [ ] **Step 1: Write the failing test**

Create `tests/test_vr_dataset_integration.py`:

```python
# %%
import sys
import os
ROOT_DIR = os.path.dirname(os.path.dirname(__file__))
sys.path.append(ROOT_DIR)
os.chdir(ROOT_DIR)

from omegaconf import OmegaConf
from diffusion_policy.dataset.umi_dataset import UmiDataset

OmegaConf.register_new_resolver("eval", eval, replace=True)


def _load_shape_meta():
    cfg = OmegaConf.load('diffusion_policy/config/task/umi_bimanual_vr.yaml')
    cfg = OmegaConf.create({'task': cfg})
    OmegaConf.resolve(cfg)
    return OmegaConf.to_container(cfg.task.shape_meta, resolve=True)


def test_umi_dataset_loads_vr_zarr():
    assert os.path.exists('vr_dataset/dataset.zarr.zip'), \
        "run the converter first (Task 4/5)"
    shape_meta = _load_shape_meta()
    dataset = UmiDataset(
        shape_meta=shape_meta,
        dataset_path='vr_dataset/dataset.zarr.zip',
        pose_repr={'obs_pose_repr': 'relative', 'action_pose_repr': 'relative'},
        val_ratio=0.0,
    )
    assert len(dataset) > 0
    batch = dataset[0]
    assert set(batch.keys()) == {'obs', 'action'}
    assert tuple(batch['action'].shape) == (16, 20)
    obs = batch['obs']
    assert tuple(obs['camera0_rgb'].shape) == (2, 3, 224, 224)
    assert 'robot0_eef_pos' in obs and 'robot1_eef_pos' in obs
    assert 'camera1_rgb' not in obs

    # normalizer fits without error
    _ = dataset.get_normalizer()


if __name__ == "__main__":
    test_umi_dataset_loads_vr_zarr()
    print("ok")
```

- [ ] **Step 2: Run test to verify it fails (if zarr missing) then passes**

Run: `python tests/test_vr_dataset_integration.py`
Expected: prints `ok`. (If it asserts "run the converter first", run Task 5 Step 2, then rerun.)

- [ ] **Step 3: Training smoke test (debug mode, a few steps)**

`training.debug=True` is honored by the workspace (`train_diffusion_unet_image_workspace.py:198`) and shrinks the run to `num_epochs=2, max_train_steps=3, max_val_steps=3, rollout_every=1`. The task's `env_runner` (`RealPushTImageRunner.run()`) is a no-op stub (`return dict()`), so the debug rollout is harmless. `persistent_workers` **must** be `False` whenever `num_workers=0` (else the DataLoader raises).

Run:
```bash
WANDB_MODE=offline HYDRA_FULL_ERROR=1 python train.py \
  --config-name=train_diffusion_unet_umi_bimanual_workspace \
  task=umi_bimanual_vr \
  training.debug=True \
  dataloader.batch_size=2 dataloader.num_workers=0 dataloader.persistent_workers=False \
  val_dataloader.batch_size=2 val_dataloader.num_workers=0 val_dataloader.persistent_workers=False \
  logging.mode=offline
```
Expected: training initializes (loads the VR zarr, builds the timm obs encoder for the single `camera0_rgb`), runs 2 epochs of ≤3 train steps each without shape/key errors, prints a `train_loss`, the no-op rollout returns, and it exits cleanly. With a single recording the val split is empty (0 val episodes) — that is fine, the val loop simply iterates nothing.

Notes:
- The single 54-frame recording proves *plumbing*, not task learning. For a meaningful run, convert several recordings.
- The first run may download timm pretrained encoder weights; if the machine is offline and weights aren't cached, either pre-cache them or treat the **dataset integration test (Step 2) as the authoritative data-consumption gate**.

- [ ] **Step 4: Run the full unit + integration suite**

Run: `python -m pytest tests/test_vr_util.py tests/test_vr_converter.py tests/test_vr_dataset_integration.py -v`
Expected: all pass.

- [ ] **Step 5 (optional): Commit**

```bash
git add tests/test_vr_dataset_integration.py
git commit -m "test(vr): UmiDataset integration + training smoke test"
```

---

## Done / Definition of success

- `python -m pytest tests/test_vr_util.py tests/test_vr_converter.py tests/test_vr_dataset_integration.py` → all green.
- `python run_vr_pipeline.py vr_dataset` produces `vr_dataset/dataset.zarr.zip` with one episode per `recording_*`.
- `train.py ... task=umi_bimanual_vr` starts training and produces a loss.

## Notes for production (out of scope here, recorded for later)
- Replace the constant gripper with a real analog trigger channel (add to capture JSON → calibrate to width) before any grasping task.
- Capture at 15–30 Hz; keep the Quest head still / mounted so the fixed-base assumption holds (the per-frame camera pose is parsed and available if a camera-relative mode is added later).
- Set `tx_base_unity` (currently identity) to align the world to your robot base, and consider `pose_repr: abs` given the fixed camera.
