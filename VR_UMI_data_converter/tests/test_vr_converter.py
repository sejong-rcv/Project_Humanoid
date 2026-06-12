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
    ], timeout=120)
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
    for rid in (0, 1):
        assert rb[f'robot{rid}_eef_pos'].shape == (N, 3)
        assert rb[f'robot{rid}_eef_rot_axis_angle'].shape == (N, 3)
        assert rb[f'robot{rid}_gripper_width'].shape == (N, 1)
        assert np.all(rb[f'robot{rid}_gripper_width'][:] == 0.0)   # closed
        assert rb[f'robot{rid}_demo_start_pose'].shape == (N, 6)
        assert rb[f'robot{rid}_demo_end_pose'].shape == (N, 6)
        # demo_start/end are constant across the episode
        assert np.allclose(rb[f'robot{rid}_demo_start_pose'][:], rb[f'robot{rid}_demo_start_pose'][0])
        assert np.allclose(rb[f'robot{rid}_demo_end_pose'][:], rb[f'robot{rid}_demo_end_pose'][0])

    # behavioral mapping: robot0 must be the LEFT controller, robot1 the RIGHT.
    # Recompute expected eef positions independently via vr_util and compare.
    from umi.common.vr_util import (
        load_vr_trajectory, unity_pose_to_base, build_output_clock, resample_poses)
    data = load_vr_trajectory('vr_dataset/recording_000')
    t_start = max(data['left_t'][0], data['right_t'][0], data['img_t'][0])
    t_end = min(data['left_t'][-1], data['right_t'][-1], data['img_t'][-1])
    out_t = build_output_clock(t_start, t_end, 15.0)
    for rid, name in ((0, 'left'), (1, 'right')):
        expected = resample_poses(
            data[f'{name}_t'],
            unity_pose_to_base(data[f'{name}_pos'], data[f'{name}_quat']),
            out_t)
        assert np.allclose(rb[f'robot{rid}_eef_pos'][:], expected[:, :3].astype(np.float32), atol=1e-4)

    os.remove(OUT)


if __name__ == "__main__":
    test_converter_produces_valid_zarr()
    print("ok")
