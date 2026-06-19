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
@click.option('--target_hz', type=float, default=30.0, help='Output sample rate in Hz (e.g. 15 or 30)')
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

    # fail fast before doing any work if the output already exists
    if os.path.isfile(output):
        click.confirm(f'Output {output} exists! Overwrite?', abort=True)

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
                assert bgr.shape[:2] == (960, 1280), (
                    f"expected 1280x960 image, got {bgr.shape[1]}x{bgr.shape[0]} "
                    f"at {data['img_paths'][int(j)]}")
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

    with zarr.ZipStore(output, mode='w') as zip_store:
        rb.save_to_store(store=zip_store)
    print(f"Saved {rb.n_episodes} episodes, {rb.n_steps} steps -> {output}")


# %%
if __name__ == "__main__":
    main()
