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
