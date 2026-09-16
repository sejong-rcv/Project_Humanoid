"""Sagittal reflection for the WBC 116-observation / 15-action actor only."""
import torch

from .contract import OBSERVATION_TERMS


def mirror_actions(value):
    if value.shape[-1] != 15:
        raise ValueError('WBC reflection requires 15 policy joints')
    # Manufacturer joint-axis convention: roll/yaw flip; pitch keeps its sign.
    perm = [6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 12, 13, 14]
    signs = value.new_tensor([1, -1, -1, 1, 1, -1, 1, -1, -1, 1, 1, -1, -1, -1, 1])
    return value[..., perm] * signs


def mirror_policy(value):
    if value.shape[-1] != 116:
        raise ValueError('WBC reflection requires term-major 58 x 2 history')
    result = value.clone()
    offset = 0
    signs = {'base_ang_vel': [-1, 1, -1], 'projected_gravity': [1, -1, 1],
             'command': [1, -1, -1, 1, -1, 1, -1]}
    for name, width in OBSERVATION_TERMS:
        block = value[..., offset:offset+2*width].reshape(*value.shape[:-1], 2, width)
        mirrored = block * value.new_tensor(signs[name]) if name in signs else mirror_actions(block)
        result[..., offset:offset+2*width] = mirrored.reshape(*value.shape[:-1], 2*width)
        offset += 2*width
    return result


@torch.no_grad()
def actor_mirror_loss_samples(env, obs=None, actions=None):
    """Use with use_data_augmentation=False; the critic is never trained on these copies."""
    if obs is not None and actions is not None:
        raise ValueError('Actor mirror loss only; PPO critic augmentation is unsupported')
    obs_aug, actions_aug = None, None
    if obs is not None:
        n = obs.batch_size[0]
        obs_aug = obs.repeat(2)
        obs_aug['policy'][n:] = mirror_policy(obs['policy'])
    if actions is not None:
        actions_aug = torch.cat((actions, mirror_actions(actions)), dim=0)
    return obs_aug, actions_aug
