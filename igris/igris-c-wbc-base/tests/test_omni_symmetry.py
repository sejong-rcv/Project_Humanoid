import pytest
import torch
from tensordict import TensorDict

from wbc_base.omni_symmetry import mirror_actions, mirror_policy, actor_mirror_loss_samples


def test_robot_reflection_maps_commands_pseudovectors_and_both_history_frames():
    obs = torch.arange(116, dtype=torch.float32)[None]
    reflected = mirror_policy(obs)
    torch.testing.assert_close(reflected[0, :6], torch.tensor([0., 1., -2., -3., 4., -5.]))
    torch.testing.assert_close(reflected[0, 6:12], torch.tensor([6., -7., 8., 9., -10., 11.]))
    torch.testing.assert_close(reflected[0, 12:19], torch.tensor([12., -13., -14., 15., -16., 17., -18.]))
    torch.testing.assert_close(reflected[0, 19:26], torch.tensor([19., -20., -21., 22., -23., 24., -25.]))
    torch.testing.assert_close(mirror_policy(reflected), obs)
    action = torch.arange(15, dtype=torch.float32)[None]
    torch.testing.assert_close(mirror_actions(action), torch.tensor([[6., -7., -8., 9., 10., -11., 0., -1., -2., 3., 4., -5., -12., -13., 14.]]))
    torch.testing.assert_close(mirror_actions(mirror_actions(action)), action)
    data = TensorDict({'policy': obs, 'critic': torch.ones(1, 99)}, batch_size=[1])
    aug, _ = actor_mirror_loss_samples(None, obs=data)
    torch.testing.assert_close(aug['policy'][1], reflected[0])
    # This actor-only regularizer must never be used to augment PPO critic batches.
    with pytest.raises(ValueError):
        actor_mirror_loss_samples(None, obs=data, actions=action)
