from types import SimpleNamespace as NS

import torch

from wbc_base import slow_rewards as rewards


def make_env(command):
    command = torch.tensor(command, dtype=torch.float32)
    count = len(command)
    data = NS(
        joint_pos=torch.ones(count, 23), default_joint_pos=torch.zeros(count, 23),
        joint_vel=torch.ones(count, 23), root_lin_vel_b=torch.ones(count, 3),
        root_ang_vel_b=torch.ones(count, 3),
    )
    return NS(scene={"robot": NS(data=data)}, command_manager=NS(get_command=lambda _: command))


def test_slow_translation_and_rotation_never_receive_standstill_penalties():
    env = make_env([[0, 0, 0], [.03, 0, 0], [.05, 0, 0], [.1, 0, 0], [0, 0, .02]])
    asset = NS(name="robot", joint_ids=slice(None))
    for function in (rewards.stand_still_joint_deviation_l1, rewards.stand_still_joint_vel_l2,
                     rewards.stand_still_base_velocity_l2):
        result = function(env, "base_velocity", asset)
        assert result[0] > 0
        torch.testing.assert_close(result[1:], torch.zeros(4))


def test_short_single_support_reward_reaches_slow_walk_but_not_stand_or_hop():
    command = torch.tensor([[0., 0, 0], [.05, 0, 0], [.05, 0, 0], [.05, 0, 0], [.05, 0, 0]])
    sensor = NS(data=NS(
        current_air_time=torch.tensor([[.15, 0], [.15, 0], [0, 0], [.15, .15], [.8, 0]]),
        current_contact_time=torch.tensor([[0, .2], [0, .2], [.2, .2], [0, 0], [0, .8]]),
    ))
    env = NS(scene=NS(sensors={"feet": sensor}), command_manager=NS(get_command=lambda _: command))
    result = rewards.feet_air_time_positive_biped(env, "base_velocity", .25, NS(name="feet", body_ids=[0, 1]))
    torch.testing.assert_close(result, torch.tensor([0., .15, 0., 0., .25]))
