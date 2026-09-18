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


def test_knee_and_step_costs_preserve_swing_and_ignore_lateral_width():
    class Scene(dict):
        pass
    scene = Scene(robot=NS(data=NS(joint_pos=torch.tensor([[.2,.2],[.6,.6],[.6,.2],[.0,.2]]))))
    scene.sensors = {"feet": NS(data=NS(current_contact_time=torch.tensor([[1.,1.],[1.,1.],[0.,1.],[1.,1.]])))}
    command = torch.tensor([[0.,0,0],[0.,0,0],[.05,0,0],[.05,0,0]])
    env = NS(scene=scene, command_manager=NS(get_command=lambda _: command))
    knees, feet = NS(name="robot", joint_ids=[0,1]), NS(name="feet", body_ids=[0,1])
    torch.testing.assert_close(rewards.knee_support_band(env,knees,feet), torch.tensor([0.,.08,0.,.0225]))
    scene['robot'].data.joint_pos[0] = torch.tensor([.2,.4])
    symmetry = rewards.knee_stand_symmetry(env,"velocity",knees)
    assert symmetry[0] > 0 and symmetry[2] == 0
    data = scene['robot'].data
    data.body_pos_w = torch.tensor([[[0.,0,0],[.18,.22,0]], [[0.,0,0],[.18,.22,0]],
                                    [[0.,0,0],[.08,.22,0]], [[0.,0,0],[-.22,.18,0]]])
    data.body_quat_w = torch.tensor([[[1.,0,0,0]],[[1.,0,0,0]],[[1.,0,0,0]],[[2**-.5,0,0,2**-.5]]])
    command[1,0] = .05
    result = rewards.foot_sagittal_span(env,"velocity",NS(name="robot",body_ids=[0,1]),NS(body_ids=[0]))
    torch.testing.assert_close(result, torch.tensor([0.,4.,0.,4.]), atol=1e-5, rtol=1e-5)


def test_lateral_band_uses_signed_pelvis_frame_and_both_bounds():
    data = NS(body_pos_w=torch.tensor([[[0.,.24,0],[0.,0,0]], [[0.,.40,0],[0.,0,0]],
                                      [[0.,.10,0],[0.,0,0]], [[0.,-.24,0],[0.,0,0]],
                                      [[-.24,0,0],[0.,0,0]]]),
              body_quat_w=torch.tensor([[[1.,0,0,0]]]*4+[[[2**-.5,0,0,2**-.5]]]))
    env = NS(scene={'robot':NS(data=data)})
    result = rewards.lateral_separation_band(env,NS(name='robot',body_ids=[0,1]),
                                            NS(body_ids=[0]),minimum=.2,maximum=.3,scale=.1)
    torch.testing.assert_close(result,torch.tensor([0.,1.,1.,19.36,0.]),atol=1e-5,rtol=1e-5)


def test_qualified_gait_rejects_contact_flicker_and_rewards_alternating_real_lifts():
    class Scene(dict): pass
    data=NS(body_pos_w=torch.tensor([[[0.,0,.071],[0.,0,.071]]]),
            body_quat_w=torch.tensor([[[1.,0,0,0],[1.,0,0,0]]]))
    sensor=NS(current_contact_time=torch.tensor([[2.,2.]]),current_air_time=torch.zeros(1,2))
    scene=Scene(robot=NS(data=data));scene.sensors={'feet':NS(data=sensor)}
    command=torch.tensor([[0.,0,0]])
    env=NS(scene=scene,command_manager=NS(get_command=lambda _:command),
           episode_length_buf=torch.tensor([10]),step_dt=.02)
    args=(env,'velocity',NS(name='robot',body_ids=[0,1]),NS(name='feet',body_ids=[0,1]))
    assert rewards.qualified_gait(*args)==0
    command[0,0]=.05
    # Long after starting, repeated 20-ms unloaded frames must not clear overdue cost.
    env.episode_length_buf[:]=150
    sensor.current_contact_time[:]=torch.tensor([[0.,.04]])
    sensor.current_air_time[:]=torch.tensor([[.02,0.]])
    data.body_pos_w[0,0,2]=.086
    assert rewards.qualified_gait(*args)<-1  # sufficient height, insufficient duration
    sensor.current_air_time[0,0]=.12;data.body_pos_w[0,0,2]=.075
    assert rewards.qualified_gait(*args)<-1  # sufficient duration, insufficient height
    # A sustained clear left swing earns one event only.
    sensor.current_air_time[0,0]=.12;data.body_pos_w[0,0,2]=.086
    assert rewards.qualified_gait(*args)>0
    assert rewards.qualified_gait(*args)<=0
    sensor.current_contact_time[:]=.1;sensor.current_air_time[:]=0
    rewards.qualified_gait(*args)
    sensor.current_contact_time[0,0]=0;sensor.current_air_time[0,0]=.12
    assert rewards.qualified_gait(*args)<=0  # repeated left is not alternating
    sensor.current_contact_time[:]=torch.tensor([[.1,0.]])
    sensor.current_air_time[:]=torch.tensor([[0.,.12]])
    data.body_pos_w[0,1,2]=.086
    env.episode_length_buf[:]+=7  # 140 ms alternating steps must not earn a cadence bonus
    assert rewards.qualified_gait(*args)<=0
    sensor.current_contact_time[:]=torch.tensor([[0.,.1]])
    sensor.current_air_time[:]=torch.tensor([[.12,0.]])
    env.episode_length_buf[:]+=20  # 400 ms alternating step
    assert rewards.qualified_gait(*args)>0
    sensor.current_contact_time[:]=torch.tensor([[.1,0.]])
    sensor.current_air_time[:]=torch.tensor([[0.,.12]])
    env.episode_length_buf[:]+=16  # 320 ms earns 80% of the 400-ms event reward
    torch.testing.assert_close(rewards.qualified_gait(*args),torch.tensor([16.]),atol=1e-4,rtol=1e-5)
    command[0,0]=0
    assert rewards.qualified_gait(*args)==0


def test_swing_clearance_measures_lowest_sole_corner_not_ankle_height():
    data=NS(body_pos_w=torch.tensor([[[0.,0,.071],[0.,0,.096]],[[0.,0,.071],[0.,0,.096]],
                                    [[0.,0,.071],[0.,0,.096]]]),
            body_quat_w=torch.tensor([[[1.,0,0,0],[1.,0,0,0]]]*3))
    class Scene(dict): pass
    scene=Scene(robot=NS(data=data))
    scene.sensors={'feet':NS(data=NS(current_contact_time=torch.tensor([[.6,0],[.6,.6],[.6,0]]),
                                   current_air_time=torch.tensor([[0.,.15],[0.,0],[0.,.15]])))}
    cmd=torch.tensor([[.05,0,0],[.05,0,0],[0.,0,0]])
    env=NS(scene=scene,command_manager=NS(get_command=lambda _:cmd))
    v=rewards.swing_clearance(env,'velocity',NS(name='robot',body_ids=[0,1]),NS(name='feet',body_ids=[0,1]))
    torch.testing.assert_close(v,torch.tensor([1.,0.,0.]),atol=1e-5,rtol=1e-5)
    data.body_pos_w[0,1,2]=.075
    assert rewards.swing_clearance(env,'velocity',NS(name='robot',body_ids=[0,1]),NS(name='feet',body_ids=[0,1]))[0]==0
    data.body_pos_w[0,1,2]=.096
    data.body_quat_w[0,1]=torch.tensor([.9950042,0.,.0998334,0.])
    assert rewards.swing_clearance(env,'velocity',NS(name='robot',body_ids=[0,1]),NS(name='feet',body_ids=[0,1]))[0]<.2
