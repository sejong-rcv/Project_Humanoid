"""레퍼런스를 매 스텝 write_*_to_sim 으로 강제하고(운동학 재생) 한 물리 스텝 뒤 FK 를 읽어 NPZ 의 앵커 프레임
바디 위치와 비교한다. 오차가 1 cm 안이면 관절/바디 순서·xyzw·link 프레임 규약이 NPZ 와 정합한 것이다.
    ~/IsaacLab/isaaclab.sh -p scripts/replay_npz.py --headless --motion_file .../box_pickup_clean.npz
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Igris-Tracking-Flat-Eval-v0")
parser.add_argument("--motion_file", required=True)
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--steps", type=int, default=0)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args)
simulation_app = app.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import igris_c_wbt.tasks  # noqa: E402,F401
from igris_c_wbt.motion import quat as Q  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
env_cfg.commands.motion.motion_file = args.motion_file
env_cfg.events.push_robot = None
env = gym.make(args.task, cfg=env_cfg).unwrapped
env.reset()
cmd = env.command_manager.get_term("motion")
robot = env.scene["robot"]
motion = cmd.motion
T = motion.num_frames if args.steps == 0 else min(args.steps, motion.num_frames)
env_ids = torch.arange(args.num_envs, device=env.device)
err_pos, err_joint = [], []
for t in range(T):
    frames = torch.full((args.num_envs,), t, dtype=torch.long, device=env.device)
    cmd.time_steps[:] = frames
    full_pos = robot.data.default_joint_pos.torch.clone()
    full_pos[:, cmd.joint_ids] = motion.joint_pos[frames]
    full_vel = torch.zeros_like(full_pos)
    full_vel[:, cmd.joint_ids] = motion.joint_vel[frames]
    robot.write_joint_position_to_sim_index(position=full_pos, env_ids=env_ids)
    robot.write_joint_velocity_to_sim_index(velocity=full_vel, env_ids=env_ids)
    root_pose = torch.cat([motion.body_pos_w[frames, 0] + env.scene.env_origins, motion.body_quat_w[frames, 0]], dim=-1)
    robot.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=env_ids)
    robot.write_root_link_velocity_to_sim_index(root_velocity=torch.cat([motion.body_lin_vel_w[frames, 0], motion.body_ang_vel_w[frames, 0]], -1), env_ids=env_ids)
    env.scene.write_data_to_sim()
    env.sim.step(render=False)
    env.scene.update(env.physics_dt)
    n_b = cmd.robot_body_pos_w.shape[1]
    sim_b = Q.quat_apply_inverse(cmd.robot_anchor_quat_w[:, None, :].expand(-1, n_b, -1), cmd.robot_body_pos_w - cmd.robot_anchor_pos_w[:, None, :])
    err_pos.append(torch.norm(sim_b - cmd.body_pos_b, dim=-1))
    err_joint.append(torch.abs(cmd.robot_joint_pos - cmd.joint_pos))
ep = torch.cat(err_pos); ej = torch.cat(err_joint)
print(f"frames {T}  body_pos_b 오차: mean {ep.mean().item()*100:.2f} cm  max {ep.max().item()*100:.2f} cm  (바디별 max cm: {[round(v*100,1) for v in ep.amax(dim=0).tolist()]})")
print(f"joint 오차: mean {ej.mean().item():.4f} rad  max {ej.max().item():.4f} rad")
env.close()
simulation_app.close()
