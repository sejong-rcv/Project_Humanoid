"""teleop_full 로봇 스폰 + 골반 앵커 + 500스텝 안정성 검증 (M1 전반부)."""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation

from igris_c_teleop.assets.igris_c import (
    IGRIS_C_TELEOP_FULL_CFG,
    PELVIS_LINK,
    anchor_pelvis,
    filter_wrist_self_collisions,
)

sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1 / 200, device=args_cli.device))
cfg = IGRIS_C_TELEOP_FULL_CFG.replace(prim_path="/World/Robot")
robot = Articulation(cfg)
anchor_pelvis("/World/Robot")
filter_wrist_self_collisions("/World/Robot")
sim.reset()

# Isaac Lab은 cfg.init_state의 관절값을 sim에 자동으로 쓰지 않는다(루트 포즈만 spawn 시 적용).
# 공식 튜토리얼(scripts/tutorials/01_assets/run_articulation.py) 패턴대로 명시 기록한다.
robot.write_joint_position_to_sim_index(position=robot.data.default_joint_pos.torch.clone())
robot.write_joint_velocity_to_sim_index(velocity=robot.data.default_joint_vel.torch.clone())
robot.reset()
sim.step()
robot.update(sim.get_physics_dt())

root_pos0 = robot.data.root_pos_w.torch.clone()
pelvis_idx = robot.body_names.index(PELVIS_LINK)
pelvis_pos0 = robot.data.body_pos_w.torch[:, pelvis_idx].clone()
for i in range(500):
    robot.set_joint_position_target_index(target=robot.data.default_joint_pos.torch)
    robot.write_data_to_sim()
    sim.step()
    robot.update(sim.get_physics_dt())

drift = torch.norm(robot.data.root_pos_w.torch - root_pos0).item()
jerr = torch.abs(robot.data.joint_pos.torch - robot.data.default_joint_pos.torch).max().item()
print(f"root drift={drift:.4f} m, max joint err={jerr:.4f} rad")
assert not torch.isnan(robot.data.joint_pos.torch).any(), "NaN in joint state"
assert drift < 0.05, f"root drifted {drift} m"
assert jerr < 0.15, f"joint error {jerr} rad"
print("[OK] spawn stability passed")

targets = robot.data.default_joint_pos.torch.clone()
waist_pitch_idx = robot.joint_names.index("Joint_Waist_Pitch")
targets[:, waist_pitch_idx] = 0.3
for _ in range(400):
    robot.set_joint_position_target_index(target=targets)
    robot.write_data_to_sim()
    sim.step()
    robot.update(sim.get_physics_dt())

pelvis_drift = torch.norm(robot.data.body_pos_w.torch[:, pelvis_idx] - pelvis_pos0).item()
root_moved = torch.norm(robot.data.root_pos_w.torch - root_pos0).item()
waist_pitch = robot.data.joint_pos.torch[0, waist_pitch_idx].item()
print(f"after waist bend: waist pitch {waist_pitch:.4f} rad (target 0.3), "
      f"root(torso) moved {root_moved:.4f} m, pelvis drift {pelvis_drift:.4f} m")
assert root_moved > 0.01, "torso did not lean — pelvis anchor direction wrong"
assert pelvis_drift < 0.01, f"pelvis moved {pelvis_drift} m — anchor did not hold"
print("[OK] waist bend leans torso")
simulation_app.close()
