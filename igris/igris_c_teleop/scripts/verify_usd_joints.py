"""생성된 USD의 관절 리스트를 로드해 기대 관절 존재를 검증."""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--usd", type=str, required=True)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg

sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1 / 200, device=args_cli.device))
robot = Articulation(
    ArticulationCfg(
        prim_path="/World/Robot",
        spawn=sim_utils.UsdFileCfg(usd_path=args_cli.usd),
        actuators={},
    )
)
sim.reset()
names = robot.joint_names
print(f"num_joints={len(names)}")
for n in names:
    print(" ", n)
expected = {"Joint_Wrist_Pitch_Left", "Joint_Wrist_Pitch_Right",
            "l_0_joint_thumb_proximal", "r_10_joint_little_distal", "Joint_Waist_Pitch"}
missing = expected - set(names)
assert not missing, f"missing joints: {missing}"
# 기대 DOF = revolute 51 (fixed joint는 articulation 관절로 안 잡힘; 목은 fixed 유지)
assert "Joint_Neck_Yaw" not in names, "neck must stay fixed (excluded by user decision)"
assert len(names) == 51, f"expected 51 joints, got {len(names)}"
print("[OK] joint verification passed")
simulation_app.close()
