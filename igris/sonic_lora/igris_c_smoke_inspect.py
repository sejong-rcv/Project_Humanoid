"""S3 P2.2.1 — IGRIS-C articulation load + physics-step smoke, and IsaacLab<->MuJoCo
order-map derivation.

Loads the MJCF-converted IGRIS-C USD as an Isaac Lab Articulation (num_envs small),
prints the IsaacLab DOF/body traversal order, steps physics while holding the default
(keyframe) pose, checks the robot is stable (no NaN / no explosion), and prints the
isaaclab<->mujoco DOF/body index maps ready to paste into robots/igris_c.py.

Run (in env_isaaclab_2.3.2):
  python igris_c_smoke_inspect.py --headless --num_envs 8
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=8)
parser.add_argument("--steps", type=int, default=300)
parser.add_argument(
    "--usd",
    type=str,
    default="/home/rcv/workspace/Project_Humanoid/igris/GR00T-WholeBodyControl/"
    "gear_sonic/data/assets/robot_description/usd/igris_c/igris_c.usd",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.actuators import ImplicitActuatorCfg  # noqa: E402
from isaaclab.assets import Articulation, ArticulationCfg  # noqa: E402
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg  # noqa: E402
from isaaclab.sim import SimulationContext  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402

# ----- MJCF (MuJoCo) ground-truth orderings, from igris_c_v2_pelvis.xml -----
MJCF_DOF = [
    "Joint_Waist_Pitch", "Joint_Waist_Roll", "Joint_Waist_Yaw",
    "Joint_Shoulder_Pitch_Left", "Joint_Shoulder_Roll_Left", "Joint_Shoulder_Yaw_Left",
    "Joint_Elbow_Pitch_Left", "Joint_Wrist_Yaw_Left", "Joint_Wrist_Roll_Left",
    "Joint_Wrist_Pitch_Left",
    "Joint_Shoulder_Pitch_Right", "Joint_Shoulder_Roll_Right", "Joint_Shoulder_Yaw_Right",
    "Joint_Elbow_Pitch_Right", "Joint_Wrist_Yaw_Right", "Joint_Wrist_Roll_Right",
    "Joint_Wrist_Pitch_Right",
    "Joint_Hip_Pitch_Left", "Joint_Hip_Roll_Left", "Joint_Hip_Yaw_Left",
    "Joint_Knee_Pitch_Left", "Joint_Ankle_Pitch_Left", "Joint_Ankle_Roll_Left",
    "Joint_Hip_Pitch_Right", "Joint_Hip_Roll_Right", "Joint_Hip_Yaw_Right",
    "Joint_Knee_Pitch_Right", "Joint_Ankle_Pitch_Right", "Joint_Ankle_Roll_Right",
]
MJCF_BODY = [
    "base_link",
    "Link_Waist_Pitch", "Link_Waist_Roll", "Link_Waist_Yaw",
    "Link_Shoulder_Pitch_Left", "Link_Shoulder_Roll_Left", "Link_Shoulder_Yaw_Left",
    "Link_Elbow_Pitch_Left", "Link_Wrist_Yaw_Left", "Link_Wrist_Roll_Left",
    "Link_Wrist_Pitch_Left", "Left_Hand",
    "Link_Shoulder_Pitch_Right", "Link_Shoulder_Roll_Right", "Link_Shoulder_Yaw_Right",
    "Link_Elbow_Pitch_Right", "Link_Wrist_Yaw_Right", "Link_Wrist_Roll_Right",
    "Link_Wrist_Pitch_Right", "Right_Hand",
    "Link_Neck_Yaw", "Link_Neck_Pitch",
    "Link_Hip_Pitch_Left", "Link_Hip_Roll_Left", "Link_Hip_Yaw_Left",
    "Link_Knee_Pitch_Left", "Link_Ankle_Pitch_Left", "Link_Ankle_Roll_Left",
    "Link_Hip_Pitch_Right", "Link_Hip_Roll_Right", "Link_Hip_Yaw_Right",
    "Link_Knee_Pitch_Right", "Link_Ankle_Pitch_Right", "Link_Ankle_Roll_Right",
]

# keyframe "init" pose (joint -> angle), from MJCF <keyframe>
INIT_POSE = {
    "Joint_Waist_Pitch": 0.0, "Joint_Waist_Roll": 0.0, "Joint_Waist_Yaw": 0.0,
    "Joint_Shoulder_Pitch_Left": 0.13, "Joint_Shoulder_Roll_Left": 0.13,
    "Joint_Shoulder_Yaw_Left": 0.0, "Joint_Elbow_Pitch_Left": -0.3,
    "Joint_Wrist_Yaw_Left": 0.0, "Joint_Wrist_Roll_Left": 0.523598776,
    "Joint_Wrist_Pitch_Left": 0.0,
    "Joint_Shoulder_Pitch_Right": 0.13, "Joint_Shoulder_Roll_Right": -0.13,
    "Joint_Shoulder_Yaw_Right": 0.0, "Joint_Elbow_Pitch_Right": -0.3,
    "Joint_Wrist_Yaw_Right": 0.0, "Joint_Wrist_Roll_Right": -0.523598776,
    "Joint_Wrist_Pitch_Right": 0.0,
    "Joint_Hip_Pitch_Left": -0.2, "Joint_Hip_Roll_Left": 0.0, "Joint_Hip_Yaw_Left": 0.0,
    "Joint_Knee_Pitch_Left": 0.3, "Joint_Ankle_Pitch_Left": -0.1, "Joint_Ankle_Roll_Left": 0.0,
    "Joint_Hip_Pitch_Right": -0.2, "Joint_Hip_Roll_Right": 0.0, "Joint_Hip_Yaw_Right": 0.0,
    "Joint_Knee_Pitch_Right": 0.3, "Joint_Ankle_Pitch_Right": -0.1, "Joint_Ankle_Roll_Right": 0.0,
}
SPAWN_Z = 0.90


# Use the REAL robot config (with the tuned per-group PD gains) from the task clone.
import sys  # noqa: E402

sys.path.insert(0, "/home/rcv/workspace/Project_Humanoid/igris/GR00T-WholeBodyControl")
from gear_sonic.envs.manager_env.robots.igris_c import IGRIS_C_CFG  # noqa: E402

IGRIS_CFG = IGRIS_C_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")


def compute_maps(il_dof, il_body):
    il_to_mj_dof = [il_dof.index(n) for n in MJCF_DOF]
    mj_to_il_dof = [MJCF_DOF.index(n) for n in il_dof]
    il_to_mj_body = [il_body.index(n) for n in MJCF_BODY]
    mj_to_il_body = [MJCF_BODY.index(n) for n in il_body]
    return il_to_mj_dof, mj_to_il_dof, il_to_mj_body, mj_to_il_body


def main():
    sim = SimulationContext(sim_utils.SimulationCfg(dt=1.0 / 120.0, device=args_cli.device))
    sim.set_camera_view([3.0, 3.0, 2.0], [0.0, 0.0, 0.8])

    # ground
    sim_utils.GroundPlaneCfg().func("/World/ground", sim_utils.GroundPlaneCfg())
    sim_utils.DomeLightCfg(intensity=1500.0).func("/World/light", sim_utils.DomeLightCfg(intensity=1500.0))

    scene_cfg = InteractiveSceneCfg(num_envs=args_cli.num_envs, env_spacing=2.5)
    scene_cfg.robot = IGRIS_CFG
    scene = InteractiveScene(scene_cfg)
    sim.reset()

    robot: Articulation = scene["robot"]
    il_dof = list(robot.joint_names)
    il_body = list(robot.body_names)

    print("\n========== IGRIS-C ARTICULATION LOADED ==========")
    print(f"num_envs        : {args_cli.num_envs}")
    print(f"num DOF (IsaacLab): {len(il_dof)}")
    print(f"num bodies       : {len(il_body)}")
    print("\n--- IsaacLab joint_names (DOF order) ---")
    for i, n in enumerate(il_dof):
        print(f"  [{i:2d}] {n}")
    print("\n--- IsaacLab body_names (body order) ---")
    for i, n in enumerate(il_body):
        print(f"  [{i:2d}] {n}")

    # sanity: every MJCF name present
    miss_d = [n for n in MJCF_DOF if n not in il_dof]
    miss_b = [n for n in MJCF_BODY if n not in il_body]
    print(f"\nMJCF DOF names missing in IsaacLab: {miss_d}")
    print(f"MJCF body names missing in IsaacLab: {miss_b}")

    if not miss_d and not miss_b and len(il_dof) == 29 and len(il_body) == 34:
        a, b, c, d = compute_maps(il_dof, il_body)
        print("\n========== ORDER MAPS (paste into robots/igris_c.py) ==========")
        print(f"IGRIS_C_ISAACLAB_JOINTS = {il_body}")
        print(f"IGRIS_C_ISAACLAB_TO_MUJOCO_DOF = {a}")
        print(f"IGRIS_C_MUJOCO_TO_ISAACLAB_DOF = {b}")
        print(f"IGRIS_C_ISAACLAB_TO_MUJOCO_BODY = {c}")
        print(f"IGRIS_C_MUJOCO_TO_ISAACLAB_BODY = {d}")
        print("========== END ORDER MAPS ==========")
    else:
        print("\n!! DOF/body mismatch — not emitting maps. "
              f"(dof={len(il_dof)} expect 29, body={len(il_body)} expect 34)")

    # ----- physics-step stability smoke -----
    default_root = robot.data.default_root_state.clone()
    z0 = default_root[:, 2].mean().item()
    dof_targets = robot.data.default_joint_pos.clone()
    print(f"\nspawn root z (mean): {z0:.4f}")

    stable = True
    for step in range(args_cli.steps):
        robot.set_joint_position_target(dof_targets)
        scene.write_data_to_sim()
        sim.step()
        scene.update(1.0 / 120.0)
        if step % 50 == 0 or step == args_cli.steps - 1:
            root_z = robot.data.root_pos_w[:, 2]
            jp = robot.data.joint_pos
            nan = torch.isnan(root_z).any().item() or torch.isnan(jp).any().item()
            print(f"  step {step:4d}: root_z mean={root_z.mean().item():.4f} "
                  f"min={root_z.min().item():.4f} max={root_z.max().item():.4f} nan={nan}")
            if nan or root_z.min().item() < 0.2 or root_z.max().item() > 3.0:
                stable = False

    print("\n========== SMOKE VERDICT ==========")
    print(f"articulation loaded : YES (dof={len(il_dof)}, bodies={len(il_body)})")
    print(f"physics stepped     : YES ({args_cli.steps} steps)")
    print(f"stable at spawn     : {'YES' if stable else 'NO (fell/exploded/NaN)'}")
    print("===================================")

    simulation_app.close()


if __name__ == "__main__":
    main()
