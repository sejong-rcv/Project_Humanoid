"""env 로드 + 현재 EE 포즈 홀드 + 허리 명령 시 IK 보상 검증 (M1 후반부)."""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch

import igris_c_teleop.envs  # noqa: F401  (gym 등록)
from igris_c_teleop.ik.pink_cfg import ARM_JOINT_NAMES, HAND_JOINT_NAMES, WAIST_JOINT_NAMES
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab_tasks.utils import parse_env_cfg

TASK = "Igris-Teleop-UpperBody-Abs-v0"

# gym 등록의 env_cfg_entry_point를 실제로 태워 cfg를 얻는다(ManagerBasedRLEnv는 cfg가 필수 인자).
env_cfg = parse_env_cfg(TASK, device=args_cli.device, num_envs=1)
env = gym.make(TASK, cfg=env_cfg).unwrapped
assert isinstance(env, ManagerBasedRLEnv)
env.reset()

robot = env.scene["robot"]
lidx = robot.body_names.index("Link_Wrist_Pitch_Left")
ridx = robot.body_names.index("Link_Wrist_Pitch_Right")

# --- 액션 규약 검증 -------------------------------------------------------------
ik_term = env.action_manager.get_term("upper_body_ik")
print(f"action terms: {env.action_manager.active_terms} dims={env.action_manager.action_term_dim}")
assert env.action_manager.total_action_dim == 39, (
    f"expected 39D action, got {env.action_manager.total_action_dim}"
)
assert ik_term.action_dim == 36, f"expected 36D pink action, got {ik_term.action_dim}"
# 핸드 22칸이 HAND_JOINT_NAMES 순서로 매핑되는지(= 액션 규약) 확인
assert ik_term._hand_joint_names == HAND_JOINT_NAMES, (
    f"hand action order mismatch:\n  resolved={ik_term._hand_joint_names}\n  expected={HAND_JOINT_NAMES}"
)
assert sorted(ik_term._isaaclab_controlled_joint_names) == sorted(ARM_JOINT_NAMES), "arm joint set mismatch"
waist_term = env.action_manager.get_term("waist")
assert waist_term._joint_names == WAIST_JOINT_NAMES, (
    f"waist action order mismatch: {waist_term._joint_names}"
)


def ee_pose_action():
    """현재 EE 월드 포즈를 [pos, quat xyzw] 7D로 (액션 규약에 맞춰) 추출.

    Isaac Lab 3.0의 ``body_quat_w``는 이미 (x, y, z, w)이고, 액션 항이 쓰는
    ``math_utils.matrix_from_quat`` 역시 (x, y, z, w)를 받는다 → 재정렬 불필요.
    """
    poses = []
    for idx in (lidx, ridx):
        p = robot.data.body_pos_w.torch[0, idx]
        q_xyzw = robot.data.body_quat_w.torch[0, idx]
        poses.append(torch.cat([p, q_xyzw]))
    return torch.cat(poses)


hold = ee_pose_action()
hand = torch.zeros(len(HAND_JOINT_NAMES), device=env.device)
waist = torch.zeros(len(WAIST_JOINT_NAMES), device=env.device)
action = torch.cat([hold, hand, waist]).unsqueeze(0)
assert action.shape[1] == env.action_manager.total_action_dim, (
    f"action dim mismatch: {action.shape[1]} vs {env.action_manager.total_action_dim}"
)

# cfg.init_state.joint_pos가 실제 sim 상태로 들어왔는지(= reset_scene_to_default 이벤트 동작) 확인.
# Isaac Lab 3.0의 scene/articulation reset은 기본 관절 상태를 자동으로 쓰지 않는다.
roll_l = robot.data.joint_pos.torch[0, robot.joint_names.index("Joint_Wrist_Roll_Left")].item()
roll_r = robot.data.joint_pos.torch[0, robot.joint_names.index("Joint_Wrist_Roll_Right")].item()
print(f"init wrist roll after reset: L={roll_l:.4f} R={roll_r:.4f} rad (cfg ±0.5236)")
assert abs(roll_l - 0.523598776) < 0.01 and abs(roll_r + 0.523598776) < 0.01, (
    "cfg.init_state.joint_pos not applied on reset"
)

waist_idx = robot.joint_names.index("Joint_Waist_Pitch")
lim = robot.data.joint_pos_limits.torch[0, waist_idx]
soft = robot.data.soft_joint_pos_limits.torch[0, waist_idx]
print(f"Joint_Waist_Pitch limits: hard=[{lim[0]:.4f}, {lim[1]:.4f}] soft=[{soft[0]:.4f}, {soft[1]:.4f}]")

l0 = robot.data.body_pos_w.torch[0, lidx].clone()
r0 = robot.data.body_pos_w.torch[0, ridx].clone()
for _ in range(200):
    env.step(action)
hold_err = torch.norm(robot.data.body_pos_w.torch[0, lidx] - l0).item()
hold_err_r = torch.norm(robot.data.body_pos_w.torch[0, ridx] - r0).item()
print(
    f"hold EE drift: L={hold_err:.4f} m, R={hold_err_r:.4f} m; "
    f"waist_pitch={robot.data.joint_pos.torch[0, waist_idx].item():.4f} rad (cmd 0.0)"
)
assert hold_err < 0.05, "EE drifted while holding"

# 허리 pitch 0.25 rad 명령, EE 타겟은 동일(월드) — IK가 팔로 보상해야 함
waist2 = torch.tensor([0.0, 0.0, 0.25], device=env.device)
action2 = torch.cat([hold, hand, waist2]).unsqueeze(0)
for _ in range(400):
    env.step(action2)
comp_err = torch.norm(robot.data.body_pos_w.torch[0, lidx] - l0).item()
comp_err_r = torch.norm(robot.data.body_pos_w.torch[0, ridx] - r0).item()
waist_actual = robot.data.joint_pos.torch[0, waist_idx].item()
print(
    f"waist={waist_actual:.4f} rad (cmd 0.25), EE error under waist bend: "
    f"L={comp_err:.4f} m, R={comp_err_r:.4f} m"
)
assert waist_actual > 0.15, "waist did not track command"
assert comp_err < 0.08, "IK did not compensate waist motion — base frame sync suspect"
print("[OK] env smoke passed (M1)")
env.close()
simulation_app.close()
