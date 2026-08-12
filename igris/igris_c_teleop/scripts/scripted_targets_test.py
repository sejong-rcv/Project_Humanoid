"""스크립트 타겟 추종 검증 (M1 완결): EE 원궤적 + 가상 HMD 허리 요잉 스윕."""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument(
    "--legacy-traj",
    action="store_true",
    help="게이트 통과 후 구 궤적(반경 8cm, ω=0.8 rad/s)을 한 번 더 돌려 추종 지연을 기록만 한다(판정 없음).",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import numpy as np
import torch

import igris_c_teleop.envs  # noqa: F401  (gym 등록)
from igris_c_teleop.ik.pink_cfg import ARM_JOINT_NAMES, HAND_JOINT_NAMES, WAIST_JOINT_NAMES
from igris_c_teleop.retargeting.mappers import TorsoWaistMapper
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
aidx = [robot.joint_names.index(n) for n in ARM_JOINT_NAMES]
widx = [robot.joint_names.index(n) for n in WAIST_JOINT_NAMES]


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
waist_zero = torch.zeros(len(WAIST_JOINT_NAMES), device=env.device)
dt = env.step_dt  # = sim.dt * decimation = 0.02 s
print(f"step_dt: {dt:.4f} s")

STEADY_FROM = 250  # 정상상태 판정 시작 스텝 (= 5 s)


def step_env(ee_target, waist_cmd):
    env.step(torch.cat([ee_target, hand, waist_cmd]).unsqueeze(0))


def settle(steps: int) -> None:
    """EE는 ``hold``, 허리는 0으로 유지해 구간 사이 상태를 초기화한다."""
    for _ in range(steps):
        step_env(hold, waist_zero)


def run_circle(radius: float, omega: float, steps: int, label: str):
    """world x-z 평면 원궤적(양팔 동시)을 추종하고 정상상태 오차를 출력한다.

    t=0에서 오프셋이 0이라 시작 시 타겟 점프가 없다. 반환: (mean_l, mean_r).
    """
    errs_l, errs_r = [], []
    peak_qd = 0.0
    for i in range(steps):
        t = i * dt
        offset = torch.tensor(
            [radius * np.cos(omega * t) - radius, 0.0, radius * np.sin(omega * t)],
            dtype=torch.float32,
            device=env.device,
        )
        tgt = hold.clone()
        tgt[0:3] += offset
        tgt[7:10] += offset
        step_env(tgt, waist_zero)
        errs_l.append(torch.norm(robot.data.body_pos_w.torch[0, lidx] - tgt[0:3]).item())
        errs_r.append(torch.norm(robot.data.body_pos_w.torch[0, ridx] - tgt[7:10]).item())
        if i >= STEADY_FROM:  # 리셋 직후 과도구간은 무점프 판정에서 제외
            peak_qd = max(peak_qd, robot.data.joint_vel.torch[0, aidx].abs().max().item())

    tail_l = np.asarray(errs_l[STEADY_FROM:])
    tail_r = np.asarray(errs_r[STEADY_FROM:])
    assert not (np.isnan(tail_l).any() or np.isnan(tail_r).any()), f"{label}: NaN in tracking error"
    print(
        f"[{label}] r={radius:.3f} m ω={omega:.2f} rad/s tip speed={radius * omega:.4f} m/s | "
        f"steady-state ({STEADY_FROM}+) mean err L={tail_l.mean():.4f} R={tail_r.mean():.4f} m, "
        f"max err L={tail_l.max():.4f} R={tail_r.max():.4f} m, "
        f"peak |arm joint vel|={peak_qd:.3f} rad/s"
    )
    return float(tail_l.mean()), float(tail_r.mean())


# --- 1) 게이트: 완화 원궤적 (반경 6cm, ω=0.4 rad/s, 좌우 동시) ---------------------
# 2026-08-10 사용자 결정: pink gain 0.075는 의도적 저대역 anti-jump 세팅이라 추종 지연이 크다.
# 궤적을 완화해 무점프·안정성·오차만 게이트하고, 실측 지연은 기록만 — 게인 튜닝은 M3 체감 후.
# 1200스텝(24 s): 주기가 2π/0.4 = 15.7 s라 정상상태 구간(250+ = 5 s 이후)이 한 바퀴를 다 덮게 한다.
# (계획서 원안 750스텝은 15 s < 1주기라 오차가 큰 호를 통째로 빼먹어 mean이 0.0319로 낙관 편향됐다.)
mean_l, mean_r = run_circle(0.06, 0.4, 1200, "gate")
assert mean_l < 0.05, f"left EE tracking too poor: {mean_l:.4f} m"
assert mean_r < 0.05, f"right EE tracking too poor: {mean_r:.4f} m"

# --- 1b) 참고: 구 궤적(반경 8cm, ω=0.8 rad/s) 지연 기록 — 판정 없음 -----------------
if args_cli.legacy_traj:
    settle(150)
    run_circle(0.08, 0.8, 750, "legacy-info")

# --- 2) 가상 HMD 스윕 -> 허리 추종 (강체 상체 모델: yaw는 회전, pitch는 위치) --------
settle(150)
limits = robot.data.joint_pos_limits.torch[0]  # (num_joints, 2)
print(f"waist limits {WAIST_JOINT_NAMES}: {limits[widx].cpu().numpy().tolist()}")
LEVER = 0.6
p0 = np.array([0.0, 0.0, 1.6])          # 캘리브레이션 HMD 위치 (직립)
pivot = p0 - np.array([0.0, 0.0, LEVER])
mapper = TorsoWaistMapper(waist_limits=limits[widx].cpu().numpy(), lever_arm_m=LEVER)
mapper.calibrate(np.concatenate([p0, [0.0, 0.0, 0.0, 1.0]]))

# 2a) 요잉: 허리 yaw는 HMD 위치를 안 바꾼다 — 위치 고정 + 쿼터니언만 회전
for i in range(500):
    t = i * dt
    yaw = 0.4 * np.sin(0.5 * t)
    hmd = np.concatenate([p0, [0.0, 0.0, np.sin(yaw / 2), np.cos(yaw / 2)]])
    wn = torch.tensor(mapper.update(hmd, dt), dtype=torch.float32, device=env.device)
    step_env(hold, wn)

waist_yaw = robot.data.joint_pos.torch[0, widx[0]].item()
print(f"final waist yaw: {waist_yaw:.3f} rad (cmd {wn[0].item():.3f})")
assert not np.isnan(waist_yaw), "waist yaw is NaN"
assert abs(waist_yaw) > 0.05, "waist did not follow simulated HMD yaw"

# 2b) 숙임: 강체 모델에서 HMD가 피벗 중심 구면 위를 돈다 — 위치가 굽힘의 근거
settle(150)
mapper.calibrate(np.concatenate([p0, [0.0, 0.0, 0.0, 1.0]]))
for i in range(500):
    t = i * dt
    th = 0.25 * np.sin(0.5 * t)
    pos = pivot + LEVER * np.array([np.sin(th), 0.0, np.cos(th)])
    hmd = np.concatenate([pos, [0.0, np.sin(th / 2), 0.0, np.cos(th / 2)]])
    wn = torch.tensor(mapper.update(hmd, dt), dtype=torch.float32, device=env.device)
    step_env(hold, wn)

waist_pitch = robot.data.joint_pos.torch[0, widx[2]].item()
print(f"final waist pitch: {waist_pitch:.3f} rad (cmd {wn[2].item():.3f})")
assert not np.isnan(waist_pitch), "waist pitch is NaN"
assert abs(wn[2].item()) > 0.05, "waist pitch cmd did not follow simulated HMD position"
assert abs(waist_pitch - wn[2].item()) < 0.15, "waist pitch did not track command"

assert not torch.isnan(robot.data.joint_pos.torch).any(), "NaN in joint positions"
assert not torch.isnan(robot.data.body_pos_w.torch).any(), "NaN in body positions"
print("[OK] scripted targets test passed (M1 complete)")
env.close()
simulation_app.close()
