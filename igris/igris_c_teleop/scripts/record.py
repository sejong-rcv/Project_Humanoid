"""IGRIS-C 상체 teleop 에피소드 녹화 → Isaac Lab HDF5 (M4).

``teleop.py``와 같은 루프지만 ``ActionStateRecorderManagerCfg``를 달아 매 스텝의 액션·관측을
기록한다. **클라이언트 RESET = 에피소드 경계**이고, 자유 조작이라 성공/실패 개념이 없어
``DatasetExportMode.EXPORT_ALL``로 모든 에피소드를 하나의 HDF5에 쓴다.

실행 예:
  # 실기록 (Quest 3 연결 — §3 절차는 README 참조)
  cd /home/rcv/IsaacLab && ./isaaclab.sh -p .../scripts/record.py --visualizer kit --xr \\
      --dataset_file /home/rcv/data/igris_c_teleop/igris_teleop.hdf5

  # 헤드셋 없이 recorder 배선만 검증 (스크립트 원궤적 2 에피소드 × 400 스텝)
  ./isaaclab.sh -p .../scripts/record.py --synthetic --headless --dataset_file /tmp/x/test.hdf5

HDF5 → LeRobot v3 변환은 ``scripts/convert_to_lerobot.py``. 절차·판정 기준은 ``README.md`` §6 참조.
"""

import argparse
import os
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="IGRIS-C 상체 teleop 에피소드 녹화 (EXPORT_ALL)")
parser.add_argument("--task", type=str, default="Igris-Teleop-UpperBody-Abs-v0", help="gym 태스크 id")
parser.add_argument(
    # 기본값을 절대경로로 둔다 — 상대경로면 실행 위치(보통 ~/IsaacLab, 수정 금지 트리) 아래에
    # datasets/가 생긴다.
    "--dataset_file",
    type=str,
    default="/home/rcv/data/igris_c_teleop/igris_teleop.hdf5",
    help="에피소드를 쓸 HDF5 경로",
)
parser.add_argument(
    "--step_hz",
    type=int,
    default=0,
    help="메인루프 상한(Hz). 0(기본)이면 상한 없이 XR 프레임에 맞춰 돈다 — teleop.py와 같은 페이싱.",
)
parser.add_argument(
    "--synthetic",
    action="store_true",
    help="디바이스 없이 스크립트 궤적으로 2 에피소드를 녹화하고 종료 (recorder 배선 스모크)",
)
parser.add_argument(
    "--cloudxr_env",
    type=str,
    default="cloudxrjs",
    help="CloudXR .env 경로 또는 축약어: 'cloudxrjs'(Quest/Pico, 기본) / 'avp' / 'none'(자동 기동 끔)",
)
parser.add_argument(
    "--auto_launch_cloudxr",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="CloudXR 런타임 자동 기동. --no-auto_launch_cloudxr로 끈다(외부 수동 기동 시).",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import numpy as np
import torch

import igris_c_teleop.envs  # noqa: F401  (gym 등록)
from igris_c_teleop.ik.pink_cfg import HAND_JOINT_NAMES, WAIST_JOINT_NAMES
from isaaclab.envs.mdp.recorders.recorders_cfg import ActionStateRecorderManagerCfg
from isaaclab.managers import DatasetExportMode
from isaaclab_teleop import create_isaac_teleop_device, poll_control_events
from teleop_common import (  # 같은 scripts/ 디렉토리 — AppLauncher 이후에만 import 가능
    UpperBodyRetargeter,
    prepare_env_cfg,
    resolve_cloudxr_env,
)

# --synthetic 궤적: Task 7 게이트(scripted_targets_test.py)와 같은 완화 원궤적
SYNTHETIC_EPISODES = 2
SYNTHETIC_STEPS = 400
SYNTHETIC_RADIUS = 0.06
SYNTHETIC_OMEGA = 0.4


class RateLimiter:
    """루프 주기 제한 (``~/IsaacLab/scripts/tools/record_demos.py``의 동명 클래스 이식)."""

    def __init__(self, hz: int):
        self.hz = hz
        self.last_time = time.time()
        self.sleep_duration = 1.0 / hz
        self.render_period = min(0.033, self.sleep_duration)

    def sleep(self, env):
        """지정 주기까지 대기한다. 대기 중에도 렌더는 계속 돌린다."""
        next_wakeup_time = self.last_time + self.sleep_duration
        while time.time() < next_wakeup_time:
            time.sleep(self.render_period)
            env.sim.render()

        self.last_time = self.last_time + self.sleep_duration

        # 루프가 너무 느려 시간이 앞질러 간 경우를 따라잡는다
        if self.last_time < time.time():
            while self.last_time < time.time():
                self.last_time += self.sleep_duration


env_cfg = prepare_env_cfg(args_cli.task, args_cli.device)

# --- recorder 배선 (원형: record_demos.py:286-289) ---------------------------------
dataset_path = os.path.abspath(args_cli.dataset_file)
os.makedirs(os.path.dirname(dataset_path), exist_ok=True)
env_cfg.recorders = ActionStateRecorderManagerCfg()
env_cfg.recorders.dataset_export_dir_path = os.path.dirname(dataset_path)
env_cfg.recorders.dataset_filename = os.path.splitext(os.path.basename(dataset_path))[0]
# 자유 조작 = success 개념 없음 → 성공/실패 구분 없이 전 에피소드를 한 파일에 쓴다.
env_cfg.recorders.dataset_export_mode = DatasetExportMode.EXPORT_ALL
# obs를 항별 dict로 남긴다. concatenate하면 HDF5에 obs/<항> 대신 평탄 벡터 하나만 남아
# 변환기가 joint_pos를 골라낼 수 없다.
env_cfg.observations.policy.concatenate_terms = False
# RecorderManager가 HDF5 루트 속성(env_args)에 기록하는 env 이름
env_cfg.env_name = args_cli.task

env = gym.make(args_cli.task, cfg=env_cfg).unwrapped
env.reset()


def export_episode(reason: str) -> None:
    """현재 에피소드를 파일로 확정한다 (에피소드 경계).

    ``force_export_or_skip=False``는 ``record_pre_reset`` 내부의 자동 export를 끈다 —
    성공 여부를 정한 뒤 명시적으로 내보내는 record_demos.py와 같은 순서를 쓴다.
    EXPORT_ALL이라 success=False(자유 조작)도 그대로 파일에 들어간다.
    """
    env.recorder_manager.record_pre_reset([0], force_export_or_skip=False)
    env.recorder_manager.export_episodes([0])
    n = (
        env.recorder_manager.exported_successful_episode_count
        + env.recorder_manager.exported_failed_episode_count
    )
    print(f"[record] 에피소드 export ({reason}) — 누적 {n}개 → {dataset_path}")


if args_cli.synthetic:
    # 디바이스 없이 recorder 배선만 검증한다. 궤적·판정은 Task 7 게이트와 동일한 원궤적.
    robot = env.scene["robot"]
    lidx = robot.body_names.index("Link_Wrist_Pitch_Left")
    ridx = robot.body_names.index("Link_Wrist_Pitch_Right")

    def ee_pose_action():
        """현재 EE 월드 포즈를 [pos, quat xyzw] 7D로 (액션 규약에 맞춰) 추출.

        Isaac Lab 3.0의 ``body_quat_w``는 이미 (x, y, z, w)라 재정렬이 필요 없다.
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
    print(f"[record] synthetic 녹화: {SYNTHETIC_EPISODES} 에피소드 × {SYNTHETIC_STEPS} 스텝 "
          f"(step_dt={env.step_dt:.4f}s)")

    for _ep in range(SYNTHETIC_EPISODES):
        for i in range(SYNTHETIC_STEPS):
            t = i * env.step_dt
            # t=0에서 오프셋이 0이라 시작 시 타겟 점프가 없다 (world x-z 평면 원궤적).
            offset = torch.tensor(
                [
                    SYNTHETIC_RADIUS * np.cos(SYNTHETIC_OMEGA * t) - SYNTHETIC_RADIUS,
                    0.0,
                    SYNTHETIC_RADIUS * np.sin(SYNTHETIC_OMEGA * t),
                ],
                dtype=torch.float32,
                device=env.device,
            )
            tgt = hold.clone()
            tgt[0:3] += offset
            tgt[7:10] += offset
            env.step(torch.cat([tgt, hand, waist]).unsqueeze(0))
        export_episode("synthetic")
        env.reset()

    env.close()
    simulation_app.update()
    simulation_app.close()
    raise SystemExit(0)

# --- 실기록 루프 (teleop.py와 동일한 구조 + 에피소드 export) --------------------------
teleoperation_active = env_cfg.isaac_teleop.teleoperation_active_default
should_reset = False


def start_teleoperation() -> None:
    global teleoperation_active
    teleoperation_active = True
    print("[record] 활성화")


def stop_teleoperation() -> None:
    global teleoperation_active
    teleoperation_active = False
    print("[record] 비활성화")


def request_reset() -> None:
    global should_reset
    should_reset = True
    print("[record] 리셋 요청 — 다음 프레임에 에피소드 export + env 리셋")


device = create_isaac_teleop_device(
    env_cfg.isaac_teleop,
    sim_device=args_cli.device,
    callbacks={"START": start_teleoperation, "STOP": stop_teleoperation, "RESET": request_reset, "R": request_reset},
    cloudxr_env_file=resolve_cloudxr_env(args_cli.cloudxr_env),
    auto_launch_cloudxr=args_cli.auto_launch_cloudxr,
)
print(device)

retargeter = UpperBodyRetargeter(env)
dt = env.step_dt
# 기본은 상한 없음 — XR 스트림이 루프를 페이싱한다. record_demos.py도 XR/IsaacTeleop 경로에서는
# rate limiter를 끈다(record_demos.py:668-669). teleop.py(M3)에는 상한이 없으므로 여기에만
# 상한을 걸면 같은 조작이 M3와 M4에서 다른 속도로 움직인다 — 매퍼의 rate limit이 sim 시간(dt)
# 기준이라 허리·핸드 슬루가 루프 주기에 따라 달라지기 때문이다. --step_hz N을 명시할 때만 건다.
rate_limiter = RateLimiter(args_cli.step_hz) if args_cli.step_hz > 0 else None
waiting_frames = 0
last_wait_log = 0.0
print(f"[record] step_dt={dt:.4f}s, 루프 상한="
      f"{f'{rate_limiter.hz}Hz' if rate_limiter else 'XR 페이싱(제한 없음, teleop.py와 동일)'}, "
      f"액션 {env.action_manager.total_action_dim}D, 데이터셋 {dataset_path}")

with device:
    device.reset()
    while simulation_app.is_running():
        with torch.inference_mode():
            stream = device.advance()
            ctrl = poll_control_events(device)
            if ctrl.is_active is not None:
                teleoperation_active = ctrl.is_active
            if ctrl.should_reset:
                should_reset = True

            if stream is None:
                # XR 세션 미시작 — 헤드셋이 CONNECT하고 클라이언트가 스트림을 열 때까지 대기.
                waiting_frames += 1
                now = time.monotonic()
                if now - last_wait_log >= 5.0:
                    print(f"[record] XR 세션 대기 중... ({waiting_frames} 프레임)")
                    last_wait_log = now
                env.sim.render()

            elif teleoperation_active:
                action = retargeter.action(stream, dt)
                if action is not None:
                    env.step(action)
                else:
                    env.sim.render()

            else:
                # 클러치 해제(STOP) 상태: 매퍼를 갱신하지 않는다. 갱신하면 매퍼 내부 상태만
                # 앞서 나가서 재-engage 순간에 허리·핸드가 한 스텝에 튄다.
                env.sim.render()

            if should_reset:
                # RESET = 에피소드 경계. 지금까지 스텝한 프레임을 한 에피소드로 확정한다.
                export_episode("RESET")
                env.reset()
                device.reset()
                retargeter.reset()
                should_reset = False
                print("[record] env 리셋 완료 — 다음 활성 프레임에서 재캘리브레이션")

        if rate_limiter is not None:
            rate_limiter.sleep(env)

env.close()
# env.close()가 sim.clear_instance()로 USD 스테이지를 닫는다. 뷰포트가 그 닫힘을 처리하도록
# 이벤트 루프를 한 번 돌린 뒤 앱을 내린다 (teleop_se3_agent.py와 동일 — Kit UI/XR 모드에 필요).
simulation_app.update()
simulation_app.close()
