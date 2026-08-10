"""IGRIS-C 상체 teleop (Quest 3 컨트롤러 + HMD).

모드 두 가지:
  ``--print_stream``  env를 스텝하지 않고 23D 디바이스 텐서만 출력한다 (M2 게이트).
  (기본)              디바이스 텐서를 39D env 액션으로 조립해 env를 구동한다 (M3 게이트).

실행 예:
  cd /home/rcv/IsaacLab && ./isaaclab.sh -p .../scripts/teleop.py --visualizer kit --xr --print_stream

절차·판정 기준은 ``igris_c_teleop/README.md`` 참조.
"""

import argparse
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="IGRIS-C 상체 teleop (IsaacTeleop + CloudXR)")
parser.add_argument("--task", type=str, default="Igris-Teleop-UpperBody-Abs-v0", help="gym 태스크 id")
parser.add_argument("--print_stream", action="store_true", help="env 스텝 없이 디바이스 텐서만 출력 (M2)")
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
parser.add_argument("--print_every", type=int, default=10, help="--print_stream 출력 간격(프레임)")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import numpy as np
import torch

import igris_c_teleop.envs  # noqa: F401  (gym 등록)
from igris_c_teleop.ik.pink_cfg import HAND_JOINT_NAMES, WAIST_JOINT_NAMES

# 내부 헬퍼지만 같은 패키지다. M2에서 헤드 쿼터니언의 좌표 관례(Z-up yaw)를 눈으로 확인하려면
# 오일러각 표시가 필요하고, 매퍼가 실제로 쓰는 것과 같은 변환이어야 의미가 있다.
from igris_c_teleop.retargeting.mappers import HeadWaistMapper, TriggerHandMapper, _quat_to_euler_zyx
from isaaclab_teleop import (
    CLOUDXR_AVP_ENV,
    CLOUDXR_JS_ENV,
    create_isaac_teleop_device,
    poll_control_events,
    remove_camera_configs,
)
from isaaclab_tasks.utils import parse_env_cfg

# Task 8 파이프라인의 23D 디바이스 텐서 레이아웃
L_EE = slice(0, 7)
R_EE = slice(7, 14)
GRIP_L, GRIP_R = 14, 15
HEAD = slice(16, 23)
HEAD_QUAT = slice(19, 23)

# 헤드 트래킹 첫 유효 프레임 전까지 파이프라인이 내보내는 값(월드 원점 + 단위 쿼터니언).
# 이 센티널로 캘리브레이션하면 허리 기준자세가 엉뚱한 곳에 잡힌다 — 반드시 건너뛴다.
HEAD_SENTINEL = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])

# 핸드 닫힘 = 관절 상한의 80% (2026-08-10 사용자 결정)
CLOSE_FRACTIONS = np.full(len(HAND_JOINT_NAMES), 0.8)


def resolve_cloudxr_env(value: str) -> str | None:
    """``--cloudxr_env`` 축약어를 실제 .env 경로로 푼다. 'none'/빈 문자열은 None."""
    if value is None or value.strip() == "" or value.lower() == "none":
        return None
    return {"cloudxrjs": CLOUDXR_JS_ENV, "avp": CLOUDXR_AVP_ENV}.get(value.lower(), value)


env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1)
# XR 스트리밍 성능: 카메라 제거 + DLSS (teleop_se3_agent.py와 동일)
env_cfg = remove_camera_configs(env_cfg)
env_cfg.sim.render.antialiasing_mode = "DLSS"
# 자유 조작 세션은 시간으로 끊지 않는다. 두지 않으면 episode_length_s(600 s)에서 자동 리셋이
# 걸려 M3의 "10분 무크래시" 판정과 겹친다. 에피소드 경계는 클라이언트 RESET으로만 만든다.
env_cfg.terminations.time_out = None

env = gym.make(args_cli.task, cfg=env_cfg).unwrapped
env.reset()

robot = env.scene["robot"]
ik_term = env.action_manager.get_term("upper_body_ik")

limits = robot.data.joint_pos_limits.torch[0]  # (num_joints, 2)
waist_ids = [robot.joint_names.index(n) for n in WAIST_JOINT_NAMES]
# IgrisPinkInverseKinematicsAction._hand_joint_ids: preserve_order=True로 풀린 HAND_JOINT_NAMES 순서
# (Task 5 서브클래스). TriggerHandMapper가 기대하는 22칸 레이아웃과 같은 순서다.
hand_ids = ik_term._hand_joint_ids
assert len(hand_ids) == len(HAND_JOINT_NAMES), f"hand joint 수 불일치: {len(hand_ids)}"

waist_limits = limits[waist_ids].cpu().numpy()
hand_upper = limits[hand_ids, 1].cpu().numpy()
head_mapper = HeadWaistMapper(waist_limits=waist_limits)
hand_mapper = TriggerHandMapper(close_fractions=CLOSE_FRACTIONS)

teleoperation_active = env_cfg.isaac_teleop.teleoperation_active_default
should_reset = False


def start_teleoperation() -> None:
    global teleoperation_active
    teleoperation_active = True
    print("[teleop] 활성화")


def stop_teleoperation() -> None:
    global teleoperation_active
    teleoperation_active = False
    print("[teleop] 비활성화")


def request_reset() -> None:
    global should_reset
    should_reset = True
    print("[teleop] 리셋 요청 — 다음 프레임에 env 리셋")


device = create_isaac_teleop_device(
    env_cfg.isaac_teleop,
    sim_device=args_cli.device,
    callbacks={"START": start_teleoperation, "STOP": stop_teleoperation, "RESET": request_reset, "R": request_reset},
    cloudxr_env_file=resolve_cloudxr_env(args_cli.cloudxr_env),
    auto_launch_cloudxr=args_cli.auto_launch_cloudxr,
)
print(device)

dt = env.step_dt
calibrated = False
waiting_frames = 0
last_wait_log = 0.0
stream_frames = 0
print(f"[teleop] step_dt={dt:.4f}s, 액션 {env.action_manager.total_action_dim}D, 모드="
      f"{'print_stream (M2)' if args_cli.print_stream else 'full teleop (M3)'}")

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
                # 프레임 수가 아니라 벽시계로 throttle한다: headless에서는 render()가 사실상
                # no-op이라 이 루프가 수만 Hz로 돌아 프레임 기준 로그는 그대로 홍수가 된다.
                waiting_frames += 1
                now = time.monotonic()
                if now - last_wait_log >= 5.0:
                    print(f"[teleop] XR 세션 대기 중... ({waiting_frames} 프레임)")
                    last_wait_log = now
                env.sim.render()

            elif args_cli.print_stream:
                # M2: env를 건드리지 않고 디바이스 텐서만 본다.
                if stream_frames % args_cli.print_every == 0:
                    s = stream.cpu().numpy()
                    yaw, pitch, roll = np.degrees(_quat_to_euler_zyx(s[HEAD_QUAT]))
                    print(
                        f"[stream] L={np.array2string(s[L_EE][:3], precision=3, sign='+')}"
                        f" R={np.array2string(s[R_EE][:3], precision=3, sign='+')}"
                        f" grip=({s[GRIP_L]:+.0f},{s[GRIP_R]:+.0f})"
                        f" head_pos={np.array2string(s[HEAD][:3], precision=3, sign='+')}"
                        f" head_quat={np.array2string(s[HEAD_QUAT], precision=3, sign='+')}"
                        f" head_ypr=({yaw:+6.1f},{pitch:+6.1f},{roll:+6.1f})deg"
                    )
                stream_frames += 1
                env.sim.render()

            elif teleoperation_active:
                head_pose = stream[HEAD].cpu().numpy()
                # 센티널(첫 유효 헤드 프레임 전)로는 캘리브레이션하지 않는다.
                if not calibrated and not np.allclose(head_pose, HEAD_SENTINEL):
                    head_mapper.calibrate(head_pose[3:7])
                    calibrated = True
                    print("[teleop] 허리 매퍼 캘리브레이션 완료 (현재 HMD 자세 = 중립)")

                if calibrated:
                    waist_cmd = head_mapper.update(head_pose[3:7], dt)
                    hand_cmd = hand_mapper.update(
                        float(stream[GRIP_L]), float(stream[GRIP_R]), hand_upper, dt
                    )
                    # 액션 = [pink 36(좌EE 7 + 우EE 7 + 핸드 22) | waist 3] = 39D.
                    # stream[0:14]가 그대로 pink 포즈 블록이 된다. EE 타겟은 env-local 좌표계인데
                    # num_envs=1이라 월드와 동일하다 — 멀티 env로 가면 scene.env_origins 차감 필요.
                    action = torch.cat([
                        stream[0:14],
                        torch.as_tensor(hand_cmd, dtype=torch.float32, device=env.device),
                        torch.as_tensor(waist_cmd, dtype=torch.float32, device=env.device),
                    ]).unsqueeze(0)
                    env.step(action)
                else:
                    env.sim.render()

            else:
                # 클러치 해제(STOP) 상태: 매퍼를 갱신하지 않는다. 갱신하면 매퍼 내부 상태만
                # 앞서 나가서 재-engage 순간에 허리·핸드가 한 스텝에 튄다 (rate limit이 무의미해짐).
                env.sim.render()

            if should_reset:
                env.reset()
                device.reset()
                # 매퍼는 새로 만든다 — 두 매퍼 모두 rate-limit 상태(_out)를 들고 있어서,
                # 리셋된 로봇 자세(전부 0)와 어긋난 값에서 출발하면 첫 스텝에 튄다.
                head_mapper = HeadWaistMapper(waist_limits=waist_limits)
                hand_mapper = TriggerHandMapper(close_fractions=CLOSE_FRACTIONS)
                calibrated = False
                should_reset = False
                print("[teleop] env 리셋 완료 — 다음 활성 프레임에서 재캘리브레이션")

env.close()
simulation_app.close()
