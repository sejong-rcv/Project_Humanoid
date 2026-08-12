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
parser.add_argument(
    "--start_active",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="시작부터 teleop 활성 (기본 True — 현재 WebXR 클라이언트 빌드에 Start 버튼이 없음). "
    "정지 캘리브레이션 완료 후 로봇이 추종을 시작한다. --no-start_active로 비활성 시작.",
)
parser.add_argument(
    "--mcap_record", type=str, default=None,
    help="디바이스 원시 스트림을 mcap 파일로 녹화 (경로 지정). 이후 --mcap_replay로 헤드셋 없이 재생 디버깅.",
)
parser.add_argument(
    "--mcap_replay", type=str, default=None,
    help="녹화된 mcap 스트림을 재생 (헤드셋·CloudXR 불필요 — --no-auto_launch_cloudxr와 함께 사용 권장).",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
# 0·음수면 아래 출력 간격 모듈로에서 ZeroDivisionError가 난다 — 매 프레임 출력으로 clamp.
args_cli.print_every = max(1, args_cli.print_every)

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import numpy as np
import torch

import igris_c_teleop.envs  # noqa: F401  (gym 등록)

# 내부 헬퍼지만 같은 패키지다. M2에서 헤드 쿼터니언의 좌표 관례(Z-up yaw)를 눈으로 확인하려면
# 오일러각 표시가 필요하고, 매퍼가 실제로 쓰는 것과 같은 변환이어야 의미가 있다.
from igris_c_teleop.retargeting.mappers import _quat_to_euler_zyx
from isaaclab_teleop import create_isaac_teleop_device, poll_control_events
from teleop_common import (  # 같은 scripts/ 디렉토리 — AppLauncher 이후에만 import 가능
    GRIP_L,
    GRIP_R,
    HEAD,
    HEAD_QUAT,
    L_EE,
    R_EE,
    UpperBodyRetargeter,
    prepare_env_cfg,
    resolve_cloudxr_env,
)

env_cfg = prepare_env_cfg(args_cli.task, args_cli.device)

env = gym.make(args_cli.task, cfg=env_cfg).unwrapped
env.reset()

retargeter = UpperBodyRetargeter(env)

teleoperation_active = args_cli.start_active or env_cfg.isaac_teleop.teleoperation_active_default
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
    mcap_record_path=args_cli.mcap_record,
    mcap_replay_path=args_cli.mcap_replay,
)
print(device)

dt = env.step_dt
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
                action = retargeter.action(stream, dt)
                if action is not None:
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
                retargeter.reset()
                should_reset = False
                print("[teleop] env 리셋 완료 — 다음 활성 프레임에서 재캘리브레이션")

env.close()
# env.close()가 sim.clear_instance()로 USD 스테이지를 닫는다. 뷰포트가 그 닫힘을 처리하도록
# 이벤트 루프를 한 번 돌린 뒤 앱을 내린다 (teleop_se3_agent.py와 동일 — Kit UI/XR 모드에 필요).
simulation_app.update()
simulation_app.close()
