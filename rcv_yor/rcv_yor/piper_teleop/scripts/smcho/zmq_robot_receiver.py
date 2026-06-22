#!/usr/bin/env python3
"""RealTrajectorySend ZMQ pose를 받아 실제 YOR Piper 양팔에 적용한다.

이 파일은 실제 로봇 전용 entrypoint다. MuJoCo data.qpos를 쓰지 않고,
매 frame 실제 로봇 joint feedback을 읽어서 IK seed와 safety check에 쓴다.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
import sys
import time

import numpy as np


SCRIPT_PATH = Path(__file__).resolve()
RCV_YOR_ROOT = SCRIPT_PATH.parents[4]
if str(RCV_YOR_ROOT) not in sys.path:
    sys.path.insert(0, str(RCV_YOR_ROOT))

from rcv_yor.piper_teleop.scripts.smcho.ik_solver import (  # noqa: E402
    BimanualPiperIKSolver,
    DEFAULT_URDF_PATH,
    _quat_to_rot,
)
from rcv_yor.piper_teleop.scripts.smcho.robot_apply import (  # noqa: E402
    PiperRobotApplier,
    RobotApplyConfig,
)


DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 5557
DEFAULT_RECEIVE_TIMEOUT_MS = 5
DEFAULT_PRINT_EVERY = 30
DEFAULT_SQUEEZE_THRESHOLD = 0.5
DEFAULT_START_MAX_EE_POS_DELTA = 0.30
DEFAULT_MAX_LIVE_JOINT_DELTA = 0.35


def parse_args() -> argparse.Namespace:
    """CLI argument를 읽는다."""
    parser = argparse.ArgumentParser(
        prog="zmq_robot_receiver",
        description=(
            "Unity RealTrajectorySend ZMQ를 subscribe하고, 실제 로봇 feedback q를 읽어 "
            "IK를 푼 뒤 양팔 Piper에 joint target을 적용한다."
        ),
    )
    parser.add_argument("--host", default=DEFAULT_HOST, help="ZMQ host")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="ZMQ port")
    parser.add_argument("--timeout-ms", type=int, default=DEFAULT_RECEIVE_TIMEOUT_MS, help="ZMQ receive timeout(ms)")
    parser.add_argument("--count", type=int, default=0, help="처리할 ZMQ frame 수. 0이면 계속 실행")
    parser.add_argument("--max-idle-s", type=float, default=0.0, help="ZMQ frame이 없을 때 종료할 idle 시간(s). 0이면 계속 대기")
    parser.add_argument("--print-every", type=int, default=DEFAULT_PRINT_EVERY, help="몇 frame마다 상태를 출력할지 설정")
    parser.add_argument("--delta-print-every", type=int, default=1, help="EE 위치 차이를 몇 frame마다 출력할지 설정")
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF_PATH, help="IK solver URDF path")
    parser.add_argument("--quat-order", choices=("xyzw", "wxyz"), default="xyzw", help="ZMQ quaternion order")
    parser.add_argument(
        "--no-require-squeeze",
        action="store_true",
        help="양손 hand trigger(squeeze)가 눌리지 않아도 teleop 적용을 진행",
    )
    parser.add_argument(
        "--squeeze-threshold",
        type=float,
        default=DEFAULT_SQUEEZE_THRESHOLD,
        help="hand_trigger_pressed가 없을 때 analog hand_trigger를 pressed로 볼 임계값",
    )
    parser.add_argument(
        "--start-max-ee-pos-delta",
        type=float,
        default=DEFAULT_START_MAX_EE_POS_DELTA,
        help="teleop 시작을 허용할 current EE 위치와 target EE 위치의 최대 차이(m)",
    )
    parser.add_argument(
        "--max-live-joint-delta",
        type=float,
        default=DEFAULT_MAX_LIVE_JOINT_DELTA,
        help="활성 teleop 중 current feedback q와 새 IK target q의 joint별 최대 허용 차이(rad)",
    )
    parser.add_argument("--stream-hz", type=float, default=30.0, help="Piper MIT target stream rate")
    parser.add_argument("--stream-vel", type=float, default=None, help="Piper MIT target ramp speed(rad/s)")
    parser.add_argument("--no-gravity", action="store_true", help="gravity compensation wrapper를 쓰지 않음")
    parser.add_argument("--no-confirm-before-enable", action="store_true", help="torque enable 전 Enter 확인을 생략")
    parser.add_argument("--no-home-on-shutdown", action="store_true", help="종료 시 home 복귀 없이 disable/disconnect")
    parser.add_argument("--dry-run", action="store_true", help="실제 enable/apply 없이 joint 적용 직전까지만 실행")
    return parser.parse_args()


def pose_from_meta(meta: dict, side: str) -> tuple[np.ndarray, np.ndarray] | None:
    """meta에서 side의 pos/quat를 꺼낸다."""
    pose = meta.get(side)
    if not isinstance(pose, dict):
        return None
    pos = pose.get("pos")
    quat = pose.get("quat")
    if pos is None or quat is None or len(pos) != 3 or len(quat) != 4:
        return None
    return np.asarray(pos, dtype=float), np.asarray(quat, dtype=float)


def squeeze_pressed(meta: dict, side: str, threshold: float) -> bool:
    """ZMQ buttons에서 side hand trigger(squeeze)가 눌렸는지 읽는다."""
    buttons = meta.get("buttons")
    if not isinstance(buttons, dict):
        return False
    side_buttons = buttons.get(side)
    if not isinstance(side_buttons, dict):
        return False
    pressed = side_buttons.get("hand_trigger_pressed")
    if isinstance(pressed, bool) and pressed:
        return True
    value = side_buttons.get("hand_trigger")
    if isinstance(value, (int, float)):
        return float(value) >= threshold
    return False


def both_squeezes_pressed(meta: dict, threshold: float) -> bool:
    """left/right squeeze가 둘 다 눌렸을 때만 True."""
    return squeeze_pressed(meta, "left", threshold) and squeeze_pressed(meta, "right", threshold)


def pose_to_root_6d(solver, pos: np.ndarray, quat: np.ndarray, quat_order: str) -> np.ndarray:
    """root/robot_base 기준 [pos, quat]을 IK solver의 6D pose로 바꾼다."""
    rot = _quat_to_rot(quat, quat_order)
    rpy = solver.kin.pin.rpy.matrixToRpy(rot)
    return np.concatenate((np.asarray(pos, dtype=float), np.asarray(rpy, dtype=float)))


def read_feedback_q(left_robot: PiperRobotApplier, right_robot: PiperRobotApplier) -> tuple[np.ndarray, np.ndarray]:
    """실제 로봇의 left/right current joint feedback을 읽는다."""
    left_q = left_robot.get_joint_angles()
    right_q = right_robot.get_joint_angles()
    if left_q is None:
        raise RuntimeError("[left] no joint feedback")
    if right_q is None:
        raise RuntimeError("[right] no joint feedback")
    left_q = np.asarray(left_q, dtype=float)
    right_q = np.asarray(right_q, dtype=float)
    if left_q.shape != (6,) or right_q.shape != (6,):
        raise RuntimeError(f"joint feedback must be shape (6,), got left={left_q.shape} right={right_q.shape}")
    return left_q, right_q


def solve_pose_frame(
    solver: BimanualPiperIKSolver,
    meta: dict,
    current_left_q: np.ndarray,
    current_right_q: np.ndarray,
    quat_order: str,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """ZMQ pose frame 하나를 실제 feedback q seed 기준 IK joint target으로 바꾼다."""
    left = pose_from_meta(meta, "left")
    right = pose_from_meta(meta, "right")
    if left is None or right is None:
        raise ValueError("meta must contain left/right pos and quat")

    ee_frame = meta.get("ee_frame", "arm_base")
    if ee_frame == "arm_base":
        result = solver.solve_base_poses(
            left[0],
            left[1],
            right[0],
            right[1],
            current_left_q=current_left_q,
            current_right_q=current_right_q,
            quat_order=quat_order,
        )
        return result["left_q"], result["right_q"], result

    if ee_frame == "robot_base":
        left_pose = pose_to_root_6d(solver.left, left[0], left[1], quat_order)
        right_pose = pose_to_root_6d(solver.right, right[0], right[1], quat_order)
        left_q, left_info = solver.left.solve_realtime(left_pose, current_q=current_left_q)
        right_q, right_info = solver.right.solve_realtime(right_pose, current_q=current_right_q)
        left_info["target_pose_world"] = left_pose
        right_info["target_pose_world"] = right_pose
        return left_q, right_q, {"left_info": left_info, "right_info": right_info}

    raise ValueError(f"unsupported ee_frame: {ee_frame!r}")


def target_world_positions(info: dict) -> tuple[np.ndarray | None, np.ndarray | None]:
    """IK info에서 left/right target EE world position을 꺼낸다."""
    left_pose = info.get("left_info", {}).get("target_pose_world")
    right_pose = info.get("right_info", {}).get("target_pose_world")
    left_pos = None if left_pose is None else np.asarray(left_pose[:3], dtype=float)
    right_pos = None if right_pose is None else np.asarray(right_pose[:3], dtype=float)
    return left_pos, right_pos


def current_ee_positions(
    solver: BimanualPiperIKSolver,
    left_q: np.ndarray,
    right_q: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """실제 feedback q에서 FK로 current EE 위치를 계산한다."""
    return solver.left.kin.pose(left_q)[:3], solver.right.kin.pose(right_q)[:3]


def ee_targets_close(
    left_ee_pos: np.ndarray,
    right_ee_pos: np.ndarray,
    left_target_pos: np.ndarray,
    right_target_pos: np.ndarray,
    threshold: float,
) -> tuple[bool, float]:
    """현재 EE 위치와 target EE 위치가 시작하기에 충분히 가까운지 검사한다."""
    left_err = float(np.linalg.norm(np.asarray(left_target_pos, dtype=float) - np.asarray(left_ee_pos, dtype=float)))
    right_err = float(np.linalg.norm(np.asarray(right_target_pos, dtype=float) - np.asarray(right_ee_pos, dtype=float)))
    max_err = max(left_err, right_err)
    return max_err <= threshold, max_err


def ee_position_deltas_cm(
    left_ee_pos: np.ndarray,
    right_ee_pos: np.ndarray,
    left_target_pos: np.ndarray,
    right_target_pos: np.ndarray,
) -> tuple[float, float, float]:
    """left/right current EE와 target EE 위치 차이를 cm 단위로 반환한다."""
    left_cm = 100.0 * float(np.linalg.norm(np.asarray(left_target_pos, dtype=float) - np.asarray(left_ee_pos, dtype=float)))
    right_cm = 100.0 * float(np.linalg.norm(np.asarray(right_target_pos, dtype=float) - np.asarray(right_ee_pos, dtype=float)))
    return left_cm, right_cm, max(left_cm, right_cm)


def joint_targets_close(
    left_q_now: np.ndarray,
    right_q_now: np.ndarray,
    left_q_target: np.ndarray,
    right_q_target: np.ndarray,
    threshold: float,
) -> tuple[bool, float]:
    """실제 feedback q와 새 IK target q가 live 적용하기에 충분히 가까운지 검사한다."""
    left_err = np.asarray(left_q_target, dtype=float) - np.asarray(left_q_now, dtype=float)
    right_err = np.asarray(right_q_target, dtype=float) - np.asarray(right_q_now, dtype=float)
    max_err = float(max(np.max(np.abs(left_err)), np.max(np.abs(right_err))))
    return max_err <= threshold, max_err


def make_robot(side: str, args: argparse.Namespace) -> PiperRobotApplier:
    """CLI option을 RobotApplyConfig로 바꿔 한 팔 applier를 만든다."""
    config = RobotApplyConfig(side=side)
    config = replace(
        config,
        stream_hz=args.stream_hz,
        stream_vel=args.stream_vel,
        use_gravity=not args.no_gravity,
        confirm_before_enable=False,
        home_on_shutdown=not args.no_home_on_shutdown,
    )
    return PiperRobotApplier(config)


def confirm_enable_once(args: argparse.Namespace) -> None:
    """양팔 torque enable 전에 한 번만 사용자 확인을 받는다."""
    if args.no_confirm_before_enable:
        return
    print("WARNING: about to enable both arms (torque ON).")
    print("         Arms will HOLD current pose, then follow IK joint targets from the ZMQ stream.")
    print("         Keep e-stop ready.")
    input("Press Enter to enable both arms, or Ctrl-C to abort... ")


def hold_current_feedback(left_robot: PiperRobotApplier, right_robot: PiperRobotApplier) -> None:
    """teleop pause 시 실제 feedback 자세를 hold target으로 잡는다."""
    if not left_robot.enabled or not right_robot.enabled:
        return
    left_q, right_q = read_feedback_q(left_robot, right_robot)
    left_robot.apply(left_q)
    right_robot.apply(right_q)


def print_ee_delta_cm(received: int, left_cm: float, right_cm: float, max_cm: float, active: bool) -> None:
    """left/right EE 위치 차이를 cm로 출력한다."""
    state = "active" if active else "waiting"
    print(f"[{received}] EE delta ({state}) L={left_cm:.1f}cm R={right_cm:.1f}cm max={max_cm:.1f}cm")


def print_status(
    received: int,
    meta: dict,
    left_q: np.ndarray,
    right_q: np.ndarray,
    info: dict,
    max_joint_delta: float,
    left_ee_delta_cm: float,
    right_ee_delta_cm: float,
) -> None:
    """현재 실제 로봇 적용 상태를 출력한다."""
    left_info = info.get("left_info", {})
    right_info = info.get("right_info", {})
    print(
        f"[{received}] seq={meta.get('seq')} ee_frame={meta.get('ee_frame')} "
        f"left_success={left_info.get('success')} right_success={right_info.get('success')} "
        f"left_err={left_info.get('pos_err')} right_err={right_info.get('pos_err')} "
        f"max_joint_delta={max_joint_delta:.3f} "
        f"ee_delta_cm(L/R)=({left_ee_delta_cm:.1f}, {right_ee_delta_cm:.1f})"
    )
    print(f"    target right={np.round(right_q, 4).tolist()}")
    print(f"    target left ={np.round(left_q, 4).tolist()}")


def validate_args(args: argparse.Namespace) -> int:
    """CLI argument를 검증한다."""
    if args.timeout_ms <= 0:
        print("--timeout-ms must be > 0", file=sys.stderr)
        return 2
    if args.count < 0:
        print("--count must be >= 0", file=sys.stderr)
        return 2
    if args.max_idle_s < 0:
        print("--max-idle-s must be >= 0", file=sys.stderr)
        return 2
    if args.print_every <= 0:
        print("--print-every must be > 0", file=sys.stderr)
        return 2
    if args.delta_print_every <= 0:
        print("--delta-print-every must be > 0", file=sys.stderr)
        return 2
    if not 0.0 <= args.squeeze_threshold <= 1.0:
        print("--squeeze-threshold must be between 0 and 1", file=sys.stderr)
        return 2
    if args.start_max_ee_pos_delta <= 0:
        print("--start-max-ee-pos-delta must be > 0", file=sys.stderr)
        return 2
    if args.max_live_joint_delta <= 0:
        print("--max-live-joint-delta must be > 0", file=sys.stderr)
        return 2
    if args.stream_hz <= 0:
        print("--stream-hz must be > 0", file=sys.stderr)
        return 2
    if args.stream_vel is not None and args.stream_vel <= 0:
        print("--stream-vel must be > 0", file=sys.stderr)
        return 2
    return 0


def main() -> int:
    """ZMQ receiver, IK solver, 실제 로봇 적용 루프를 실행한다."""
    args = parse_args()
    arg_error = validate_args(args)
    if arg_error:
        return arg_error

    try:
        import zmq
    except ImportError:
        print("pyzmq is not installed. Install it with: python -m pip install pyzmq", file=sys.stderr)
        return 1

    solver = BimanualPiperIKSolver(urdf_path=args.urdf)
    left_robot = make_robot("left", args)
    right_robot = make_robot("right", args)

    endpoint = f"tcp://{args.host}:{args.port}"
    context = zmq.Context.instance()
    socket = context.socket(zmq.SUB)
    socket.setsockopt(zmq.RCVHWM, 1)
    socket.setsockopt(zmq.RCVTIMEO, args.timeout_ms)
    socket.setsockopt_string(zmq.SUBSCRIBE, "")
    socket.connect(endpoint)

    print(f"zmq_robot_receiver connected SUB to {endpoint}")
    print(f"Loaded IK URDF: {args.urdf}")
    print("Robot q order: left/right joint1..6 from pyAgxArm feedback")
    if args.no_require_squeeze:
        print("Squeeze gate: disabled")
    else:
        print("Squeeze gate: enabled; teleop applies only while both hand triggers are pressed.")
    print(f"Start gate: current EE must be within {args.start_max_ee_pos_delta:.3f} m of target EE.")
    print(f"Live gate: current feedback q must stay within {args.max_live_joint_delta:.3f} rad of IK target.")
    if args.dry_run:
        print("DRY RUN: robot feedback is read, but enable/apply/hold commands are never sent.")

    teleop_active = False
    enable_confirmed = False
    received = 0
    last_rx_time = time.monotonic()
    try:
        print("Connecting robot arms for feedback only...")
        left_robot.connect()
        right_robot.connect()
        print("Connected. Torque is still OFF until start gates pass and enable() is called.")

        while args.count <= 0 or received < args.count:
            try:
                parts = socket.recv_multipart()
            except zmq.Again:
                if args.max_idle_s > 0 and time.monotonic() - last_rx_time >= args.max_idle_s:
                    print(f"[zmq_robot_receiver] no ZMQ frames for {args.max_idle_s:.1f}s; exiting")
                    break
                continue

            received += 1
            last_rx_time = time.monotonic()
            try:
                meta = json.loads(parts[0].decode("utf-8"))
                if not args.no_require_squeeze and not both_squeezes_pressed(meta, args.squeeze_threshold):
                    if teleop_active:
                        if not args.dry_run:
                            hold_current_feedback(left_robot, right_robot)
                        teleop_active = False
                        if args.dry_run:
                            print(f"[{received}] squeeze released; dry-run teleop paused")
                        else:
                            print(f"[{received}] squeeze released; teleop paused and current feedback q held")
                    if received == 1 or received % args.print_every == 0:
                        print(f"[{received}] waiting for both squeezes; robot target not updated")
                    continue

                left_q_now, right_q_now = read_feedback_q(left_robot, right_robot)
                left_q_target, right_q_target, info = solve_pose_frame(
                    solver,
                    meta,
                    left_q_now,
                    right_q_now,
                    args.quat_order,
                )
                left_target_pos, right_target_pos = target_world_positions(info)
                if left_target_pos is None or right_target_pos is None:
                    if received == 1 or received % args.print_every == 0:
                        print(f"[{received}] waiting for target EE position before teleop")
                    continue
                left_ee_pos, right_ee_pos = current_ee_positions(solver, left_q_now, right_q_now)
                left_ee_delta_cm, right_ee_delta_cm, max_ee_delta_cm = ee_position_deltas_cm(
                    left_ee_pos,
                    right_ee_pos,
                    left_target_pos,
                    right_target_pos,
                )
                if received == 1 or received % args.delta_print_every == 0:
                    print_ee_delta_cm(
                        received,
                        left_ee_delta_cm,
                        right_ee_delta_cm,
                        max_ee_delta_cm,
                        teleop_active,
                    )

                if not teleop_active:
                    close_enough, max_ee_delta_m = ee_targets_close(
                        left_ee_pos,
                        right_ee_pos,
                        left_target_pos,
                        right_target_pos,
                        args.start_max_ee_pos_delta,
                    )
                    if not close_enough:
                        if received == 1 or received % args.print_every == 0:
                            print(
                                f"[{received}] waiting for close EE start; "
                                f"max_ee_pos_delta={max_ee_delta_m:.3f} m "
                                f"> {args.start_max_ee_pos_delta:.3f} m"
                            )
                        continue
                    if args.dry_run:
                        teleop_active = True
                        print(f"[{received}] dry-run reached teleop start; max_ee_pos_delta={max_ee_delta_m:.3f} m")
                    elif not enable_confirmed:
                        confirm_enable_once(args)
                        enable_confirmed = True
                        left_robot.enable()
                        right_robot.enable()
                        teleop_active = True
                        print(f"[{received}] teleop started; max_ee_pos_delta={max_ee_delta_m:.3f} m")
                    else:
                        left_robot.enable()
                        right_robot.enable()
                        teleop_active = True
                        print(f"[{received}] teleop started; max_ee_pos_delta={max_ee_delta_m:.3f} m")

                live_ok, max_joint_delta = joint_targets_close(
                    left_q_now,
                    right_q_now,
                    left_q_target,
                    right_q_target,
                    args.max_live_joint_delta,
                )
                if not live_ok:
                    if not args.dry_run:
                        hold_current_feedback(left_robot, right_robot)
                    teleop_active = False
                    print(
                        f"[{received}] live joint delta too large; teleop paused. "
                        f"max_joint_delta={max_joint_delta:.3f} rad "
                        f"> {args.max_live_joint_delta:.3f} rad"
                    )
                    continue

                if args.dry_run:
                    print(f"[{received}] dry-run reached joint apply stage; target not sent")
                else:
                    left_robot.apply(left_q_target)
                    right_robot.apply(right_q_target)
                if received == 1 or received % args.print_every == 0:
                    print_status(
                        received,
                        meta,
                        left_q_target,
                        right_q_target,
                        info,
                        max_joint_delta,
                        left_ee_delta_cm,
                        right_ee_delta_cm,
                    )
            except (json.JSONDecodeError, ValueError, RuntimeError) as exc:
                print(f"[{received}] skipped frame: {exc}", file=sys.stderr)
    except KeyboardInterrupt:
        print("\n[zmq_robot_receiver] stopped")
    finally:
        left_robot.shutdown()
        right_robot.shutdown()
        socket.close(0)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
