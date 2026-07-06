#!/usr/bin/env python3
"""RealTrajectorySend ZMQ pose를 받아 실제 YOR Piper 양팔에 적용한다.

이 파일은 실제 로봇 전용 entrypoint다. MuJoCo data.qpos를 쓰지 않고,
매 frame 실제 로봇 joint feedback을 읽어서 IK seed와 safety check에 쓴다.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import sys
import time

import numpy as np


SCRIPT_PATH = Path(__file__).resolve()
RCV_YOR_ROOT = SCRIPT_PATH.parents[4]
if str(RCV_YOR_ROOT) not in sys.path:
    sys.path.insert(0, str(RCV_YOR_ROOT))

from rcv_yor.piper_teleop.scripts.smcho.pinocchio_ik_solver import (  # noqa: E402
    BimanualPiperIKSolver as PinocchioBimanualPiperIKSolver,
    DEFAULT_URDF_PATH,
    IKSolverConfig as PinocchioIKSolverConfig,
)
from rcv_yor.piper_teleop.config import ARMS  # noqa: E402
from rcv_yor.piper_teleop.scripts.smcho.piper_robot_applier import (  # noqa: E402
    PiperRobotApplier,
    RobotApplyConfig,
)
from rcv_yor.piper_teleop.scripts.smcho.target_source import (  # noqa: E402
    TargetSource,
    feedback_q_from_replay_record,
    target_robot_base_poses,
)
from rcv_yor.piper_teleop.scripts.smcho.diagnostics import (  # noqa: E402
    DEFAULT_PLOT_SINGULARITY,
    DEFAULT_SLOW_IK_WARN_MS,
    PLOT_OUTPUT_DIR,
    DebugLog,
    RuntimeDiagnostics,
    append_ee_plot_sample,
    append_ik_timing_sample,
    count_ik_side_issue,
    default_ee_plot_path,
    output_path_for,
    save_ee_plot,
)


DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 5557
DEFAULT_IK_BACKEND = "pinocchio"
DEFAULT_RECEIVE_TIMEOUT_MS = 5
DEFAULT_PRINT_EVERY = 30
DEFAULT_ENABLE_RETRY_COOLDOWN_S = 2.0
DEFAULT_HOME_START_SETTLE_S = 3.0
DEFAULT_HOME_SHUTDOWN_SETTLE_S = 3.0
DEFAULT_SQUEEZE_THRESHOLD = 0.8
ALLOW_ANALOG_SQUEEZE = False
DEFAULT_START_MAX_EE_POS_DELTA = 0.15
DEFAULT_MAX_LIVE_JOINT_DELTA = 0.50
DEFAULT_STREAM_HZ = 40.0
DEFAULT_STREAM_VEL = 1.2
DEFAULT_PRESTART_REPLAY = True
DEFAULT_PRESTART_TOLERANCE = 0.05
DEFAULT_PRESTART_TIMEOUT_S = 30.0
DEFAULT_PRESTART_POLL_S = 0.05
DEFAULT_EE_FRAME = "robot_base"
DEFAULT_QUAT_ORDER = "xyzw"
REQUIRE_SQUEEZE = True
USE_GRAVITY = True
CONFIRM_BEFORE_ENABLE = False
HOME_ON_SHUTDOWN = False


def parse_args() -> argparse.Namespace:
    """CLI argument를 읽는다."""
    parser = argparse.ArgumentParser(
        prog="teleop_runner",
        description=(
            "Unity RealTrajectorySend ZMQ를 subscribe하고, 실제 로봇 feedback q를 읽어 "
            "IK를 푼 뒤 양팔 Piper에 joint target을 적용한다."
        ),
    )
    parser.add_argument("--host", default=DEFAULT_HOST, help="ZMQ host")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="ZMQ port")
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF_PATH, help="URDF path for IK/FK")
    parser.add_argument(
        "--ik-backend",
        choices=("pinocchio", "pyroki"),
        default=DEFAULT_IK_BACKEND,
        help="IK/FK backend",
    )
    parser.add_argument("--timeout-ms", type=int, default=DEFAULT_RECEIVE_TIMEOUT_MS, help="ZMQ receive timeout(ms)")
    parser.add_argument("--dry-run", action="store_true", help="실제 enable/apply 없이 joint 적용 직전까지만 실행")
    parser.add_argument(
        "--zmq-test",
        action="store_true",
        help="ZMQ/replay 수신과 JSON parsing까지만 수행하고 Hz를 측정한다",
    )
    parser.add_argument(
        "--ik-test",
        action="store_true",
        help="ZMQ/replay 수신 후 IK까지만 수행하고 Hz/시간/error를 측정한다. 로봇 연결/apply는 하지 않는다",
    )
    parser.add_argument(
        "--ik-test-ignore-recorded-seed",
        action="store_true",
        help="--ik-test replay에서 기록된 feedback q seed를 무시하고 이전 IK 결과를 seed로 사용한다",
    )
    parser.add_argument(
        "--ik-test-ignore-gates",
        action="store_true",
        help="--ik-test에서 squeeze/start gate를 무시하고 모든 valid target pose를 IK로 푼다",
    )
    parser.add_argument(
        "--home-on-start",
        action="store_true",
        help="ZMQ teleop 시작 전에 양팔을 config.py의 home joint pose로 먼저 보낸다",
    )
    parser.add_argument(
        "--home-start-settle-s",
        type=float,
        default=DEFAULT_HOME_START_SETTLE_S,
        help="--home-on-start 적용 후 기다릴 시간(s)",
    )
    parser.add_argument(
        "--home-on-shutdown",
        action="store_true",
        default=HOME_ON_SHUTDOWN,
        help="종료/disable 전에 양팔을 config.py의 home joint pose로 보낸다",
    )
    parser.add_argument(
        "--disable-pose-on-shutdown",
        action="store_true",
        help="종료/disable 전에 양팔을 config.py의 disable_pose joint pose로 보낸다",
    )
    parser.add_argument(
        "--home-shutdown-settle-s",
        type=float,
        default=DEFAULT_HOME_SHUTDOWN_SETTLE_S,
        help="--home-on-shutdown 적용 후 disable 전 기다릴 시간(s)",
    )
    parser.add_argument(
        "--ee-plot-path",
        type=Path,
        default=None,
        help="종료 시 target-IK FK/current FK EE error plot을 저장할 PNG path",
    )
    parser.add_argument(
        "--no-ee-plot",
        action="store_true",
        help="종료 시 EE trajectory plot 저장을 비활성화",
    )
    parser.add_argument(
        "--record-trajectory",
        type=Path,
        default=None,
        help="처리한 ZMQ meta trajectory를 NPY로 저장할 path",
    )
    parser.add_argument(
        "--replay-trajectory",
        type=Path,
        default=None,
        help="record한 NPY trajectory를 ZMQ 대신 replay할 path",
    )
    parser.add_argument(
        "--replay-rate",
        type=float,
        default=1.0,
        help="replay 시간 배속. 1.0이면 record timing 그대로, 0이면 가능한 빠르게 처리",
    )
    parser.add_argument(
        "--no-require-squeeze",
        action="store_true",
        help="hand trigger squeeze gate를 끄고 valid target pose만 있으면 적용한다",
    )
    parser.add_argument(
        "--no-prestart-replay",
        action="store_true",
        help="replay 시작 전 첫 IK joint pose로 천천히 이동하는 prestart를 끈다",
    )
    parser.add_argument(
        "--prestart-tolerance",
        type=float,
        default=DEFAULT_PRESTART_TOLERANCE,
        help="replay prestart 도착 판정 joint tolerance(rad)",
    )
    parser.add_argument(
        "--prestart-timeout-s",
        type=float,
        default=DEFAULT_PRESTART_TIMEOUT_S,
        help="replay prestart 도착 대기 timeout(s). 0이면 timeout 없음",
    )
    return parser.parse_args()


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
    target_poses: tuple[np.ndarray, np.ndarray],
    current_left_q: np.ndarray,
    current_right_q: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Solve one already-parsed robot_base target pose frame."""
    left_pose, right_pose = target_poses
    if hasattr(solver, "solve_world_poses"):
        result = solver.solve_world_poses(
            left_pose,
            right_pose,
            current_left_q=current_left_q,
            current_right_q=current_right_q,
        )
        return result["left_q"], result["right_q"], result

    left_started_at = time.perf_counter()
    left_q, left_info = solver.left.solve_realtime(left_pose, current_q=current_left_q)
    left_info["solve_time_ms"] = (time.perf_counter() - left_started_at) * 1000.0
    right_started_at = time.perf_counter()
    right_q, right_info = solver.right.solve_realtime(right_pose, current_q=current_right_q)
    right_info["solve_time_ms"] = (time.perf_counter() - right_started_at) * 1000.0
    left_info["target_pose_world"] = left_pose
    right_info["target_pose_world"] = right_pose
    return left_q, right_q, {"left_info": left_info, "right_info": right_info}


# ---------------------------------------------------------------------------
# Robot feedback, safety gates, and solver/applier construction
# ---------------------------------------------------------------------------


def current_ee_positions(
    solver: BimanualPiperIKSolver,
    left_q: np.ndarray,
    right_q: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """실제 feedback q에서 FK로 current EE 위치를 계산한다."""
    return solver.left.kin.pose(left_q)[:3], solver.right.kin.pose(right_q)[:3]


def current_ee_robot_base_poses(
    solver: BimanualPiperIKSolver,
    left_q: np.ndarray,
    right_q: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """실제 feedback q에서 robot base(root) 기준 current EE pose [pos, rpy]를 계산한다."""
    return solver.left.kin.pose(left_q), solver.right.kin.pose(right_q)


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


def joint_targets_close(
    left_q_now: np.ndarray,
    right_q_now: np.ndarray,
    left_q_target: np.ndarray,
    right_q_target: np.ndarray,
    threshold: float | np.ndarray,
) -> tuple[bool, float]:
    """실제 feedback q와 새 IK target q가 live 적용하기에 충분히 가까운지 검사한다."""
    left_err = np.asarray(left_q_target, dtype=float) - np.asarray(left_q_now, dtype=float)
    right_err = np.asarray(right_q_target, dtype=float) - np.asarray(right_q_now, dtype=float)
    threshold_arr = np.asarray(threshold, dtype=float)
    if threshold_arr.shape == ():
        threshold_arr = np.full((6,), float(threshold_arr), dtype=float)
    if threshold_arr.shape != (6,):
        raise ValueError(f"joint delta threshold must be scalar or shape (6,), got {threshold_arr.shape}")
    max_err = float(max(np.max(np.abs(left_err)), np.max(np.abs(right_err))))
    return bool(np.all(np.abs(left_err) <= threshold_arr) and np.all(np.abs(right_err) <= threshold_arr)), max_err


def rate_limit_joint_targets(
    left_q_now: np.ndarray,
    right_q_now: np.ndarray,
    left_q_target: np.ndarray,
    right_q_target: np.ndarray,
    max_delta: float | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """IK target을 현재 feedback q에서 max_delta 이내의 bounded step으로 바꾼다."""
    max_delta_arr = np.asarray(max_delta, dtype=float)
    if max_delta_arr.shape == ():
        max_delta_arr = np.full((6,), float(max_delta_arr), dtype=float)
    if max_delta_arr.shape != (6,):
        raise ValueError(f"joint delta max must be scalar or shape (6,), got {max_delta_arr.shape}")

    left_q_now = np.asarray(left_q_now, dtype=float)
    right_q_now = np.asarray(right_q_now, dtype=float)
    left_step = np.clip(np.asarray(left_q_target, dtype=float) - left_q_now, -max_delta_arr, max_delta_arr)
    right_step = np.clip(np.asarray(right_q_target, dtype=float) - right_q_now, -max_delta_arr, max_delta_arr)
    return left_q_now + left_step, right_q_now + right_step


def max_joint_delta_detail(
    left_q_now: np.ndarray,
    right_q_now: np.ndarray,
    left_q_target: np.ndarray,
    right_q_target: np.ndarray,
) -> tuple[str, int, float, float, float]:
    """left/right target-current 중 가장 큰 joint delta 정보를 반환한다."""
    left_err = np.asarray(left_q_target, dtype=float) - np.asarray(left_q_now, dtype=float)
    right_err = np.asarray(right_q_target, dtype=float) - np.asarray(right_q_now, dtype=float)
    left_idx = int(np.argmax(np.abs(left_err)))
    right_idx = int(np.argmax(np.abs(right_err)))
    if abs(left_err[left_idx]) >= abs(right_err[right_idx]):
        return "left", left_idx + 1, float(left_err[left_idx]), float(left_q_now[left_idx]), float(left_q_target[left_idx])
    return "right", right_idx + 1, float(right_err[right_idx]), float(right_q_now[right_idx]), float(right_q_target[right_idx])


def make_robot(
    side: str,
    *,
    home_on_shutdown: bool,
    disable_pose_on_shutdown: bool,
    home_shutdown_settle_s: float,
) -> PiperRobotApplier:
    """상단 상수 설정을 RobotApplyConfig로 바꿔 한 팔 applier를 만든다."""
    config = RobotApplyConfig(side=side)
    shutdown_pose = "disable" if disable_pose_on_shutdown else "home"
    config = replace(
        config,
        stream_hz=DEFAULT_STREAM_HZ,
        stream_vel=DEFAULT_STREAM_VEL,
        use_gravity=USE_GRAVITY,
        confirm_before_enable=False,
        home_on_shutdown=home_on_shutdown or disable_pose_on_shutdown,
        shutdown_pose=shutdown_pose,
        home_settle_s=home_shutdown_settle_s,
    )
    return PiperRobotApplier(config)


def make_ik_solver(backend: str, urdf_path: Path):
    """선택된 IK backend의 bimanual solver를 만든다."""
    if backend == "pinocchio":
        ik_config = PinocchioIKSolverConfig(
            max_iters=40,
            max_step=0.12,
            seed_weight=0.01,
            damping=0.03,
        )
        return PinocchioBimanualPiperIKSolver(
            urdf_path=urdf_path,
            left_config=ik_config,
            right_config=ik_config,
        )
    if backend == "pyroki":
        from rcv_yor.piper_teleop.scripts.smcho.pyroki_ik_solver import (
            BimanualPiperIKSolver as PyrokiBimanualPiperIKSolver,
            jax_runtime_summary,
        )

        solver = PyrokiBimanualPiperIKSolver(urdf_path=urdf_path)
        print(f"PyRoki JAX runtime: {jax_runtime_summary()}")
        return solver
    raise ValueError(f"unsupported IK backend: {backend!r}")


def confirm_enable_once() -> None:
    """양팔 torque enable 전에 한 번만 사용자 확인을 받는다."""
    if not CONFIRM_BEFORE_ENABLE:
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


def enable_robots_if_needed(left_robot: PiperRobotApplier, right_robot: PiperRobotApplier) -> None:
    """아직 enabled가 아닌 arm만 enable한다."""
    if not left_robot.enabled:
        left_robot.enable()
    if not right_robot.enabled:
        right_robot.enable()


def warmup_ik_solver_if_needed(
    solver: BimanualPiperIKSolver,
    left_q: np.ndarray,
    right_q: np.ndarray,
) -> None:
    """Compile/warm up bimanual IK before realtime target processing starts."""
    if not hasattr(solver, "solve_world_poses"):
        return
    left_pose, right_pose = current_ee_robot_base_poses(solver, left_q, right_q)
    started_at = time.perf_counter()
    result = solver.solve_world_poses(
        left_pose,
        right_pose,
        current_left_q=left_q,
        current_right_q=right_q,
    )
    elapsed_ms = (time.perf_counter() - started_at) * 1000.0
    left_err = float(result.get("left_info", {}).get("pos_err", float("nan")))
    right_err = float(result.get("right_info", {}).get("pos_err", float("nan")))
    print(
        "IK warmup complete: "
        f"time={elapsed_ms:.2f}ms "
        f"left_err={left_err * 1000.0:.1f}mm "
        f"right_err={right_err * 1000.0:.1f}mm"
    )


# ---------------------------------------------------------------------------
# Operator-facing diagnostics
# ---------------------------------------------------------------------------


def print_current_qpos(left_q: np.ndarray, right_q: np.ndarray) -> None:
    """시작 시점의 실제 로봇 joint feedback을 출력한다."""
    print("Current robot qpos feedback (rad):")
    print(f"    left ={np.round(left_q, 4).tolist()}")
    print(f"    right={np.round(right_q, 4).tolist()}")


def print_current_ee_robot_base_poses(left_pose: np.ndarray, right_pose: np.ndarray, *, prefix: str = "Current") -> None:
    """현재 EE pose를 robot base(root) 기준으로 출력한다."""
    print(f"{prefix} EE pose in robot base(root) frame [x,y,z,roll,pitch,yaw] (m, rad):")
    print(f"    left ={np.round(left_pose, 4).tolist()}")
    print(f"    right={np.round(right_pose, 4).tolist()}")


def move_home_on_start(
    left_robot: PiperRobotApplier,
    right_robot: PiperRobotApplier,
    settle_s: float,
    *,
    dry_run: bool,
) -> None:
    """ZMQ teleop loop 전에 왼팔, 오른팔 순서로 설정된 home pose로 이동시킨다."""
    left_home = left_robot.home_target()
    right_home = right_robot.home_target()
    print("Startup home target (rad):")
    print(f"    left ={np.round(left_home, 4).tolist()}")
    print(f"    right={np.round(right_home, 4).tolist()}")
    if dry_run:
        print("DRY RUN: startup home target not sent.")
        return

    enable_robots_if_needed(left_robot, right_robot)
    print("Moving left arm to startup home pose...")
    left_robot.apply_home()
    if settle_s > 0.0:
        time.sleep(settle_s)
    print("Moving right arm to startup home pose...")
    right_robot.apply_home()
    if settle_s > 0.0:
        time.sleep(settle_s)
    print("Startup home move command sent.")


def first_replay_ik_start_pose(
    source: TargetSource,
    solver: BimanualPiperIKSolver,
    left_seed: np.ndarray,
    right_seed: np.ndarray,
) -> tuple[int, np.ndarray, np.ndarray, dict] | None:
    """Replay trajectory의 첫 valid target pose를 IK로 풀어 시작 joint pose를 만든다."""
    if source.replay_records is None:
        return None
    for frame_index, record in enumerate(source.replay_records):
        meta = record.get("meta")
        if not isinstance(meta, dict):
            continue
        target_poses = target_robot_base_poses(
            solver,
            meta,
            DEFAULT_QUAT_ORDER,
            DEFAULT_EE_FRAME,
        )
        if target_poses is None:
            continue
        left_q, right_q, info = solve_pose_frame(solver, target_poses, left_seed, right_seed)
        return frame_index, np.asarray(left_q, dtype=float), np.asarray(right_q, dtype=float), info
    return None


def wait_until_joint_targets_reached(
    left_robot: PiperRobotApplier,
    right_robot: PiperRobotApplier,
    left_target: np.ndarray,
    right_target: np.ndarray,
    *,
    tolerance: float,
    timeout_s: float,
    poll_s: float = DEFAULT_PRESTART_POLL_S,
) -> tuple[np.ndarray, np.ndarray]:
    """양팔 feedback이 target joint pose 근처에 들어올 때까지 기다린다."""
    deadline = None if timeout_s <= 0.0 else time.monotonic() + timeout_s
    last_report_at = 0.0
    while True:
        left_q, right_q = read_feedback_q(left_robot, right_robot)
        left_err = np.asarray(left_target, dtype=float) - left_q
        right_err = np.asarray(right_target, dtype=float) - right_q
        max_err = float(max(np.max(np.abs(left_err)), np.max(np.abs(right_err))))
        if max_err <= tolerance:
            return left_q, right_q

        now = time.monotonic()
        if now - last_report_at >= 1.0:
            side, joint_index, joint_delta, joint_now, joint_target = max_joint_delta_detail(
                left_q,
                right_q,
                left_target,
                right_target,
            )
            print(
                "Replay prestart moving... "
                f"max_joint_delta={max_err:.3f} rad > {tolerance:.3f} rad "
                f"at {side}_j{joint_index} now={joint_now:.3f} "
                f"target={joint_target:.3f} delta={joint_delta:.3f}"
            )
            last_report_at = now

        if deadline is not None and now >= deadline:
            raise RuntimeError(
                "replay prestart timed out: "
                f"max_joint_delta={max_err:.3f} rad > {tolerance:.3f} rad"
            )
        time.sleep(poll_s)


def reset_replay_source_for_operator_start(source: TargetSource) -> None:
    """Prestart/Enter 이후 replay를 첫 frame부터 다시 시작하도록 clock을 초기화한다."""
    if source.replay_records is None:
        return
    source.replay_index = 0
    source.replay_dropped_total = 0
    source.replay_started_at = time.monotonic()
    source.record_started_at = time.monotonic()
    source.processed = 0
    source.source_frames_seen = 0
    source.last_seq = None


def prestart_replay_to_first_ik_pose(
    source: TargetSource,
    solver: BimanualPiperIKSolver,
    left_robot: PiperRobotApplier,
    right_robot: PiperRobotApplier,
    left_seed: np.ndarray,
    right_seed: np.ndarray,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Replay 시작 전에 첫 IK joint pose로 천천히 이동하고 Enter 후 replay를 시작한다."""
    if source.replay_records is None or args.no_prestart_replay or not DEFAULT_PRESTART_REPLAY:
        return left_seed, right_seed, False

    start_pose = first_replay_ik_start_pose(source, solver, left_seed, right_seed)
    if start_pose is None:
        print("Replay prestart: no valid target pose found; skipping prestart.")
        return left_seed, right_seed, False

    frame_index, left_start_q, right_start_q, info = start_pose
    left_info = info.get("left_info", {})
    right_info = info.get("right_info", {})
    print("Replay prestart: moving from current robot qpos to first IK start qpos.")
    print(f"    replay_frame={frame_index}")
    print(f"    left_q ={np.round(left_start_q, 4).tolist()}")
    print(f"    right_q={np.round(right_start_q, 4).tolist()}")
    print(
        "    IK returned pos_err(L/R)="
        f"({float(left_info.get('pos_err', float('nan'))) * 1000.0:.1f}mm, "
        f"{float(right_info.get('pos_err', float('nan'))) * 1000.0:.1f}mm) "
        f"success(L/R)=({left_info.get('success')}, {right_info.get('success')})"
    )

    if args.dry_run:
        print("DRY RUN: replay prestart target not sent. Press Enter to start dry-run replay...")
        input()
        reset_replay_source_for_operator_start(source)
        return left_start_q, right_start_q, True

    enable_robots_if_needed(left_robot, right_robot)
    left_robot.apply(left_start_q)
    right_robot.apply(right_start_q)
    left_q_after, right_q_after = wait_until_joint_targets_reached(
        left_robot,
        right_robot,
        left_start_q,
        right_start_q,
        tolerance=args.prestart_tolerance,
        timeout_s=args.prestart_timeout_s,
    )
    print("Replay prestart reached IK start qpos.")
    print_current_qpos(left_q_after, right_q_after)
    input("Press Enter to start replay trajectory from frame 0... ")
    reset_replay_source_for_operator_start(source)
    return left_q_after, right_q_after, True


# ---------------------------------------------------------------------------
# Replay loading and CLI validation
# ---------------------------------------------------------------------------


def validate_args(args: argparse.Namespace) -> int:
    """CLI argument를 검증한다."""
    if args.zmq_test and args.ik_test:
        print("--zmq-test and --ik-test are mutually exclusive", file=sys.stderr)
        return 2
    if args.timeout_ms <= 0:
        print("--timeout-ms must be > 0", file=sys.stderr)
        return 2
    if args.home_start_settle_s < 0:
        print("--home-start-settle-s must be >= 0", file=sys.stderr)
        return 2
    if args.home_shutdown_settle_s < 0:
        print("--home-shutdown-settle-s must be >= 0", file=sys.stderr)
        return 2
    if args.home_on_shutdown and args.disable_pose_on_shutdown:
        print("--home-on-shutdown and --disable-pose-on-shutdown are mutually exclusive", file=sys.stderr)
        return 2
    if DEFAULT_PRINT_EVERY <= 0:
        print("DEFAULT_PRINT_EVERY must be > 0", file=sys.stderr)
        return 2
    if not 0.0 <= DEFAULT_SQUEEZE_THRESHOLD <= 1.0:
        print("DEFAULT_SQUEEZE_THRESHOLD must be between 0 and 1", file=sys.stderr)
        return 2
    if DEFAULT_START_MAX_EE_POS_DELTA <= 0:
        print("DEFAULT_START_MAX_EE_POS_DELTA must be > 0", file=sys.stderr)
        return 2
    if DEFAULT_MAX_LIVE_JOINT_DELTA <= 0:
        print("DEFAULT_MAX_LIVE_JOINT_DELTA must be > 0", file=sys.stderr)
        return 2
    if DEFAULT_STREAM_HZ <= 0:
        print("DEFAULT_STREAM_HZ must be > 0", file=sys.stderr)
        return 2
    if DEFAULT_STREAM_VEL is not None and DEFAULT_STREAM_VEL <= 0:
        print("DEFAULT_STREAM_VEL must be > 0", file=sys.stderr)
        return 2
    if DEFAULT_QUAT_ORDER not in ("xyzw", "wxyz"):
        print("DEFAULT_QUAT_ORDER must be 'xyzw' or 'wxyz'", file=sys.stderr)
        return 2
    if args.replay_trajectory is not None and not args.replay_trajectory.exists():
        print(f"--replay-trajectory not found: {args.replay_trajectory}", file=sys.stderr)
        return 2
    if args.replay_rate < 0:
        print("--replay-rate must be >= 0", file=sys.stderr)
        return 2
    if args.prestart_tolerance <= 0:
        print("--prestart-tolerance must be > 0", file=sys.stderr)
        return 2
    if args.prestart_timeout_s < 0:
        print("--prestart-timeout-s must be >= 0", file=sys.stderr)
        return 2
    return 0


def initial_ik_test_seeds(solver: BimanualPiperIKSolver) -> tuple[np.ndarray, np.ndarray]:
    """IK-only test에서 robot feedback 대신 쓸 deterministic seed를 만든다."""
    left_q = np.asarray(ARMS["left"].home, dtype=float)
    right_q = np.asarray(ARMS["right"].home, dtype=float)
    if hasattr(solver.left, "reset"):
        solver.left.reset(left_q)
    if hasattr(solver.right, "reset"):
        solver.right.reset(right_q)
    return left_q, right_q


# ---------------------------------------------------------------------------
# Diagnostic entrypoints
# ---------------------------------------------------------------------------


def make_target_source(args: argparse.Namespace, solver=None, *, label: str = "target_source") -> TargetSource:
    """Create the configured live/replay target source."""
    return TargetSource(
        host=args.host,
        port=args.port,
        timeout_ms=args.timeout_ms,
        replay_trajectory=args.replay_trajectory,
        replay_rate=args.replay_rate,
        solver=solver,
        quat_order=DEFAULT_QUAT_ORDER,
        default_ee_frame=DEFAULT_EE_FRAME,
        squeeze_threshold=DEFAULT_SQUEEZE_THRESHOLD,
        allow_analog_squeeze=ALLOW_ANALOG_SQUEEZE,
        require_squeeze=REQUIRE_SQUEEZE and not args.no_require_squeeze,
        record_trajectory=args.record_trajectory,
        label=label,
    )


def run_zmq_test(args: argparse.Namespace) -> int:
    """Measure only ZMQ/replay receive, JSON parse, and meta shape rate."""
    source = make_target_source(args, label="zmq_test")
    source.start()
    print("ZMQ TEST: no IK solver, no robot connection, no apply.")
    started_at = time.perf_counter()
    last_report_at = started_at
    processed = 0
    source_frames = 0
    valid_pose_frames = 0
    json_ms: list[float] = []
    interval_processed = 0
    interval_source = 0
    seq_gaps: list[int] = []

    try:
        while True:
            try:
                frame = source.next_frame()
            except StopIteration:
                print(f"[zmq-test replay] completed {len(source.replay_records or [])} frames")
                break
            if frame is None:
                continue
            processed += 1
            source_frames += frame.source_frames
            interval_processed += 1
            interval_source += frame.source_frames
            if "json" in frame.stage_ms:
                json_ms.append(frame.stage_ms["json"])

            if frame.seq_gap is not None:
                seq_gaps.append(frame.seq_gap)
            if frame.valid_pose:
                valid_pose_frames += 1

            now = time.perf_counter()
            if now - last_report_at >= 1.0:
                dt = now - last_report_at
                print(
                    f"[zmq-test] processed_hz={interval_processed / dt:.2f}Hz "
                    f"source_hz={interval_source / dt:.2f}Hz "
                    f"processed={processed} source_frames={source_frames} "
                    f"valid_pose={valid_pose_frames} replay_dropped={source.replay_dropped_total}"
                )
                interval_processed = 0
                interval_source = 0
                last_report_at = now
    except KeyboardInterrupt:
        print("\n[zmq-test] stopped")
    finally:
        elapsed = max(time.perf_counter() - started_at, 1e-9)
        print("ZMQ test summary:")
        print(f"    elapsed={elapsed:.2f}s")
        print(f"    processed={processed} processed_hz={processed / elapsed:.2f}Hz")
        print(f"    source_frames={source_frames} source_hz={source_frames / elapsed:.2f}Hz")
        print(f"    valid_pose_frames={valid_pose_frames}")
        print(f"    replay_dropped={source.replay_dropped_total}")
        if json_ms:
            arr = np.asarray(json_ms, dtype=float)
            print(
                "    json_parse: "
                f"avg={float(np.mean(arr)):.3f}ms "
                f"p95={float(np.percentile(arr, 95)):.3f}ms "
                f"max={float(np.max(arr)):.3f}ms"
            )
        if seq_gaps:
            arr = np.asarray(seq_gaps, dtype=float)
            print(
                "    seq_gap: "
                f"avg={float(np.mean(arr)):.2f} "
                f"p95={float(np.percentile(arr, 95)):.2f} "
                f"max={int(np.max(arr))}"
            )
        source.save_recording()
        source.close()
    return 0


def run_ik_test(
    args: argparse.Namespace,
    solver: BimanualPiperIKSolver,
) -> int:
    """Measure ZMQ/replay receive plus IK solve only, without robot connection/apply."""
    source = make_target_source(args, solver, label="ik_test")
    source.start()

    left_seed, right_seed = initial_ik_test_seeds(solver)
    print("IK TEST: ZMQ/replay + IK only. No robot connection, no feedback read, no apply.")
    print(f"IK backend: {args.ik_backend}")
    print(f"Loaded IK URDF: {args.urdf}")
    print("Initial IK seed from config.py home (rad):")
    print(f"    left ={np.round(left_seed, 4).tolist()}")
    print(f"    right={np.round(right_seed, 4).tolist()}")
    if args.ik_test_ignore_recorded_seed:
        print("IK test seed mode: ignoring recorded feedback q; using previous IK result seed.")
    if args.ik_test_ignore_gates:
        print("IK test gates: disabled; every valid target pose frame is solved and plotted.")
    else:
        print("IK test gates: enabled; only squeeze/start-gated frames are solved and plotted.")
    warmup_ik_solver_if_needed(solver, left_seed, right_seed)

    started_at = time.perf_counter()
    last_report_at = started_at
    processed = 0
    source_frames = 0
    solved = 0
    valid_pose_frames = 0
    recorded_seed_frames = 0
    skipped_squeeze_frames = 0
    skipped_start_frames = 0
    teleop_active = False
    interval_processed = 0
    interval_source = 0
    interval_solved = 0
    interval_ik_ms: list[float] = []
    interval_left_err_m: list[float] = []
    interval_right_err_m: list[float] = []
    json_ms: list[float] = []
    ik_timing_samples: list[dict[str, float]] = []
    left_err_m: list[float] = []
    right_err_m: list[float] = []
    seq_gaps: list[int] = []
    counters = {
        "left_success_false": 0,
        "left_valid_false": 0,
        "left_pos_err": 0,
        "left_limit": 0,
        "right_success_false": 0,
        "right_valid_false": 0,
        "right_pos_err": 0,
        "right_limit": 0,
    }
    ee_plot_samples: list[dict[str, object]] = []
    ee_plot_path = (
        output_path_for(args.ee_plot_path, PLOT_OUTPUT_DIR, ".png")
        if args.ee_plot_path is not None
        else default_ee_plot_path()
    )

    try:
        while True:
            try:
                frame = source.next_frame()
            except StopIteration:
                print(f"[ik-test replay] completed {len(source.replay_records or [])} frames")
                break
            if frame is None:
                continue
            meta = frame.meta
            if "json" in frame.stage_ms:
                json_ms.append(frame.stage_ms["json"])
            processed += 1
            source_frames += frame.source_frames
            interval_processed += 1
            interval_source += frame.source_frames

            if frame.seq_gap is not None:
                seq_gaps.append(frame.seq_gap)

            target_poses = frame.target_poses
            if target_poses is None:
                now = time.perf_counter()
                if now - last_report_at >= 1.0:
                    dt = now - last_report_at
                    print(
                        f"[ik-test] processed_hz={interval_processed / dt:.2f}Hz "
                        f"source_hz={interval_source / dt:.2f}Hz "
                        f"ik_hz={interval_solved / dt:.2f}Hz "
                        f"processed={processed} solved={solved} valid_pose={valid_pose_frames}"
                    )
                    interval_processed = 0
                    interval_source = 0
                    interval_solved = 0
                    interval_ik_ms.clear()
                    interval_left_err_m.clear()
                    interval_right_err_m.clear()
                    last_report_at = now
                continue
            valid_pose_frames += 1

            left_seed_for_solve = left_seed
            right_seed_for_solve = right_seed
            if frame.replay_record is not None and not args.ik_test_ignore_recorded_seed:
                recorded_seed = feedback_q_from_replay_record(frame.replay_record)
                if recorded_seed is not None:
                    left_seed_for_solve, right_seed_for_solve = recorded_seed
                    recorded_seed_frames += 1
            left_target_pos = target_poses[0][:3]
            right_target_pos = target_poses[1][:3]

            if not args.ik_test_ignore_gates and not frame.squeezes_ok:
                teleop_active = False
                skipped_squeeze_frames += 1
                continue

            left_current_ee_pos, right_current_ee_pos = current_ee_positions(
                solver,
                left_seed_for_solve,
                right_seed_for_solve,
            )
            close_enough, _max_ee_delta_m = ee_targets_close(
                left_current_ee_pos,
                right_current_ee_pos,
                left_target_pos,
                right_target_pos,
                DEFAULT_START_MAX_EE_POS_DELTA,
            )
            if not args.ik_test_ignore_gates and not close_enough and not teleop_active:
                skipped_start_frames += 1
                continue
            teleop_active = True

            ik_started_at = time.perf_counter()
            left_q, right_q, info = solve_pose_frame(
                solver,
                target_poses,
                left_seed_for_solve,
                right_seed_for_solve,
            )
            ik_elapsed_ms = (time.perf_counter() - ik_started_at) * 1000.0
            solved += 1
            interval_solved += 1
            interval_ik_ms.append(ik_elapsed_ms)
            append_ik_timing_sample(ik_timing_samples, ik_elapsed_ms, info)
            source.attach_ik_result(frame, left_q, right_q, ik_time_ms=ik_elapsed_ms)

            left_seed = np.asarray(left_q, dtype=float)
            right_seed = np.asarray(right_q, dtype=float)
            left_ik_fk = np.asarray(solver.left.kin.pose(left_seed)[:3], dtype=float)
            right_ik_fk = np.asarray(solver.right.kin.pose(right_seed)[:3], dtype=float)
            left_err = float(np.linalg.norm(left_ik_fk - left_target_pos))
            right_err = float(np.linalg.norm(right_ik_fk - right_target_pos))
            left_err_m.append(left_err)
            right_err_m.append(right_err)
            interval_left_err_m.append(left_err)
            interval_right_err_m.append(right_err)

            left_info = info.get("left_info", {})
            right_info = info.get("right_info", {})
            count_ik_side_issue(left_info, counters, "left")
            count_ik_side_issue(right_info, counters, "right")
            if ik_elapsed_ms > DEFAULT_SLOW_IK_WARN_MS:
                DebugLog.slow_ik(processed, ik_elapsed_ms, info)
            if DebugLog.ik_has_issue(info) and (processed == 1 or processed % DEFAULT_PRINT_EVERY == 0):
                DebugLog.ik_issues(processed, info)

            if not args.no_ee_plot:
                append_ee_plot_sample(
                    ee_plot_samples,
                    frame.source_index,
                    meta,
                    solver,
                    left_target_pos,
                    right_target_pos,
                    left_seed,
                    right_seed,
                    left_ik_fk,
                    right_ik_fk,
                )

            now = time.perf_counter()
            if now - last_report_at >= 1.0:
                dt = now - last_report_at
                ik_arr = np.asarray(interval_ik_ms, dtype=float)
                if ik_arr.size:
                    ik_text = (
                        f"ik_avg={float(np.mean(ik_arr)):.2f}ms "
                        f"ik_p95={float(np.percentile(ik_arr, 95)):.2f}ms"
                    )
                else:
                    ik_text = "ik_avg=n/a ik_p95=n/a"
                print(
                    f"[ik-test] processed_hz={interval_processed / dt:.2f}Hz "
                    f"source_hz={interval_source / dt:.2f}Hz "
                    f"ik_hz={interval_solved / dt:.2f}Hz "
                    f"{ik_text} "
                    f"err_left={DebugLog.error_summary_mm(interval_left_err_m)} "
                    f"err_right={DebugLog.error_summary_mm(interval_right_err_m)} "
                    f"processed={processed} solved={solved}"
                )
                interval_processed = 0
                interval_source = 0
                interval_solved = 0
                interval_ik_ms.clear()
                interval_left_err_m.clear()
                interval_right_err_m.clear()
                last_report_at = now
    except KeyboardInterrupt:
        print("\n[ik-test] stopped")
    finally:
        elapsed = max(time.perf_counter() - started_at, 1e-9)
        print("IK test summary:")
        print(f"    elapsed={elapsed:.2f}s")
        print(f"    processed={processed} processed_hz={processed / elapsed:.2f}Hz")
        print(f"    source_frames={source_frames} source_hz={source_frames / elapsed:.2f}Hz")
        print(f"    valid_pose_frames={valid_pose_frames}")
        print(f"    solved={solved} ik_hz={solved / elapsed:.2f}Hz")
        print(
            "    teleop_gate_skipped: "
            f"squeeze={skipped_squeeze_frames} "
            f"start={skipped_start_frames}"
        )
        if recorded_seed_frames:
            print(f"    seed_source=recorded_feedback_q frames={recorded_seed_frames}/{solved}")
        elif args.ik_test_ignore_recorded_seed:
            print("    seed_source=previous_ik_result (recorded feedback q intentionally ignored)")
        else:
            print("    seed_source=previous_ik_result")
            print("    note: no robot feedback q was available; error/valid counts are synthetic warm-start diagnostics")
        print(f"    replay_dropped={source.replay_dropped_total}")
        print(f"    left_error: {DebugLog.error_summary_mm(left_err_m)}")
        print(f"    right_error: {DebugLog.error_summary_mm(right_err_m)}")
        print(
            "    left issues: "
            f"success_false={counters['left_success_false']} "
            f"valid_false={counters['left_valid_false']} "
            f"pos_err={counters['left_pos_err']} "
            f"limit={counters['left_limit']}"
        )
        print(
            "    right issues: "
            f"success_false={counters['right_success_false']} "
            f"valid_false={counters['right_valid_false']} "
            f"pos_err={counters['right_pos_err']} "
            f"limit={counters['right_limit']}"
        )
        if json_ms:
            arr = np.asarray(json_ms, dtype=float)
            print(
                "    json_parse: "
                f"avg={float(np.mean(arr)):.3f}ms "
                f"p95={float(np.percentile(arr, 95)):.3f}ms "
                f"max={float(np.max(arr)):.3f}ms"
            )
        if seq_gaps:
            arr = np.asarray(seq_gaps, dtype=float)
            print(
                "    seq_gap: "
                f"avg={float(np.mean(arr)):.2f} "
                f"p95={float(np.percentile(arr, 95)):.2f} "
                f"max={int(np.max(arr))}"
            )
        DebugLog.ik_timing_summary(ik_timing_samples)
        if not args.no_ee_plot:
            save_ee_plot(ee_plot_samples, ee_plot_path, solver)
        source.save_recording()
        source.close()
    return 0


def main() -> int:
    """ZMQ receiver, IK solver, 실제 로봇 적용 루프를 실행한다."""
    args = parse_args()
    arg_error = validate_args(args)
    if arg_error:
        return arg_error

    if args.zmq_test:
        return run_zmq_test(args)

    solver = make_ik_solver(args.ik_backend, args.urdf)
    if args.ik_test:
        return run_ik_test(args, solver)

    source = make_target_source(args, solver, label="teleop_runner")
    try:
        source.start()
    except ImportError:
        print("pyzmq is not installed. Install it with: python -m pip install pyzmq", file=sys.stderr)
        return 1

    left_robot = make_robot(
        "left",
        home_on_shutdown=args.home_on_shutdown,
        disable_pose_on_shutdown=args.disable_pose_on_shutdown,
        home_shutdown_settle_s=args.home_shutdown_settle_s,
    )
    right_robot = make_robot(
        "right",
        home_on_shutdown=args.home_on_shutdown,
        disable_pose_on_shutdown=args.disable_pose_on_shutdown,
        home_shutdown_settle_s=args.home_shutdown_settle_s,
    )

    print(f"IK backend: {args.ik_backend}")
    print(f"Loaded IK URDF: {args.urdf}")
    print("Robot q order: left/right joint1..6 from pyAgxArm feedback")
    if source.require_squeeze:
        print("Squeeze gate: enabled; teleop applies only while both hand triggers are pressed.")
    else:
        print("Squeeze gate: disabled")
    print(f"Start gate: current EE must be within {DEFAULT_START_MAX_EE_POS_DELTA:.3f} m of target EE.")
    print(f"Live gate: every current feedback q must stay within {DEFAULT_MAX_LIVE_JOINT_DELTA:.3f} rad of IK target.")
    if args.home_on_start:
        print(
            "Startup home: enabled; before ZMQ teleop, arms will move to "
            f"config.py home left-first and wait {args.home_start_settle_s:.2f}s per arm."
        )
    if args.home_on_shutdown:
        print(
            "Shutdown home: enabled; before disable, both arms will move to "
            f"config.py home and wait {args.home_shutdown_settle_s:.2f}s."
        )
    if args.disable_pose_on_shutdown:
        print(
            "Shutdown disable pose: enabled; before disable, both arms will move to "
            f"config.py disable_pose and wait {args.home_shutdown_settle_s:.2f}s."
        )
    if source.is_replay and not args.no_prestart_replay:
        print(
            "Replay prestart: enabled; robot will move slowly to the first IK start qpos, "
            "then wait for Enter before replay frame 0."
        )
    if args.dry_run:
        print("DRY RUN: robot feedback is read, but enable/apply/hold commands are never sent.")

    teleop_active = False
    enable_confirmed = False
    next_enable_retry_at = 0.0
    ee_plot_samples: list[dict[str, object]] = []
    ee_plot_path = (
        output_path_for(args.ee_plot_path, PLOT_OUTPUT_DIR, ".png")
        if args.ee_plot_path is not None
        else default_ee_plot_path()
    )
    if not args.no_ee_plot:
        print(f"EE plot: enabled; will save to {ee_plot_path}")
        if DEFAULT_PLOT_SINGULARITY:
            print("EE plot: singularity metric enabled (computed after realtime loop).")
    ik_timing_samples: list[dict[str, float]] = []
    runtime_diagnostics = RuntimeDiagnostics()
    if args.record_trajectory is not None:
        print(f"Trajectory record: enabled; will save processed ZMQ frames to {source.record_trajectory}")
    try:
        print("Connecting robot arms for feedback only...")
        left_q_start = left_robot.connect()
        right_q_start = right_robot.connect()
        if args.home_on_start:
            print("Connected. Torque is still OFF until startup home move enables the arms.")
        else:
            print("Connected. Torque is still OFF until start gates pass and enable() is called.")
        print_current_qpos(left_q_start, right_q_start)
        left_ee_start, right_ee_start = current_ee_robot_base_poses(solver, left_q_start, right_q_start)
        print_current_ee_robot_base_poses(left_ee_start, right_ee_start, prefix="Initial")
        warmup_left_q = left_q_start
        warmup_right_q = right_q_start
        if args.home_on_start:
            move_home_on_start(
                left_robot,
                right_robot,
                args.home_start_settle_s,
                dry_run=args.dry_run,
            )
            if not args.dry_run:
                left_q_after_home, right_q_after_home = read_feedback_q(left_robot, right_robot)
                print_current_qpos(left_q_after_home, right_q_after_home)
                left_ee_after_home, right_ee_after_home = current_ee_robot_base_poses(
                    solver,
                    left_q_after_home,
                    right_q_after_home,
                )
                print_current_ee_robot_base_poses(left_ee_after_home, right_ee_after_home, prefix="After startup home")
                warmup_left_q = left_q_after_home
                warmup_right_q = right_q_after_home
        warmup_ik_solver_if_needed(solver, warmup_left_q, warmup_right_q)
        warmup_left_q, warmup_right_q, did_prestart = prestart_replay_to_first_ik_pose(
            source,
            solver,
            left_robot,
            right_robot,
            warmup_left_q,
            warmup_right_q,
            args,
        )
        if did_prestart:
            enable_confirmed = True
        runtime_diagnostics = RuntimeDiagnostics()

        while True:
            frame_start = time.perf_counter()
            try:
                frame = source.next_frame()
            except StopIteration:
                print(f"[replay] completed {len(source.replay_records or [])} frames")
                break
            except ValueError as exc:
                print(f"[source] skipped frame: {exc}", file=sys.stderr)
                continue
            if frame is None:
                continue
            received = frame.received
            stage_ms: dict[str, float] = dict(frame.stage_ms)
            did_ik = False
            did_apply = False
            try:
                stage_start = time.perf_counter()
                left_q_now, right_q_now = read_feedback_q(left_robot, right_robot)
                stage_ms["feedback"] = (time.perf_counter() - stage_start) * 1000.0
                source.attach_feedback(frame, left_q_now, right_q_now)
                if not frame.squeezes_ok:
                    if teleop_active:
                        if not args.dry_run:
                            stage_start = time.perf_counter()
                            hold_current_feedback(left_robot, right_robot)
                            stage_ms["hold_release"] = (time.perf_counter() - stage_start) * 1000.0
                        teleop_active = False
                        if args.dry_run:
                            print(f"[{received}] squeeze released; dry-run teleop paused")
                        else:
                            print(f"[{received}] squeeze released; teleop paused and current feedback q held")
                    if received == 1 or received % DEFAULT_PRINT_EVERY == 0:
                        print(f"[{received}] waiting for both squeezes; robot target not updated")
                    continue

                target_poses = frame.target_poses
                if target_poses is None:
                    if received == 1 or received % DEFAULT_PRINT_EVERY == 0:
                        print(f"[{received}] waiting for target EE position before teleop")
                    continue
                left_target_pos = frame.left_target_pos
                right_target_pos = frame.right_target_pos
                stage_start = time.perf_counter()
                left_ee_pos, right_ee_pos = current_ee_positions(solver, left_q_now, right_q_now)
                stage_ms["fk_delta"] = (time.perf_counter() - stage_start) * 1000.0

                stage_start = time.perf_counter()
                close_enough, max_ee_delta_m = ee_targets_close(
                    left_ee_pos,
                    right_ee_pos,
                    left_target_pos,
                    right_target_pos,
                    DEFAULT_START_MAX_EE_POS_DELTA,
                )
                stage_ms["start_gate"] = (time.perf_counter() - stage_start) * 1000.0
                if not close_enough and not teleop_active and not args.dry_run:
                    if received == 1 or received % DEFAULT_PRINT_EVERY == 0:
                        stage_start = time.perf_counter()
                        print(
                            f"[{received}] waiting for close EE start; "
                            f"max_ee_pos_delta={max_ee_delta_m:.3f} m "
                            f"> {DEFAULT_START_MAX_EE_POS_DELTA:.3f} m; "
                            "IK/live joint delta skipped"
                        )
                        stage_ms["status_log"] = stage_ms.get("status_log", 0.0) + (
                            time.perf_counter() - stage_start
                        ) * 1000.0
                    continue
                if args.dry_run and not close_enough and not teleop_active:
                    if received == 1 or received % DEFAULT_PRINT_EVERY == 0:
                        stage_start = time.perf_counter()
                        print(
                            f"[{received}] dry-run bypassing close EE start; "
                            f"max_ee_pos_delta={max_ee_delta_m:.3f} m "
                            f"> {DEFAULT_START_MAX_EE_POS_DELTA:.3f} m"
                        )
                        stage_ms["status_log"] = stage_ms.get("status_log", 0.0) + (
                            time.perf_counter() - stage_start
                        ) * 1000.0
                if not close_enough and teleop_active:
                    if received % DEFAULT_PRINT_EVERY == 0:
                        stage_start = time.perf_counter()
                        print(
                            f"[{received}] active EE lag; continuing toward target. "
                            f"max_ee_pos_delta={max_ee_delta_m:.3f} m "
                            f"> {DEFAULT_START_MAX_EE_POS_DELTA:.3f} m"
                        )
                        stage_ms["status_log"] = stage_ms.get("status_log", 0.0) + (
                            time.perf_counter() - stage_start
                        ) * 1000.0

                stage_start = time.perf_counter()
                left_q_target, right_q_target, info = solve_pose_frame(
                    solver,
                    target_poses,
                    left_q_now,
                    right_q_now,
                )
                ik_elapsed_ms = (time.perf_counter() - stage_start) * 1000.0
                stage_ms["ik"] = ik_elapsed_ms
                did_ik = True
                append_ik_timing_sample(ik_timing_samples, ik_elapsed_ms, info)

                stage_start = time.perf_counter()
                live_ok, max_joint_delta = joint_targets_close(
                    left_q_now,
                    right_q_now,
                    left_q_target,
                    right_q_target,
                    DEFAULT_MAX_LIVE_JOINT_DELTA,
                )
                stage_ms["joint_delta"] = (time.perf_counter() - stage_start) * 1000.0
                left_q_apply = left_q_target
                right_q_apply = right_q_target
                if not live_ok:
                    left_q_apply, right_q_apply = rate_limit_joint_targets(
                        left_q_now,
                        right_q_now,
                        left_q_target,
                        right_q_target,
                        DEFAULT_MAX_LIVE_JOINT_DELTA,
                    )
                    side, joint_index, joint_delta, joint_now, joint_target = max_joint_delta_detail(
                        left_q_now,
                        right_q_now,
                        left_q_target,
                        right_q_target,
                    )
                    joint_threshold = float(DEFAULT_MAX_LIVE_JOINT_DELTA)
                    left_info = info.get("left_info", {})
                    right_info = info.get("right_info", {})
                    stage_start = time.perf_counter()
                    print(
                        f"[{received}] live joint delta rate-limited; applying bounded step. "
                        f"max_joint_delta={max_joint_delta:.3f} rad "
                        f"> {joint_threshold:.3f} rad "
                        f"at {side}_j{joint_index} "
                        f"now={joint_now:.3f} target={joint_target:.3f} delta={joint_delta:.3f} "
                        f"left_success={left_info.get('success')} right_success={right_info.get('success')} "
                        f"left_reason={left_info.get('success_reason')} right_reason={right_info.get('success_reason')} "
                        f"ik_time={ik_elapsed_ms:.2f}ms"
                    )
                    stage_ms["status_log"] = stage_ms.get("status_log", 0.0) + (
                        time.perf_counter() - stage_start
                    ) * 1000.0
                source.attach_ik_result(
                    frame,
                    left_q_target,
                    right_q_target,
                    left_q_apply=left_q_apply,
                    right_q_apply=right_q_apply,
                    ik_time_ms=ik_elapsed_ms,
                )

                if not teleop_active:
                    if args.dry_run:
                        teleop_active = True
                        stage_start = time.perf_counter()
                        print(f"[{received}] dry-run reached teleop start; max_ee_pos_delta={max_ee_delta_m:.3f} m")
                        stage_ms["status_log"] = stage_ms.get("status_log", 0.0) + (
                            time.perf_counter() - stage_start
                        ) * 1000.0
                    elif not enable_confirmed:
                        stage_start = time.perf_counter()
                        confirm_enable_once()
                        stage_ms["confirm"] = (time.perf_counter() - stage_start) * 1000.0
                        enable_confirmed = True
                        now = time.monotonic()
                        if now < next_enable_retry_at:
                            wait_s = next_enable_retry_at - now
                            print(f"[{received}] enable retry cooling down ({wait_s:.2f}s); target skipped")
                            continue
                        stage_start = time.perf_counter()
                        try:
                            enable_robots_if_needed(left_robot, right_robot)
                        except RuntimeError:
                            next_enable_retry_at = time.monotonic() + DEFAULT_ENABLE_RETRY_COOLDOWN_S
                            raise
                        stage_ms["enable"] = (time.perf_counter() - stage_start) * 1000.0
                        teleop_active = True
                        stage_start = time.perf_counter()
                        print(f"[{received}] teleop started; max_ee_pos_delta={max_ee_delta_m:.3f} m")
                        stage_ms["status_log"] = stage_ms.get("status_log", 0.0) + (
                            time.perf_counter() - stage_start
                        ) * 1000.0
                    else:
                        now = time.monotonic()
                        if now < next_enable_retry_at:
                            wait_s = next_enable_retry_at - now
                            print(f"[{received}] enable retry cooling down ({wait_s:.2f}s); target skipped")
                            continue
                        stage_start = time.perf_counter()
                        try:
                            enable_robots_if_needed(left_robot, right_robot)
                        except RuntimeError:
                            next_enable_retry_at = time.monotonic() + DEFAULT_ENABLE_RETRY_COOLDOWN_S
                            raise
                        stage_ms["enable"] = (time.perf_counter() - stage_start) * 1000.0
                        teleop_active = True
                        stage_start = time.perf_counter()
                        print(f"[{received}] teleop started; max_ee_pos_delta={max_ee_delta_m:.3f} m")
                        stage_ms["status_log"] = stage_ms.get("status_log", 0.0) + (
                            time.perf_counter() - stage_start
                        ) * 1000.0

                if not args.no_ee_plot:
                    stage_start = time.perf_counter()
                    append_ee_plot_sample(
                        ee_plot_samples,
                        frame.source_index,
                        frame.meta,
                        solver,
                        left_target_pos,
                        right_target_pos,
                        left_q_target,
                        right_q_target,
                        left_ee_pos,
                        right_ee_pos,
                    )
                    stage_ms["ee_plot_sample"] = (time.perf_counter() - stage_start) * 1000.0

                stage_start = time.perf_counter()
                if args.dry_run:
                    if received == 1 or received % DEFAULT_PRINT_EVERY == 0:
                        print(f"[{received}] dry-run reached joint apply stage; target not sent")
                else:
                    left_robot.apply(left_q_apply)
                    right_robot.apply(right_q_apply)
                    did_apply = True
                stage_ms["apply"] = (time.perf_counter() - stage_start) * 1000.0
                slow_ik = ik_elapsed_ms > DEFAULT_SLOW_IK_WARN_MS
                has_ik_issue = DebugLog.ik_has_issue(info)
                if slow_ik or has_ik_issue:
                    stage_start = time.perf_counter()
                    if slow_ik:
                        DebugLog.slow_ik(received, ik_elapsed_ms, info)
                    if has_ik_issue:
                        DebugLog.ik_issues(received, info)
                    stage_ms["status_log"] = stage_ms.get("status_log", 0.0) + (
                        time.perf_counter() - stage_start
                    ) * 1000.0
            except (ValueError, RuntimeError) as exc:
                print(f"[{received}] skipped frame: {exc}", file=sys.stderr)
            finally:
                runtime_diagnostics.record_frame(
                    stage_ms,
                    (time.perf_counter() - frame_start) * 1000.0,
                    source_frames=frame.source_frames,
                    seq_gap=frame.seq_gap,
                    did_ik=did_ik,
                    did_apply=did_apply,
                    replay_dropped=frame.replay_dropped,
                )
    except KeyboardInterrupt:
        print("\n[teleop_runner] stopped")
    finally:
        runtime_diagnostics.print_summary(left_robot, right_robot)
        DebugLog.ik_timing_summary(ik_timing_samples)
        if not args.no_ee_plot:
            save_ee_plot(ee_plot_samples, ee_plot_path, solver)
        source.save_recording()
        left_robot.shutdown()
        right_robot.shutdown()
        source.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
