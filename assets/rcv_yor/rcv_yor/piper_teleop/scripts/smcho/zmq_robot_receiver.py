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
    BimanualPiperIKSolver as PinocchioBimanualPiperIKSolver,
    DEFAULT_URDF_PATH,
    IKSolverConfig as PinocchioIKSolverConfig,
    _quat_to_rot,
)
from rcv_yor.piper_teleop.config import ARMS  # noqa: E402
from rcv_yor.piper_teleop.scripts.smcho.robot_apply import (  # noqa: E402
    PiperRobotApplier,
    RobotApplyConfig,
)


DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 5557
DEFAULT_IK_BACKEND = "pinocchio"
DEFAULT_RECEIVE_TIMEOUT_MS = 5
DEFAULT_PRINT_EVERY = 30
DEFAULT_SLOW_IK_WARN_MS = 50.0
DEFAULT_ENABLE_RETRY_COOLDOWN_S = 2.0
DEFAULT_HOME_START_SETTLE_S = 3.0
DEFAULT_HOME_SHUTDOWN_SETTLE_S = 3.0
DEFAULT_SQUEEZE_THRESHOLD = 0.8
ALLOW_ANALOG_SQUEEZE = False
DEFAULT_START_MAX_EE_POS_DELTA = 0.15
DEFAULT_MAX_LIVE_JOINT_DELTA = 0.50
DEFAULT_STREAM_HZ = 40.0
DEFAULT_STREAM_VEL = 1.2
DEFAULT_EE_FRAME = "robot_base"
DEFAULT_QUAT_ORDER = "xyzw"
DEFAULT_EE_PLOT_PREFIX = "ee_tracking"
DEFAULT_REPLAY_DROP_STALE_FRAMES = True
DEFAULT_PLOT_SINGULARITY = True
DEFAULT_SINGULARITY_FD_EPS = 1e-4
REQUIRE_SQUEEZE = True
USE_GRAVITY = True
CONFIRM_BEFORE_ENABLE = False
HOME_ON_SHUTDOWN = False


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
    return parser.parse_args()


# ---------------------------------------------------------------------------
# ZMQ pose parsing, frame conversion, and IK dispatch
# ---------------------------------------------------------------------------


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


def squeeze_pressed(meta: dict, side: str, threshold: float, *, allow_analog: bool = False) -> bool:
    """ZMQ buttons에서 side hand trigger(squeeze)가 눌렸는지 읽는다."""
    buttons = meta.get("buttons")
    if not isinstance(buttons, dict):
        return False
    side_buttons = buttons.get(side)
    if not isinstance(side_buttons, dict):
        return False
    pressed = side_buttons.get("hand_trigger_pressed")
    if isinstance(pressed, bool):
        return pressed
    if not allow_analog:
        return False
    value = side_buttons.get("hand_trigger")
    if isinstance(value, (int, float)):
        return float(value) >= threshold
    return False


def both_squeezes_pressed(meta: dict, threshold: float, *, allow_analog: bool = False) -> bool:
    """left/right squeeze가 둘 다 눌렸을 때만 True."""
    return squeeze_pressed(meta, "left", threshold, allow_analog=allow_analog) and squeeze_pressed(
        meta,
        "right",
        threshold,
        allow_analog=allow_analog,
    )


def pose_to_root_6d(solver, pos: np.ndarray, quat: np.ndarray, quat_order: str) -> np.ndarray:
    """root/robot_base 기준 [pos, quat]을 IK solver의 6D pose로 바꾼다."""
    rot = _quat_to_rot(quat, quat_order)
    rpy = rot_to_rpy(rot)
    return np.concatenate((np.asarray(pos, dtype=float), np.asarray(rpy, dtype=float)))


def rot_to_rpy(rot: np.ndarray) -> np.ndarray:
    """rotation matrix를 roll/pitch/yaw로 바꾼다."""
    rot = np.asarray(rot, dtype=float)
    sy = float(np.sqrt(rot[0, 0] * rot[0, 0] + rot[1, 0] * rot[1, 0]))
    if sy > 1e-6:
        return np.asarray(
            [
                np.arctan2(rot[2, 1], rot[2, 2]),
                np.arctan2(-rot[2, 0], sy),
                np.arctan2(rot[1, 0], rot[0, 0]),
            ],
            dtype=float,
        )
    return np.asarray(
        [
            np.arctan2(-rot[1, 2], rot[1, 1]),
            np.arctan2(-rot[2, 0], sy),
            0.0,
        ],
        dtype=float,
    )


def rpy_to_rot(rpy: np.ndarray) -> np.ndarray:
    """roll/pitch/yaw를 rotation matrix로 바꾼다."""
    roll, pitch, yaw = np.asarray(rpy, dtype=float)
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.asarray(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=float,
    )


def ee_frame_from_meta(meta: dict) -> str:
    """ZMQ pose frame을 읽는다. 명시되지 않으면 robot_base 기준으로 취급한다."""
    ee_frame = meta.get("ee_frame", DEFAULT_EE_FRAME)
    if ee_frame in (None, ""):
        return DEFAULT_EE_FRAME
    return str(ee_frame)


def zmq_target_robot_base_poses(
    solver: BimanualPiperIKSolver,
    meta: dict,
    quat_order: str,
) -> tuple[np.ndarray, np.ndarray] | None:
    """ZMQ target pose를 robot base(root) 기준 [pos, rpy]로 변환한다."""
    left = pose_from_meta(meta, "left")
    right = pose_from_meta(meta, "right")
    if left is None or right is None:
        return None

    ee_frame = ee_frame_from_meta(meta)
    if ee_frame == "arm_base":
        return (
            solver.left.base_pose_to_world_pose(left[0], left[1], quat_order=quat_order),
            solver.right.base_pose_to_world_pose(right[0], right[1], quat_order=quat_order),
        )
    if ee_frame == "robot_base":
        return (
            pose_to_root_6d(solver.left, left[0], left[1], quat_order),
            pose_to_root_6d(solver.right, right[0], right[1], quat_order),
        )
    return None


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

    ee_frame = ee_frame_from_meta(meta)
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

    raise ValueError(f"unsupported ee_frame: {ee_frame!r}")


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


def make_ik_solver(backend: str):
    """선택된 IK backend의 bimanual solver를 만든다."""
    if backend == "pinocchio":
        ik_config = PinocchioIKSolverConfig(
            max_iters=40,
            max_step=0.12,
            seed_weight=0.01,
            damping=0.03,
        )
        return PinocchioBimanualPiperIKSolver(
            urdf_path=DEFAULT_URDF_PATH,
            left_config=ik_config,
            right_config=ik_config,
        )
    if backend == "pyroki":
        from rcv_yor.piper_teleop.scripts.smcho.pyroki_ik_solver import (
            BimanualPiperIKSolver as PyrokiBimanualPiperIKSolver,
            jax_runtime_summary,
        )

        solver = PyrokiBimanualPiperIKSolver(urdf_path=DEFAULT_URDF_PATH)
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


class RuntimeDiagnostics:
    """Collect source/IK/non-IK/apply timing so bottlenecks are visible by layer."""

    def __init__(self) -> None:
        self.started_at = time.perf_counter()
        self.frame_count = 0
        self.source_frame_count = 0
        self.ik_count = 0
        self.apply_count = 0
        self.replay_dropped_count = 0
        self.frame_ms: list[float] = []
        self.non_ik_ms: list[float] = []
        self.stage_ms: dict[str, list[float]] = {}
        self.seq_gaps: list[int] = []

    def record_frame(
        self,
        stage_ms: dict[str, float],
        frame_elapsed_ms: float,
        *,
        source_frames: int,
        seq_gap: int | None,
        did_ik: bool,
        did_apply: bool,
        replay_dropped: int = 0,
    ) -> None:
        self.frame_count += 1
        self.source_frame_count += int(source_frames)
        self.ik_count += int(did_ik)
        self.apply_count += int(did_apply)
        self.replay_dropped_count += int(replay_dropped)
        self.frame_ms.append(float(frame_elapsed_ms))
        self.non_ik_ms.append(float(frame_elapsed_ms) - float(stage_ms.get("ik", 0.0)))
        if seq_gap is not None:
            self.seq_gaps.append(int(seq_gap))
        for key, value in stage_ms.items():
            self.stage_ms.setdefault(key, []).append(float(value))

    def elapsed_s(self) -> float:
        return max(time.perf_counter() - self.started_at, 1e-9)

    @staticmethod
    def _summary(values: list[float], unit: str = "ms") -> str:
        if not values:
            return "n/a"
        arr = np.asarray(values, dtype=float)
        return (
            f"avg={float(np.mean(arr)):.2f}{unit} "
            f"min={float(np.min(arr)):.2f}{unit} "
            f"p95={float(np.percentile(arr, 95)):.2f}{unit} "
            f"max={float(np.max(arr)):.2f}{unit}"
        )

    @staticmethod
    def _hz(count: int, elapsed_s: float) -> float:
        return float(count) / max(float(elapsed_s), 1e-9)

    def print_summary(
        self,
        left_robot: PiperRobotApplier,
        right_robot: PiperRobotApplier,
    ) -> None:
        elapsed = self.elapsed_s()
        print("Runtime layer summary:")
        print(f"    elapsed={elapsed:.2f}s")
        print(
            "    source input: "
            f"frames_seen={self.source_frame_count} "
            f"approx_hz={self._hz(self.source_frame_count, elapsed):.2f}Hz "
            f"replay_dropped={self.replay_dropped_count}"
        )
        if self.seq_gaps:
            seq_arr = np.asarray(self.seq_gaps, dtype=float)
            print(
                "    source seq_gap: "
                f"avg={float(np.mean(seq_arr)):.2f} "
                f"p95={float(np.percentile(seq_arr, 95)):.2f} "
                f"max={int(np.max(seq_arr))}"
            )
        print(
            "    receiver loop: "
            f"processed={self.frame_count} "
            f"hz={self._hz(self.frame_count, elapsed):.2f}Hz "
            f"frame_time={self._summary(self.frame_ms)}"
        )
        print(
            "    IK solver: "
            f"solves={self.ik_count} "
            f"hz={self._hz(self.ik_count, elapsed):.2f}Hz "
            f"time={self._summary(self.stage_ms.get('ik', []))}"
        )
        print(f"    non-IK receiver time: {self._summary(self.non_ik_ms)}")
        for key in (
            "feedback",
            "target_extract",
            "fk_delta",
            "start_gate",
            "joint_delta",
            "ee_plot_sample",
            "apply",
            "drain",
            "json",
            "squeeze",
            "status_log",
        ):
            if key in self.stage_ms:
                print(f"        {key}: {self._summary(self.stage_ms[key])}")
        print(
            "    robot target handoff: "
            f"apply_calls={self.apply_count} "
            f"hz={self._hz(self.apply_count, elapsed):.2f}Hz "
            f"set_target_time={self._summary(self.stage_ms.get('apply', []))}"
        )
        print_robot_stream_summary(left_robot, right_robot)


def print_robot_stream_summary(left_robot: PiperRobotApplier, right_robot: PiperRobotApplier) -> None:
    """Print actual background MIT move_mit streaming statistics."""
    print("Robot MIT stream summary:")
    for name, robot in (("left", left_robot), ("right", right_robot)):
        stats = robot.stream_stats()
        print(
            f"    {name}: "
            f"target_hz={stats.get('target_hz', 0.0):.2f}Hz "
            f"actual_hz={stats.get('actual_hz', 0.0):.2f}Hz "
            f"sends={int(stats.get('send_count', 0.0))} "
            f"send_avg={stats.get('send_avg_ms', 0.0):.2f}ms "
            f"send_max={stats.get('send_max_ms', 0.0):.2f}ms "
            f"overruns={int(stats.get('overrun_count', 0.0))} "
            f"errors={int(stats.get('error_count', 0.0))}"
        )


class DebugLog:
    """Centralized human-readable diagnostics for IK and tracking."""

    @staticmethod
    def side_has_issue(side_info: dict) -> bool:
        limit_violation = side_info.get("limit_violation")
        return (
            side_info.get("valid") is False
            or side_info.get("returned_hold") is True
            or (limit_violation is not None and float(limit_violation) > 0.0)
        )

    @staticmethod
    def ik_has_issue(info: dict) -> bool:
        return DebugLog.side_has_issue(info.get("left_info", {})) or DebugLog.side_has_issue(
            info.get("right_info", {})
        )

    @staticmethod
    def cm_mm(value: object) -> str:
        if value is None:
            return "n/a"
        meters = float(value)
        return f"{100.0 * meters:.2f}cm ({1000.0 * meters:.1f}mm)"

    @staticmethod
    def ms(value: object) -> str:
        if value is None:
            return "n/a"
        return f"{float(value):.2f}ms"

    @staticmethod
    def limit_detail(side_info: dict) -> str:
        violation = side_info.get("limit_violation")
        if violation is not None and float(violation) <= 1e-9:
            return "none"
        joint = side_info.get("limit_joint")
        side = side_info.get("limit_side")
        value = side_info.get("limit_joint_value")
        lower = side_info.get("limit_lower")
        upper = side_info.get("limit_upper")
        if joint is None or side is None or value is None or lower is None or upper is None:
            return "n/a"
        return f"j{joint}:{side} value={float(value):.4f} bounds=({float(lower):.4f},{float(upper):.4f})"

    @staticmethod
    def slow_ik(received: int, ik_elapsed_ms: float, info: dict) -> None:
        bimanual_time = info.get("bimanual_solve_time_ms")
        if bimanual_time is not None:
            print(
                f"[{received}] slow IK; total={ik_elapsed_ms:.2f}ms > {DEFAULT_SLOW_IK_WARN_MS:.2f}ms "
                f"bimanual={DebugLog.ms(bimanual_time)}"
            )
            return
        left_info = info.get("left_info", {})
        right_info = info.get("right_info", {})
        print(
            f"[{received}] slow IK; total={ik_elapsed_ms:.2f}ms > {DEFAULT_SLOW_IK_WARN_MS:.2f}ms "
            f"left={DebugLog.ms(left_info.get('solve_time_ms'))} "
            f"right={DebugLog.ms(right_info.get('solve_time_ms'))}"
        )

    @staticmethod
    def ik_issues(received: int, info: dict) -> None:
        for side_name, side_info in (("left", info.get("left_info", {})), ("right", info.get("right_info", {}))):
            if not DebugLog.side_has_issue(side_info):
                continue
            print(
                f"[{received}] {side_name} IK issue; "
                f"valid={side_info.get('valid')} "
                f"hold={side_info.get('returned_hold')} "
                f"reason={side_info.get('valid_reason')} "
                f"hold_source={side_info.get('hold_source')} "
                f"returned_err={DebugLog.cm_mm(side_info.get('pos_err'))} "
                f"candidate_err={DebugLog.cm_mm(side_info.get('candidate_pos_err'))} "
                f"limit={side_info.get('limit_violation')} "
                f"limit_at={DebugLog.limit_detail(side_info)}"
            )

    @staticmethod
    def ik_timing_summary(samples: list[dict[str, float]]) -> None:
        if not samples:
            print("IK timing summary: no IK solve samples")
            return

        def summarize(key: str) -> str:
            values = np.asarray([sample[key] for sample in samples if key in sample], dtype=float)
            if values.size == 0:
                return "n/a"
            return (
                f"avg={float(np.mean(values)):.2f}ms "
                f"min={float(np.min(values)):.2f}ms "
                f"p95={float(np.percentile(values, 95)):.2f}ms "
                f"max={float(np.max(values)):.2f}ms"
            )

        total_values = np.asarray([sample["total"] for sample in samples], dtype=float)
        slow_count = int(np.sum(total_values > DEFAULT_SLOW_IK_WARN_MS))
        print("IK timing summary:")
        print(f"    samples={len(samples)}")
        print(f"    total: {summarize('total')}")
        if any("bimanual" in sample for sample in samples):
            print(f"    bimanual: {summarize('bimanual')}")
        else:
            print(f"    left : {summarize('left')}")
            print(f"    right: {summarize('right')}")
        print(f"    slow>{DEFAULT_SLOW_IK_WARN_MS:.1f}ms: {slow_count}/{len(samples)}")

    @staticmethod
    def error_summary_mm(values_m: list[float]) -> str:
        if not values_m:
            return "n/a"
        arr = 1000.0 * np.asarray(values_m, dtype=float)
        return (
            f"avg={float(np.mean(arr)):.1f}mm "
            f"p95={float(np.percentile(arr, 95)):.1f}mm "
            f"max={float(np.max(arr)):.1f}mm"
        )


def append_ik_timing_sample(samples: list[dict[str, float]], total_ms: float, info: dict) -> None:
    """IK timing summary용 샘플을 누적한다."""
    bimanual_time = info.get("bimanual_solve_time_ms")
    left_time = info.get("left_info", {}).get("solve_time_ms")
    right_time = info.get("right_info", {}).get("solve_time_ms")
    sample = {"total": float(total_ms)}
    if bimanual_time is not None:
        sample["bimanual"] = float(bimanual_time)
    if left_time is not None:
        sample["left"] = float(left_time)
    if right_time is not None:
        sample["right"] = float(right_time)
    samples.append(sample)


# ---------------------------------------------------------------------------
# EE tracking and singularity plotting
# ---------------------------------------------------------------------------


def default_ee_plot_path() -> Path:
    """EE error plot 기본 저장 경로를 만든다."""
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    return Path.cwd() / f"{DEFAULT_EE_PLOT_PREFIX}_{timestamp}.png"


def rotvec_from_rot(rot: np.ndarray) -> np.ndarray:
    """Small rotation matrix를 rotation-vector로 바꾼다."""
    rot = np.asarray(rot, dtype=float)
    cos_angle = np.clip((np.trace(rot) - 1.0) * 0.5, -1.0, 1.0)
    angle = float(np.arccos(cos_angle))
    skew_vec = np.asarray(
        [
            rot[2, 1] - rot[1, 2],
            rot[0, 2] - rot[2, 0],
            rot[1, 0] - rot[0, 1],
        ],
        dtype=float,
    )
    if angle < 1e-8:
        return 0.5 * skew_vec
    return angle / (2.0 * np.sin(angle)) * skew_vec


def numerical_pose_jacobian(kin, q: np.ndarray, eps: float = DEFAULT_SINGULARITY_FD_EPS) -> np.ndarray:
    """Finite-difference 6x6 EE pose Jacobian [linear; angular] in robot base."""
    q = np.asarray(q, dtype=float)
    jac = np.zeros((6, 6), dtype=float)
    for joint_index in range(6):
        dq = np.zeros(6, dtype=float)
        dq[joint_index] = eps
        pose_plus = np.asarray(kin.pose(q + dq), dtype=float)
        pose_minus = np.asarray(kin.pose(q - dq), dtype=float)
        jac[:3, joint_index] = (pose_plus[:3] - pose_minus[:3]) / (2.0 * eps)
        rot_plus = rpy_to_rot(pose_plus[3:])
        rot_minus = rpy_to_rot(pose_minus[3:])
        jac[3:, joint_index] = rotvec_from_rot(rot_minus.T @ rot_plus) / (2.0 * eps)
    return jac


def singularity_metrics_for_q(kin, q: np.ndarray) -> dict[str, float]:
    """Return SVD-based near-singularity metrics for one arm q."""
    jac = numerical_pose_jacobian(kin, q)
    pose_s = np.linalg.svd(jac, compute_uv=False)
    pos_s = np.linalg.svd(jac[:3, :], compute_uv=False)
    pose_sigma_min = float(np.min(pose_s))
    pos_sigma_min = float(np.min(pos_s))
    eps = 1e-12
    return {
        "pose_sigma_min": pose_sigma_min,
        "pose_condition": float(np.max(pose_s) / max(pose_sigma_min, eps)),
        "pos_sigma_min": pos_sigma_min,
        "pos_condition": float(np.max(pos_s) / max(pos_sigma_min, eps)),
    }


def singularity_metrics_for_sample(
    solver: BimanualPiperIKSolver,
    left_q: np.ndarray,
    right_q: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Return left/right singularity metrics for plot recording."""
    return {
        "left": singularity_metrics_for_q(solver.left.kin, left_q),
        "right": singularity_metrics_for_q(solver.right.kin, right_q),
    }


def append_ee_plot_sample(
    samples: list[dict[str, object]],
    received: int,
    meta: dict,
    solver: BimanualPiperIKSolver,
    left_target_pos: np.ndarray,
    right_target_pos: np.ndarray,
    left_q_target: np.ndarray,
    right_q_target: np.ndarray,
    left_current_ee_pos: np.ndarray,
    right_current_ee_pos: np.ndarray,
) -> None:
    """target EE, IK 결과 FK EE, 현재 qpos FK EE 위치를 plot용으로 기록한다."""
    left_ik_ee_pos = np.asarray(solver.left.kin.pose(left_q_target)[:3], dtype=float)
    right_ik_ee_pos = np.asarray(solver.right.kin.pose(right_q_target)[:3], dtype=float)
    sample = {
        "received": int(received),
        "seq": meta.get("seq"),
        "left_target": np.asarray(left_target_pos, dtype=float).copy(),
        "left_ik_fk": left_ik_ee_pos,
        "left_current": np.asarray(left_current_ee_pos, dtype=float).copy(),
        "right_target": np.asarray(right_target_pos, dtype=float).copy(),
        "right_ik_fk": right_ik_ee_pos,
        "right_current": np.asarray(right_current_ee_pos, dtype=float).copy(),
        "left_q_target": np.asarray(left_q_target, dtype=float).copy(),
        "right_q_target": np.asarray(right_q_target, dtype=float).copy(),
    }
    samples.append(sample)


def compute_singularity_plot_samples(
    samples: list[dict[str, object]],
    solver: BimanualPiperIKSolver,
) -> None:
    """Compute singularity metrics after realtime processing has stopped."""
    if not DEFAULT_PLOT_SINGULARITY:
        return
    started_at = time.perf_counter()
    computed = 0
    for sample in samples:
        left_q = sample.get("left_q_target")
        right_q = sample.get("right_q_target")
        if left_q is None or right_q is None:
            continue
        try:
            sample["singularity"] = singularity_metrics_for_sample(solver, left_q, right_q)
            computed += 1
        except Exception as exc:
            sample["singularity_error"] = str(exc)
    elapsed_ms = (time.perf_counter() - started_at) * 1000.0
    if computed:
        print(f"Computed singularity metrics for plot: {computed} samples in {elapsed_ms:.2f}ms")


def save_ee_plot(samples: list[dict[str, object]], path: Path, solver: BimanualPiperIKSolver | None = None) -> None:
    """수집한 EE 위치로 시간축 error plot을 저장한다."""
    if not samples:
        print("EE plot skipped: no IK samples recorded")
        return
    if solver is not None:
        compute_singularity_plot_samples(samples, solver)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        print(f"EE plot skipped: matplotlib is not installed ({exc})", file=sys.stderr)
        return

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.asarray([sample["received"] for sample in samples], dtype=float)
    left_target = np.asarray([sample["left_target"] for sample in samples], dtype=float)
    left_ik_fk = np.asarray([sample["left_ik_fk"] for sample in samples], dtype=float)
    left_current = np.asarray([sample["left_current"] for sample in samples], dtype=float)
    right_target = np.asarray([sample["right_target"] for sample in samples], dtype=float)
    right_ik_fk = np.asarray([sample["right_ik_fk"] for sample in samples], dtype=float)
    right_current = np.asarray([sample["right_current"] for sample in samples], dtype=float)

    left_target_ik_mm = 1000.0 * np.linalg.norm(left_target - left_ik_fk, axis=1)
    right_target_ik_mm = 1000.0 * np.linalg.norm(right_target - right_ik_fk, axis=1)
    left_ik_current_mm = 1000.0 * np.linalg.norm(left_ik_fk - left_current, axis=1)
    right_ik_current_mm = 1000.0 * np.linalg.norm(right_ik_fk - right_current, axis=1)
    print("EE plot data summary:")
    print(
        "    target_vs_ik_fk left: "
        f"p95={float(np.percentile(left_target_ik_mm, 95)):.1f}mm "
        f"max={float(np.max(left_target_ik_mm)):.1f}mm "
        f"max_frame={int(x[int(np.argmax(left_target_ik_mm))])}"
    )
    print(
        "    target_vs_ik_fk right: "
        f"p95={float(np.percentile(right_target_ik_mm, 95)):.1f}mm "
        f"max={float(np.max(right_target_ik_mm)):.1f}mm "
        f"max_frame={int(x[int(np.argmax(right_target_ik_mm))])}"
    )
    print(
        "    ik_fk_vs_current left: "
        f"p95={float(np.percentile(left_ik_current_mm, 95)):.1f}mm "
        f"max={float(np.max(left_ik_current_mm)):.1f}mm"
    )
    print(
        "    ik_fk_vs_current right: "
        f"p95={float(np.percentile(right_ik_current_mm, 95)):.1f}mm "
        f"max={float(np.max(right_ik_current_mm)):.1f}mm"
    )
    left_pose_sigma_min = np.asarray(
        [
            float(sample.get("singularity", {}).get("left", {}).get("pose_sigma_min", np.nan))
            for sample in samples
        ],
        dtype=float,
    )
    right_pose_sigma_min = np.asarray(
        [
            float(sample.get("singularity", {}).get("right", {}).get("pose_sigma_min", np.nan))
            for sample in samples
        ],
        dtype=float,
    )
    has_singularity = bool(np.any(np.isfinite(left_pose_sigma_min)) or np.any(np.isfinite(right_pose_sigma_min)))

    rows = 3 if has_singularity else 2
    fig, axes = plt.subplots(rows, 1, figsize=(12, 10 if has_singularity else 8), sharex=True)
    axes[0].plot(x, left_target_ik_mm, label="left", color="tab:green", linewidth=1.5)
    axes[0].plot(x, right_target_ik_mm, label="right", color="tab:blue", linewidth=1.5)
    axes[0].set_title("Target EE vs IK-result FK EE")
    axes[0].set_ylabel("position error [mm]")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best")

    axes[1].plot(x, left_ik_current_mm, label="left", color="tab:green", linewidth=1.5)
    axes[1].plot(x, right_ik_current_mm, label="right", color="tab:blue", linewidth=1.5)
    axes[1].set_title("IK-result FK EE vs Current-qpos FK EE")
    axes[1].set_xlabel("received frame")
    axes[1].set_ylabel("position error [mm]")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="best")
    if has_singularity:
        axes[2].plot(x, left_pose_sigma_min, label="left", color="tab:green", linewidth=1.5)
        axes[2].plot(x, right_pose_sigma_min, label="right", color="tab:blue", linewidth=1.5)
        axes[2].set_title("EE Pose Jacobian min singular value (lower = closer to singular)")
        axes[2].set_xlabel("received frame")
        axes[2].set_ylabel("min singular value")
        axes[2].grid(True, alpha=0.3)
        axes[2].legend(loc="best")
    else:
        axes[1].set_xlabel("received frame")

    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"Saved EE plot: {path}")


# ---------------------------------------------------------------------------
# Replay loading and CLI validation
# ---------------------------------------------------------------------------


def load_replay_records(path: Path) -> list[dict[str, object]]:
    """NPY replay trajectory를 dict list로 읽는다."""
    records = np.load(path, allow_pickle=True)
    out: list[dict[str, object]] = []
    for record in records:
        if isinstance(record, np.ndarray):
            record = record.item()
        if not isinstance(record, dict):
            raise ValueError(f"invalid replay record type: {type(record)!r}")
        meta = record.get("meta")
        if not isinstance(meta, dict):
            raise ValueError("replay record must contain a meta dict")
        out.append(record)
    return out


def select_realtime_replay_record(
    replay_records: list[dict[str, object]],
    replay_index: int,
    replay_started_at: float,
    replay_rate: float,
) -> tuple[dict[str, object], int, int]:
    """Return one replay frame, dropping stale frames when processing is late."""
    replay_record = replay_records[replay_index]
    replay_index += 1
    if replay_rate <= 0 or not DEFAULT_REPLAY_DROP_STALE_FRAMES:
        return replay_record, replay_index, 0

    replay_t = float(replay_record.get("t", 0.0)) / replay_rate
    wait_s = replay_started_at + replay_t - time.monotonic()
    if wait_s > 0:
        time.sleep(wait_s)
        return replay_record, replay_index, 0

    replay_elapsed_t = (time.monotonic() - replay_started_at) * replay_rate
    latest_index = replay_index - 1
    while latest_index + 1 < len(replay_records):
        next_t = float(replay_records[latest_index + 1].get("t", 0.0))
        if next_t > replay_elapsed_t:
            break
        latest_index += 1

    dropped = latest_index - (replay_index - 1)
    if dropped <= 0:
        return replay_record, replay_index, 0
    return replay_records[latest_index], latest_index + 1, dropped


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


def count_ik_side_issue(side_info: dict, counters: dict[str, int], prefix: str) -> None:
    """IK side info에서 success/valid/limit issue count를 누적한다."""
    if side_info.get("success") is False:
        counters[f"{prefix}_success_false"] += 1
    if side_info.get("valid") is False:
        counters[f"{prefix}_valid_false"] += 1
    if side_info.get("valid_reason") == "pos_err":
        counters[f"{prefix}_pos_err"] += 1
    limit_violation = side_info.get("limit_violation")
    if limit_violation is not None and float(limit_violation) > 0.0:
        counters[f"{prefix}_limit"] += 1


def feedback_q_from_replay_record(record: dict[str, object]) -> tuple[np.ndarray, np.ndarray] | None:
    """Recorded trajectory에 저장된 실제 feedback q seed를 꺼낸다."""
    left_q = record.get("left_q_feedback")
    right_q = record.get("right_q_feedback")
    if left_q is None or right_q is None:
        return None
    left_q = np.asarray(left_q, dtype=float)
    right_q = np.asarray(right_q, dtype=float)
    if left_q.shape != (6,) or right_q.shape != (6,):
        return None
    return left_q, right_q


# ---------------------------------------------------------------------------
# Diagnostic entrypoints
# ---------------------------------------------------------------------------


def run_zmq_test(args: argparse.Namespace, replay_records: list[dict[str, object]] | None) -> int:
    """Measure only ZMQ/replay receive, JSON parse, and meta shape rate."""
    socket = None
    context = None
    if replay_records is None:
        import zmq

        endpoint = f"tcp://{args.host}:{args.port}"
        context = zmq.Context.instance()
        socket = context.socket(zmq.SUB)
        socket.setsockopt(zmq.RCVHWM, 1)
        socket.setsockopt(zmq.RCVTIMEO, args.timeout_ms)
        socket.setsockopt_string(zmq.SUBSCRIBE, "")
        socket.connect(endpoint)
        print(f"zmq_test connected SUB to {endpoint}")
    else:
        print(f"zmq_test replaying {len(replay_records)} frames from {args.replay_trajectory}")

    print("ZMQ TEST: no IK solver, no robot connection, no apply.")
    started_at = time.perf_counter()
    last_report_at = started_at
    replay_started_at = time.monotonic()
    replay_index = 0
    processed = 0
    source_frames = 0
    replay_dropped_total = 0
    valid_pose_frames = 0
    json_ms: list[float] = []
    interval_processed = 0
    interval_source = 0
    last_seq: int | None = None
    seq_gaps: list[int] = []
    trajectory_records: list[dict[str, object]] = []
    trajectory_record_started_at = time.monotonic()

    try:
        while True:
            source_frames_this_loop = 1
            if replay_records is None:
                try:
                    parts = socket.recv_multipart()
                except Exception as exc:
                    if exc.__class__.__name__ == "Again":
                        continue
                    raise
            else:
                if replay_index >= len(replay_records):
                    print(f"[zmq-test replay] completed {len(replay_records)} frames")
                    break
                replay_record, replay_index, replay_dropped = select_realtime_replay_record(
                    replay_records,
                    replay_index,
                    replay_started_at,
                    args.replay_rate,
                )
                if replay_dropped:
                    replay_dropped_total += replay_dropped
                    source_frames_this_loop += replay_dropped
                parts = [json.dumps(replay_record["meta"]).encode("utf-8")]

            if replay_records is None:
                while True:
                    try:
                        parts = socket.recv_multipart(flags=zmq.NOBLOCK)
                        source_frames_this_loop += 1
                    except zmq.Again:
                        break

            parse_started_at = time.perf_counter()
            meta = json.loads(parts[0].decode("utf-8"))
            json_ms.append((time.perf_counter() - parse_started_at) * 1000.0)
            processed += 1
            source_frames += source_frames_this_loop
            interval_processed += 1
            interval_source += source_frames_this_loop

            seq = meta.get("seq")
            if isinstance(seq, int):
                if last_seq is not None:
                    seq_gaps.append(seq - last_seq)
                last_seq = seq
            if pose_from_meta(meta, "left") is not None and pose_from_meta(meta, "right") is not None:
                valid_pose_frames += 1

            if args.record_trajectory is not None:
                trajectory_records.append(
                    {
                        "t": time.monotonic() - trajectory_record_started_at,
                        "received": processed,
                        "seq": seq,
                        "meta": meta,
                    }
                )

            now = time.perf_counter()
            if now - last_report_at >= 1.0:
                dt = now - last_report_at
                print(
                    f"[zmq-test] processed_hz={interval_processed / dt:.2f}Hz "
                    f"source_hz={interval_source / dt:.2f}Hz "
                    f"processed={processed} source_frames={source_frames} "
                    f"valid_pose={valid_pose_frames} replay_dropped={replay_dropped_total}"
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
        print(f"    replay_dropped={replay_dropped_total}")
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
        if args.record_trajectory is not None:
            record_path = args.record_trajectory
            if record_path.suffix != ".npy":
                record_path = record_path.with_suffix(".npy")
            record_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(record_path, np.asarray(trajectory_records, dtype=object), allow_pickle=True)
            print(f"Saved ZMQ test trajectory record: {record_path} ({len(trajectory_records)} frames)")
        if socket is not None:
            socket.close(0)
    return 0


def run_ik_test(
    args: argparse.Namespace,
    replay_records: list[dict[str, object]] | None,
    solver: BimanualPiperIKSolver,
) -> int:
    """Measure ZMQ/replay receive plus IK solve only, without robot connection/apply."""
    socket = None
    context = None
    if replay_records is None:
        import zmq

        endpoint = f"tcp://{args.host}:{args.port}"
        context = zmq.Context.instance()
        socket = context.socket(zmq.SUB)
        socket.setsockopt(zmq.RCVHWM, 1)
        socket.setsockopt(zmq.RCVTIMEO, args.timeout_ms)
        socket.setsockopt_string(zmq.SUBSCRIBE, "")
        socket.connect(endpoint)
        print(f"ik_test connected SUB to {endpoint}")
    else:
        print(f"ik_test replaying {len(replay_records)} frames from {args.replay_trajectory}")

    left_seed, right_seed = initial_ik_test_seeds(solver)
    print("IK TEST: ZMQ/replay + IK only. No robot connection, no feedback read, no apply.")
    print(f"IK backend: {args.ik_backend}")
    print(f"Loaded IK URDF: {DEFAULT_URDF_PATH}")
    print("Initial IK seed from config.py home (rad):")
    print(f"    left ={np.round(left_seed, 4).tolist()}")
    print(f"    right={np.round(right_seed, 4).tolist()}")
    if args.ik_test_ignore_recorded_seed:
        print("IK test seed mode: ignoring recorded feedback q; using previous IK result seed.")
    print("IK test gates: enabled; only squeeze/start-gated frames are solved and plotted.")
    warmup_ik_solver_if_needed(solver, left_seed, right_seed)

    started_at = time.perf_counter()
    last_report_at = started_at
    replay_started_at = time.monotonic()
    replay_index = 0
    processed = 0
    source_frames = 0
    solved = 0
    valid_pose_frames = 0
    recorded_seed_frames = 0
    skipped_squeeze_frames = 0
    skipped_start_frames = 0
    replay_dropped_total = 0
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
    last_seq: int | None = None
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
    trajectory_records: list[dict[str, object]] = []
    trajectory_record_started_at = time.monotonic()
    ee_plot_samples: list[dict[str, object]] = []
    ee_plot_path = args.ee_plot_path if args.ee_plot_path is not None else default_ee_plot_path()

    try:
        while True:
            source_frames_this_loop = 1
            replay_record_for_seed: dict[str, object] | None = None
            if replay_records is None:
                try:
                    parts = socket.recv_multipart()
                except Exception as exc:
                    if exc.__class__.__name__ == "Again":
                        continue
                    raise
            else:
                if replay_index >= len(replay_records):
                    print(f"[ik-test replay] completed {len(replay_records)} frames")
                    break
                replay_record, replay_index, replay_dropped = select_realtime_replay_record(
                    replay_records,
                    replay_index,
                    replay_started_at,
                    args.replay_rate,
                )
                if replay_dropped:
                    replay_dropped_total += replay_dropped
                    source_frames_this_loop += replay_dropped
                parts = [json.dumps(replay_record["meta"]).encode("utf-8")]
                replay_record_for_seed = replay_record

            if replay_records is None:
                while True:
                    try:
                        parts = socket.recv_multipart(flags=zmq.NOBLOCK)
                        source_frames_this_loop += 1
                    except zmq.Again:
                        break

            parse_started_at = time.perf_counter()
            meta = json.loads(parts[0].decode("utf-8"))
            json_ms.append((time.perf_counter() - parse_started_at) * 1000.0)
            processed += 1
            source_frames += source_frames_this_loop
            interval_processed += 1
            interval_source += source_frames_this_loop

            seq = meta.get("seq")
            if isinstance(seq, int):
                if last_seq is not None:
                    seq_gaps.append(seq - last_seq)
                last_seq = seq
            if args.record_trajectory is not None:
                trajectory_records.append(
                    {
                        "t": time.monotonic() - trajectory_record_started_at,
                        "received": processed,
                        "seq": seq,
                        "meta": meta,
                    }
                )

            target_poses = zmq_target_robot_base_poses(solver, meta, DEFAULT_QUAT_ORDER)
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
            if replay_record_for_seed is not None and not args.ik_test_ignore_recorded_seed:
                recorded_seed = feedback_q_from_replay_record(replay_record_for_seed)
                if recorded_seed is not None:
                    left_seed_for_solve, right_seed_for_solve = recorded_seed
                    recorded_seed_frames += 1
            left_target_pos = target_poses[0][:3]
            right_target_pos = target_poses[1][:3]

            squeezes_ok = (not REQUIRE_SQUEEZE) or both_squeezes_pressed(
                meta,
                DEFAULT_SQUEEZE_THRESHOLD,
                allow_analog=ALLOW_ANALOG_SQUEEZE,
            )
            if not squeezes_ok:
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
            if not close_enough and not teleop_active:
                skipped_start_frames += 1
                continue
            teleop_active = True

            ik_started_at = time.perf_counter()
            left_q, right_q, info = solve_pose_frame(
                solver,
                meta,
                left_seed_for_solve,
                right_seed_for_solve,
                DEFAULT_QUAT_ORDER,
            )
            ik_elapsed_ms = (time.perf_counter() - ik_started_at) * 1000.0
            solved += 1
            interval_solved += 1
            interval_ik_ms.append(ik_elapsed_ms)
            append_ik_timing_sample(ik_timing_samples, ik_elapsed_ms, info)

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
                    processed,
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
        print(f"    replay_dropped={replay_dropped_total}")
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
        if args.record_trajectory is not None:
            record_path = args.record_trajectory
            if record_path.suffix != ".npy":
                record_path = record_path.with_suffix(".npy")
            record_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(record_path, np.asarray(trajectory_records, dtype=object), allow_pickle=True)
            print(f"Saved IK test trajectory record: {record_path} ({len(trajectory_records)} frames)")
        if socket is not None:
            socket.close(0)
    return 0


def main() -> int:
    """ZMQ receiver, IK solver, 실제 로봇 적용 루프를 실행한다."""
    args = parse_args()
    arg_error = validate_args(args)
    if arg_error:
        return arg_error

    replay_records: list[dict[str, object]] | None = None
    if args.replay_trajectory is None:
        try:
            import zmq
        except ImportError:
            print("pyzmq is not installed. Install it with: python -m pip install pyzmq", file=sys.stderr)
            return 1
    else:
        replay_records = load_replay_records(args.replay_trajectory)
        zmq = None

    if args.zmq_test:
        return run_zmq_test(args, replay_records)

    solver = make_ik_solver(args.ik_backend)
    if args.ik_test:
        return run_ik_test(args, replay_records, solver)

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

    socket = None
    if replay_records is None:
        endpoint = f"tcp://{args.host}:{args.port}"
        context = zmq.Context.instance()
        socket = context.socket(zmq.SUB)
        socket.setsockopt(zmq.RCVHWM, 1)
        socket.setsockopt(zmq.RCVTIMEO, args.timeout_ms)
        socket.setsockopt_string(zmq.SUBSCRIBE, "")
        socket.connect(endpoint)
        print(f"zmq_robot_receiver connected SUB to {endpoint}")
    else:
        print(f"zmq_robot_receiver replaying {len(replay_records)} frames from {args.replay_trajectory}")
    print(f"IK backend: {args.ik_backend}")
    print(f"Loaded IK URDF: {DEFAULT_URDF_PATH}")
    print("Robot q order: left/right joint1..6 from pyAgxArm feedback")
    if REQUIRE_SQUEEZE:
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
    if args.dry_run:
        print("DRY RUN: robot feedback is read, but enable/apply/hold commands are never sent.")

    teleop_active = False
    enable_confirmed = False
    received = 0
    last_seq: int | None = None
    next_enable_retry_at = 0.0
    replay_index = 0
    replay_dropped_total = 0
    replay_started_at = 0.0
    ee_plot_samples: list[dict[str, object]] = []
    ee_plot_path = args.ee_plot_path if args.ee_plot_path is not None else default_ee_plot_path()
    if not args.no_ee_plot:
        print(f"EE plot: enabled; will save to {ee_plot_path}")
        if DEFAULT_PLOT_SINGULARITY:
            print("EE plot: singularity metric enabled (computed after realtime loop).")
    trajectory_records: list[dict[str, object]] = []
    trajectory_record_started_at = time.monotonic()
    ik_timing_samples: list[dict[str, float]] = []
    runtime_diagnostics = RuntimeDiagnostics()
    if args.record_trajectory is not None:
        record_path = args.record_trajectory
        if record_path.suffix != ".npy":
            record_path = record_path.with_suffix(".npy")
        args.record_trajectory = record_path
        print(f"Trajectory record: enabled; will save processed ZMQ frames to {args.record_trajectory}")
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
        replay_started_at = time.monotonic()
        runtime_diagnostics = RuntimeDiagnostics()

        while True:
            source_frames_this_loop = 1
            replay_dropped_this_loop = 0
            if replay_records is None:
                try:
                    parts = socket.recv_multipart()
                except zmq.Again:
                    continue
            else:
                if replay_index >= len(replay_records):
                    print(f"[replay] completed {len(replay_records)} frames")
                    break
                replay_record, replay_index, replay_dropped = select_realtime_replay_record(
                    replay_records,
                    replay_index,
                    replay_started_at,
                    args.replay_rate,
                )
                if replay_dropped:
                    replay_dropped_total += replay_dropped
                    replay_dropped_this_loop = replay_dropped
                    source_frames_this_loop += replay_dropped
                    print(
                        f"[replay] dropped {replay_dropped} stale frames "
                        f"(total={replay_dropped_total}) to keep realtime"
                    )
                parts = [json.dumps(replay_record["meta"]).encode("utf-8")]

            received += 1
            frame_start = time.perf_counter()
            stage_ms: dict[str, float] = {}
            seq_gap: int | None = None
            did_ik = False
            did_apply = False
            try:
                stage_start = time.perf_counter()
                if replay_records is None:
                    while True:
                        try:
                            parts = socket.recv_multipart(flags=zmq.NOBLOCK)
                            received += 1
                            source_frames_this_loop += 1
                        except zmq.Again:
                            break
                stage_ms["drain"] = (time.perf_counter() - stage_start) * 1000.0

                stage_start = time.perf_counter()
                meta = json.loads(parts[0].decode("utf-8"))
                stage_ms["json"] = (time.perf_counter() - stage_start) * 1000.0
                stage_start = time.perf_counter()
                seq = meta.get("seq")
                if isinstance(seq, int):
                    seq_gap = None if last_seq is None else seq - last_seq
                    last_seq = seq
                stage_ms["seq"] = (time.perf_counter() - stage_start) * 1000.0
                if args.record_trajectory is not None:
                    stage_start = time.perf_counter()
                    record = {
                        "t": time.monotonic() - trajectory_record_started_at,
                        "received": received,
                        "seq": seq,
                        "meta": meta,
                    }
                    trajectory_records.append(record)
                    stage_ms["record"] = (time.perf_counter() - stage_start) * 1000.0

                stage_start = time.perf_counter()
                left_q_now, right_q_now = read_feedback_q(left_robot, right_robot)
                stage_ms["feedback"] = (time.perf_counter() - stage_start) * 1000.0
                if args.record_trajectory is not None and trajectory_records:
                    trajectory_records[-1]["left_q_feedback"] = np.asarray(left_q_now, dtype=float).copy()
                    trajectory_records[-1]["right_q_feedback"] = np.asarray(right_q_now, dtype=float).copy()
                stage_start = time.perf_counter()
                squeezes_ok = (not REQUIRE_SQUEEZE) or both_squeezes_pressed(
                    meta,
                    DEFAULT_SQUEEZE_THRESHOLD,
                    allow_analog=ALLOW_ANALOG_SQUEEZE,
                )
                stage_ms["squeeze"] = (time.perf_counter() - stage_start) * 1000.0
                if not squeezes_ok:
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

                stage_start = time.perf_counter()
                target_poses = zmq_target_robot_base_poses(solver, meta, DEFAULT_QUAT_ORDER)
                stage_ms["target_extract"] = (time.perf_counter() - stage_start) * 1000.0
                if target_poses is None:
                    if received == 1 or received % DEFAULT_PRINT_EVERY == 0:
                        print(f"[{received}] waiting for target EE position before teleop")
                    continue
                left_target_pos = target_poses[0][:3]
                right_target_pos = target_poses[1][:3]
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
                    meta,
                    left_q_now,
                    right_q_now,
                    DEFAULT_QUAT_ORDER,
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
                        received,
                        meta,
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
            except (json.JSONDecodeError, ValueError, RuntimeError) as exc:
                print(f"[{received}] skipped frame: {exc}", file=sys.stderr)
            finally:
                runtime_diagnostics.record_frame(
                    stage_ms,
                    (time.perf_counter() - frame_start) * 1000.0,
                    source_frames=source_frames_this_loop,
                    seq_gap=seq_gap,
                    did_ik=did_ik,
                    did_apply=did_apply,
                    replay_dropped=replay_dropped_this_loop,
                )
    except KeyboardInterrupt:
        print("\n[zmq_robot_receiver] stopped")
    finally:
        runtime_diagnostics.print_summary(left_robot, right_robot)
        DebugLog.ik_timing_summary(ik_timing_samples)
        if not args.no_ee_plot:
            save_ee_plot(ee_plot_samples, ee_plot_path, solver)
        if args.record_trajectory is not None:
            args.record_trajectory.parent.mkdir(parents=True, exist_ok=True)
            np.save(args.record_trajectory, np.asarray(trajectory_records, dtype=object), allow_pickle=True)
            print(f"Saved trajectory record: {args.record_trajectory} ({len(trajectory_records)} frames)")
        left_robot.shutdown()
        right_robot.shutdown()
        if socket is not None:
            socket.close(0)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
