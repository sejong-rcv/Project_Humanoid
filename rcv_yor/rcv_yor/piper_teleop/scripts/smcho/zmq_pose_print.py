#!/usr/bin/env python3
"""RealTrajectorySend ZMQ pose를 받아 IK를 풀고 MuJoCo joint target에 적용한다."""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

import numpy as np


SCRIPT_PATH = Path(__file__).resolve()
RCV_YOR_ROOT = SCRIPT_PATH.parents[4]
WORKSPACE_ROOT = SCRIPT_PATH.parents[5]
if str(RCV_YOR_ROOT) not in sys.path:
    sys.path.insert(0, str(RCV_YOR_ROOT))

from rcv_yor.piper_teleop.scripts.smcho.pinocchio_ik_solver import (  # noqa: E402
    BimanualPiperIKSolver as PinocchioBimanualPiperIKSolver,
    DEFAULT_URDF_PATH,
    _quat_to_rot,
)
from rcv_yor.piper_teleop.scripts.qpose_read import (  # noqa: E402
    PIPER_HIGH_SPEED_BASE_ID,
    PIPER_JOINTS,
    _i16_be,
    _i32_be,
    _u16_be,
    validate_can_interface,
)
from rcv_yor.piper_teleop.scripts.smcho.mujoco_zmq_pose_viewer import (  # noqa: E402
    EE_AXIS_LENGTH,
    EE_AXIS_WIDTH,
    YOR_EE_AXIS_LENGTH,
    YOR_EE_AXIS_WIDTH,
    add_pose_axes,
    add_sphere,
    add_world_axes,
    base_frame,
    body_id,
    body_world_pose,
    rot_from_quat_xyzw,
    rot_from_rpy,
    world_pos_from_base,
)


DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 5557
DEFAULT_IK_BACKEND = "pinocchio"
DEFAULT_RECEIVE_TIMEOUT_MS = 1
DEFAULT_PRINT_EVERY = 30
DEFAULT_SIM_HZ = 60.0
DEFAULT_MODEL_PATH = WORKSPACE_ROOT / "MuJoCo_Test" / "my_yor" / "rcv_yor_actuated.xml"
DEFAULT_LEFT_CAN = "can_left"
DEFAULT_RIGHT_CAN = "can_right"
DEFAULT_STALE_MS = 500.0
DEFAULT_MARKER_RADIUS = 0.04
DEFAULT_SQUEEZE_THRESHOLD = 0.8
DEFAULT_ALLOW_ANALOG_SQUEEZE = False
DEFAULT_START_MAX_EE_POS_DELTA = 0.10
DEFAULT_MAX_IK_POS_ERR = 0.08
DEFAULT_START_MAX_IK_POS_ERR = 0.25
DEFAULT_START_JOINT_TARGET_STEP = 0.01
DEFAULT_OVERLAY_HZ = 10.0
GENERATED_ACTUATOR_KP = "25"
LEFT_TCP_OFFSET = np.asarray([0.01326, -0.01, 0.178], dtype=float)
RIGHT_TCP_OFFSET = np.asarray([0.01326, 0.01, 0.178], dtype=float)
POSITION_ACTUATOR_JOINTS = (
    "right_joint1",
    "right_joint2",
    "right_joint3",
    "right_joint4",
    "right_joint5",
    "right_joint6",
    "left_joint1",
    "left_joint2",
    "left_joint3",
    "left_joint4",
    "left_joint5",
    "left_joint6",
)
DEFAULT_HOME_QPOS = (
    0.0,
    1.5708,
    -1.5708,
    0.0,
    0.0,
    0.0,
    0.0,
    1.5708,
    -1.5708,
    0.0,
    0.0,
    0.0,
)

RIGHT_Q = slice(0, 6)
LEFT_Q = slice(6, 12)
RIGHT_JOINT_NAMES = tuple(f"right_joint{i}" for i in range(1, 7))
LEFT_JOINT_NAMES = tuple(f"left_joint{i}" for i in range(1, 7))


@dataclass(frozen=True)
class SimJointMap:
    """MuJoCo qpos/ctrl indices for the two Piper arms."""

    left_qpos: np.ndarray
    right_qpos: np.ndarray
    left_ctrl: np.ndarray
    right_ctrl: np.ndarray


def parse_args() -> argparse.Namespace:
    """CLI argument를 읽는다."""
    parser = argparse.ArgumentParser(
        prog="zmq_receiver",
        description=(
            "Unity RealTrajectorySend ZMQ를 subscribe하고 left/right TCP pose를 IK로 풀어 "
            "MuJoCo position actuator target(data.ctrl)에 적용한다."
        ),
    )
    parser.add_argument("--host", default=DEFAULT_HOST, help="ZMQ host")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="ZMQ port")
    parser.add_argument("--timeout-ms", type=int, default=DEFAULT_RECEIVE_TIMEOUT_MS, help="ZMQ receive timeout(ms)")
    parser.add_argument("--mode", choices=("zmq", "can"), default="zmq", help="zmq=VR target IK viewer, can=real robot joint viewer")
    parser.add_argument("--count", type=int, default=0, help="처리할 ZMQ frame 수. 0이면 계속 실행")
    parser.add_argument("--print-every", type=int, default=DEFAULT_PRINT_EVERY, help="몇 frame마다 상태를 출력할지 설정")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="MuJoCo actuated XML path")
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF_PATH, help="IK solver URDF path")
    parser.add_argument(
        "--ik-backend",
        choices=("pinocchio", "pyroki"),
        default=DEFAULT_IK_BACKEND,
        help="MuJoCo test에 사용할 IK/FK backend",
    )
    parser.add_argument("--keyframe", default="home", help="초기화할 MuJoCo keyframe 이름. 빈 문자열이면 사용하지 않음")
    parser.add_argument("--sim-hz", type=float, default=DEFAULT_SIM_HZ, help="MuJoCo step/sync rate")
    parser.add_argument("--left-can", default=DEFAULT_LEFT_CAN, help="left arm SocketCAN channel for --mode can")
    parser.add_argument("--right-can", default=DEFAULT_RIGHT_CAN, help="right arm SocketCAN channel for --mode can")
    parser.add_argument("--stale-ms", type=float, default=DEFAULT_STALE_MS, help="CAN joint feedback stale threshold(ms)")
    parser.add_argument("--quat-order", choices=("xyzw", "wxyz"), default="xyzw", help="ZMQ quaternion order")
    parser.add_argument("--marker-radius", type=float, default=DEFAULT_MARKER_RADIUS, help="viewer debug marker radius")
    parser.add_argument("--no-zmq-overlay", action="store_true", help="viewer에 최신 ZMQ raw 값 overlay를 표시하지 않음")
    parser.add_argument(
        "--manual-gui-control",
        action="store_true",
        help="ZMQ marker만 표시하고 IK/data.ctrl을 덮어쓰지 않아 MuJoCo GUI 조작을 유지",
    )
    parser.add_argument(
        "--no-sim-step",
        action="store_true",
        help="mujoco.mj_step을 호출하지 않고 mj_forward/viewer sync만 수행",
    )
    parser.add_argument(
        "--warmup-ik",
        action="store_true",
        help="viewer 시작 전에 IK를 한 번 풀어 JAX/PyRoki compile 비용을 미리 낸다",
    )
    parser.add_argument(
        "--no-require-squeeze",
        action="store_true",
        help="양손 hand trigger(squeeze)가 눌리지 않아도 IK/MuJoCo 적용을 진행",
    )
    parser.add_argument(
        "--squeeze-threshold",
        type=float,
        default=DEFAULT_SQUEEZE_THRESHOLD,
        help="--allow-analog-squeeze에서 analog hand_trigger를 pressed로 볼 임계값",
    )
    parser.add_argument(
        "--allow-analog-squeeze",
        action="store_true",
        default=DEFAULT_ALLOW_ANALOG_SQUEEZE,
        help="hand_trigger_pressed가 없을 때 analog hand_trigger로 squeeze를 판정",
    )
    parser.add_argument(
        "--overlay-hz",
        type=float,
        default=DEFAULT_OVERLAY_HZ,
        help="viewer overlay text 갱신 주기(Hz). 0이면 매 sync마다 갱신",
    )
    parser.add_argument(
        "--start-max-ee-pos-delta",
        type=float,
        default=DEFAULT_START_MAX_EE_POS_DELTA,
        help="teleop 시작을 허용할 current EE 위치와 target EE 위치의 최대 차이(m)",
    )
    parser.add_argument(
        "--max-ik-pos-err",
        type=float,
        default=DEFAULT_MAX_IK_POS_ERR,
        help="IK 결과 적용을 허용할 최대 position error(m)",
    )
    parser.add_argument(
        "--start-max-ik-pos-err",
        type=float,
        default=DEFAULT_START_MAX_IK_POS_ERR,
        help="teleop 시작/settling 중 IK 결과 적용을 허용할 최대 position error(m)",
    )
    parser.add_argument(
        "--start-joint-target-step",
        type=float,
        default=DEFAULT_START_JOINT_TARGET_STEP,
        help="teleop 시작/settling 중 frame마다 actuator target을 움직일 최대 joint step(rad)",
    )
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


def should_update_overlay(next_overlay_time: float, overlay_hz: float) -> tuple[bool, float]:
    """Return whether viewer overlay should refresh now and the next refresh time."""
    if overlay_hz <= 0.0:
        return True, next_overlay_time
    now = time.monotonic()
    if now < next_overlay_time:
        return False, next_overlay_time
    return True, now + (1.0 / overlay_hz)


def recv_latest_multipart(socket, zmq_module):
    """ZMQ queue를 non-blocking으로 비우고 최신 multipart 하나만 반환한다."""
    latest = None
    while True:
        try:
            latest = socket.recv_multipart(flags=zmq_module.NOBLOCK)
        except zmq_module.Again:
            return latest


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


def _qpos_indices_for_joints(model, mujoco, joint_names: tuple[str, ...], fallback: slice) -> np.ndarray:
    indices = []
    for joint_name in joint_names:
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if joint_id < 0:
            return np.arange(model.nq)[fallback]
        indices.append(int(model.jnt_qposadr[joint_id]))
    return np.asarray(indices, dtype=int)


def _ctrl_indices_for_actuators(model, mujoco, joint_names: tuple[str, ...], fallback: slice) -> np.ndarray:
    indices = []
    for joint_name in joint_names:
        actuator_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{joint_name}_pos")
        if actuator_id < 0:
            return np.arange(model.nu)[fallback]
        indices.append(int(actuator_id))
    return np.asarray(indices, dtype=int)


def make_sim_joint_map(model, mujoco) -> SimJointMap:
    """MuJoCo joint/actuator 이름 기준으로 qpos/ctrl mapping을 만든다."""
    return SimJointMap(
        left_qpos=_qpos_indices_for_joints(model, mujoco, LEFT_JOINT_NAMES, LEFT_Q),
        right_qpos=_qpos_indices_for_joints(model, mujoco, RIGHT_JOINT_NAMES, RIGHT_Q),
        left_ctrl=_ctrl_indices_for_actuators(model, mujoco, LEFT_JOINT_NAMES, LEFT_Q),
        right_ctrl=_ctrl_indices_for_actuators(model, mujoco, RIGHT_JOINT_NAMES, RIGHT_Q),
    )


def print_sim_joint_map(mapping: SimJointMap) -> None:
    """현재 MuJoCo qpos/ctrl mapping을 출력한다."""
    print("MuJoCo joint mapping:")
    print(f"    qpos left ={mapping.left_qpos.tolist()} right={mapping.right_qpos.tolist()}")
    print(f"    ctrl left ={mapping.left_ctrl.tolist()} right={mapping.right_ctrl.tolist()}")


def current_arm_q(data, mapping: SimJointMap) -> tuple[np.ndarray, np.ndarray]:
    """MuJoCo qpos에서 left/right 6축 현재값을 꺼낸다."""
    return np.asarray(data.qpos[mapping.left_qpos], dtype=float).copy(), np.asarray(
        data.qpos[mapping.right_qpos],
        dtype=float,
    ).copy()


def warmup_ik_solver(solver: BimanualPiperIKSolver, data, mapping: SimJointMap) -> None:
    """viewer를 띄우기 전에 첫 JAX/PyRoki solve compile 비용을 미리 낸다."""
    left_q, right_q = current_arm_q(data, mapping)
    left_pose = solver.left.kin.pose(left_q)
    right_pose = solver.right.kin.pose(right_q)
    solver.left.solve_realtime(left_pose, current_q=left_q)
    solver.right.solve_realtime(right_pose, current_q=right_q)


def apply_joint_targets(data, mapping: SimJointMap, left_q: np.ndarray, right_q: np.ndarray) -> None:
    """IK 결과를 MuJoCo position actuator target 순서에 맞춰 적용한다."""
    data.ctrl[mapping.right_ctrl] = np.asarray(right_q, dtype=float)
    data.ctrl[mapping.left_ctrl] = np.asarray(left_q, dtype=float)


def apply_joint_targets_limited(
    data,
    mapping: SimJointMap,
    left_q: np.ndarray,
    right_q: np.ndarray,
    max_step: float,
) -> None:
    """MuJoCo viewer용으로 qpos/ctrl을 joint별 max_step 이하로 천천히 이동한다."""
    left_target = np.asarray(left_q, dtype=float)
    right_target = np.asarray(right_q, dtype=float)
    step = float(max_step)
    data.qpos[mapping.left_qpos] += np.clip(left_target - data.qpos[mapping.left_qpos], -step, step)
    data.qpos[mapping.right_qpos] += np.clip(right_target - data.qpos[mapping.right_qpos], -step, step)
    data.ctrl[mapping.left_ctrl] = data.qpos[mapping.left_qpos]
    data.ctrl[mapping.right_ctrl] = data.qpos[mapping.right_qpos]
    stop_sim_motion(data)


def apply_measured_joints(mujoco, model, data, mapping: SimJointMap, left_q: np.ndarray, right_q: np.ndarray) -> None:
    """CAN에서 읽은 실제 joint feedback을 MuJoCo state에 반영한다."""
    data.qpos[mapping.right_qpos] = np.asarray(right_q, dtype=float)
    data.qpos[mapping.left_qpos] = np.asarray(left_q, dtype=float)
    if model.nu >= 12:
        data.ctrl[mapping.right_ctrl] = data.qpos[mapping.right_qpos]
        data.ctrl[mapping.left_ctrl] = data.qpos[mapping.left_qpos]
    mujoco.mj_forward(model, data)


def make_ik_solver(backend: str, urdf_path: Path):
    """선택된 IK backend의 bimanual solver를 만든다."""
    if backend == "pinocchio":
        return PinocchioBimanualPiperIKSolver(urdf_path=urdf_path)
    if backend == "pyroki":
        from rcv_yor.piper_teleop.scripts.smcho.pyroki_ik_solver import (
            BimanualPiperIKSolver as PyrokiBimanualPiperIKSolver,
            jax_runtime_summary,
        )

        solver = PyrokiBimanualPiperIKSolver(urdf_path=urdf_path)
        print(f"PyRoki JAX runtime: {jax_runtime_summary()}")
        return solver
    raise ValueError(f"unsupported IK backend: {backend!r}")


def hold_current_qpos(data, mapping: SimJointMap) -> None:
    """현재 qpos를 actuator target으로 잡아 추가 이동을 멈춘다."""
    data.ctrl[mapping.right_ctrl] = np.asarray(data.qpos[mapping.right_qpos], dtype=float)
    data.ctrl[mapping.left_ctrl] = np.asarray(data.qpos[mapping.left_qpos], dtype=float)


def stop_sim_motion(data) -> None:
    """MuJoCo state의 남은 속도/가속도 적분을 제거한다."""
    data.qvel[:] = 0.0
    data.qacc[:] = 0.0
    if hasattr(data, "qacc_warmstart"):
        data.qacc_warmstart[:] = 0.0


def reset_solver_to_qpos(solver: BimanualPiperIKSolver, data, mapping: SimJointMap) -> None:
    """다음 squeeze 시작이 현재 MuJoCo qpos 기준으로 풀리도록 IK history를 초기화한다."""
    left_q, right_q = current_arm_q(data, mapping)
    solver.left.reset(left_q)
    solver.right.reset(right_q)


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


def ik_result_ok(info: dict, threshold: float, *, require_success: bool = True) -> tuple[bool, float, float, bool, bool]:
    """IK 결과의 position error와 선택적 success flag를 검사한다."""
    left_info = info.get("left_info", {})
    right_info = info.get("right_info", {})
    left_success = bool(left_info.get("success", False))
    right_success = bool(right_info.get("success", False))
    left_err = float(left_info.get("pos_err", float("inf")))
    right_err = float(right_info.get("pos_err", float("inf")))
    success_ok = (left_success and right_success) if require_success else True
    ok = success_ok and max(left_err, right_err) <= threshold
    return ok, left_err, right_err, left_success, right_success


def target_markers_for_start_gate(
    solver: BimanualPiperIKSolver,
    meta: dict,
    quat_order: str,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """squeeze가 열린 뒤, IK solve 없이 start gate용 target marker를 계산한다."""
    ee_frame = meta.get("ee_frame", "arm_base")
    if ee_frame == "robot_base":
        return solver_free_zmq_world_markers(meta, quat_order)
    return live_zmq_world_markers(solver, meta, quat_order)


def target_world_markers(meta: dict, info: dict, quat_order: str) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """ZMQ target EE pose를 MuJoCo world 기준 marker pose로 바꾼다."""
    left = pose_from_meta(meta, "left")
    right = pose_from_meta(meta, "right")
    if left is None or right is None:
        return None, None, None, None

    ee_frame = meta.get("ee_frame", "arm_base")
    if ee_frame == "arm_base":
        left_pose = info.get("left_info", {}).get("target_pose_world")
        right_pose = info.get("right_info", {}).get("target_pose_world")
        left_pos = None if left_pose is None else np.asarray(left_pose[:3], dtype=float)
        left_rot = None if left_pose is None else rot_from_rpy(np.asarray(left_pose[3:], dtype=float))
        right_pos = None if right_pose is None else np.asarray(right_pose[:3], dtype=float)
        right_rot = None if right_pose is None else rot_from_rpy(np.asarray(right_pose[3:], dtype=float))
        return left_pos, left_rot, right_pos, right_rot

    if ee_frame == "robot_base":
        if quat_order == "xyzw":
            return left[0], rot_from_quat_xyzw(left[1]), right[0], rot_from_quat_xyzw(right[1])
        return left[0], _quat_to_rot(left[1], quat_order), right[0], _quat_to_rot(right[1], quat_order)

    return None, None, None, None


def live_zmq_world_markers(
    solver: BimanualPiperIKSolver,
    meta: dict,
    quat_order: str,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """최신 ZMQ raw pose를 IK 적용 여부와 무관하게 world marker pose로 바꾼다."""
    left = pose_from_meta(meta, "left")
    right = pose_from_meta(meta, "right")
    if left is None or right is None:
        return None, None, None, None

    ee_frame = meta.get("ee_frame", "arm_base")
    if ee_frame == "arm_base":
        left_pose = solver.left.base_pose_to_world_pose(left[0], left[1], quat_order=quat_order)
        right_pose = solver.right.base_pose_to_world_pose(right[0], right[1], quat_order=quat_order)
        return (
            np.asarray(left_pose[:3], dtype=float),
            rot_from_rpy(np.asarray(left_pose[3:], dtype=float)),
            np.asarray(right_pose[:3], dtype=float),
            rot_from_rpy(np.asarray(right_pose[3:], dtype=float)),
        )

    if ee_frame == "robot_base":
        if quat_order == "xyzw":
            return left[0], rot_from_quat_xyzw(left[1]), right[0], rot_from_quat_xyzw(right[1])
        return left[0], _quat_to_rot(left[1], quat_order), right[0], _quat_to_rot(right[1], quat_order)

    return None, None, None, None


def solver_free_zmq_world_markers(
    meta: dict,
    quat_order: str,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """solver 호출 없이 표시 가능한 ZMQ marker만 반환한다."""
    left = pose_from_meta(meta, "left")
    right = pose_from_meta(meta, "right")
    if left is None or right is None:
        return None, None, None, None
    if meta.get("ee_frame", "arm_base") != "robot_base":
        return None, None, None, None
    if quat_order == "xyzw":
        return left[0], rot_from_quat_xyzw(left[1]), right[0], rot_from_quat_xyzw(right[1])
    return left[0], _quat_to_rot(left[1], quat_order), right[0], _quat_to_rot(right[1], quat_order)


def format_vec(values, precision: int = 3) -> str:
    """viewer overlay용 짧은 vector 문자열을 만든다."""
    if values is None:
        return "-"
    try:
        arr = np.asarray(values, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        return "-"
    return "[" + ", ".join(f"{value:.{precision}f}" for value in arr) + "]"


def side_trigger_text(meta: dict | None, side: str, threshold: float) -> str:
    """overlay에 표시할 squeeze/trigger 상태 문자열을 만든다."""
    if not isinstance(meta, dict):
        return "-"
    buttons = meta.get("buttons")
    if not isinstance(buttons, dict):
        return "-"
    side_buttons = buttons.get(side)
    if not isinstance(side_buttons, dict):
        return "-"
    pressed = squeeze_pressed(meta, side, threshold)
    value = side_buttons.get("hand_trigger")
    if isinstance(value, (int, float)):
        return f"{float(value):.2f} {'ON' if pressed else 'off'}"
    return "ON" if pressed else "off"


def pose_overlay_text(meta: dict | None, side: str) -> tuple[str, str]:
    """overlay에 표시할 side pose 문자열을 만든다."""
    if not isinstance(meta, dict):
        return "-", "-"
    pose = meta.get(side)
    if not isinstance(pose, dict):
        return "-", "-"
    return format_vec(pose.get("pos")), format_vec(pose.get("quat"), precision=4)


def build_zmq_overlay_texts(
    mujoco,
    meta: dict | None,
    received: int,
    last_rx_time: float | None,
    rx_period_ms: float | None,
    status: str,
    teleop_active: bool,
    squeeze_threshold: float,
) -> list[tuple]:
    """MuJoCo viewer에 표시할 최신 ZMQ raw 값 overlay를 만든다."""
    now = time.monotonic()
    age_text = "-" if last_rx_time is None else f"{(now - last_rx_time) * 1000.0:.0f} ms"
    period_text = "-" if rx_period_ms is None else f"{rx_period_ms:.1f} ms"
    seq = "-" if not isinstance(meta, dict) else meta.get("seq", "-")
    ee_frame = "-" if not isinstance(meta, dict) else meta.get("ee_frame", "-")
    left_pos, left_quat = pose_overlay_text(meta, "left")
    right_pos, right_quat = pose_overlay_text(meta, "right")
    font = mujoco.mjtFontScale.mjFONTSCALE_150
    return [
        (
            font,
            mujoco.mjtGridPos.mjGRID_TOPLEFT,
            "ZMQ\nseq\nee_frame\nreceived\nage\nperiod\nstatus\nteleop\nleft trigger\nright trigger",
            (
                f"tcp stream\n{seq}\n{ee_frame}\n{received}\n{age_text}\n{period_text}\n"
                f"{status}\n{'active' if teleop_active else 'paused'}\n"
                f"{side_trigger_text(meta, 'left', squeeze_threshold)}\n"
                f"{side_trigger_text(meta, 'right', squeeze_threshold)}"
            ),
        ),
        (
            font,
            mujoco.mjtGridPos.mjGRID_TOPRIGHT,
            "left pos\nleft quat\nright pos\nright quat",
            f"{left_pos}\n{left_quat}\n{right_pos}\n{right_quat}",
        ),
    ]


def solve_pose_frame(
    solver: BimanualPiperIKSolver,
    meta: dict,
    data,
    mapping: SimJointMap,
    quat_order: str,
    *,
    require_squeeze: bool,
    squeeze_threshold: float,
    allow_analog_squeeze: bool,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """ZMQ pose frame 하나를 IK joint target으로 바꾼다."""
    if require_squeeze and not both_squeezes_pressed(
        meta,
        squeeze_threshold,
        allow_analog=allow_analog_squeeze,
    ):
        raise RuntimeError("IK blocked: squeeze gate is closed")

    left = pose_from_meta(meta, "left")
    right = pose_from_meta(meta, "right")
    if left is None or right is None:
        raise ValueError("meta must contain left/right pos and quat")

    left_q_now, right_q_now = current_arm_q(data, mapping)
    ee_frame = meta.get("ee_frame", "arm_base")
    if ee_frame == "arm_base":
        result = solver.solve_base_poses(
            left[0],
            left[1],
            right[0],
            right[1],
            current_left_q=left_q_now,
            current_right_q=right_q_now,
            quat_order=quat_order,
        )
        return result["left_q"], result["right_q"], result

    if ee_frame == "robot_base":
        left_pose = pose_to_root_6d(solver.left, left[0], left[1], quat_order)
        right_pose = pose_to_root_6d(solver.right, right[0], right[1], quat_order)
        left_q, left_info = solver.left.solve_realtime(left_pose, current_q=left_q_now)
        right_q, right_info = solver.right.solve_realtime(right_pose, current_q=right_q_now)
        return left_q, right_q, {"left_info": left_info, "right_info": right_info}

    raise ValueError(f"unsupported ee_frame: {ee_frame!r}")


def _join_floats(values: tuple[float, ...]) -> str:
    """MuJoCo XML attribute에 넣을 float list 문자열을 만든다."""
    return " ".join(f"{value:.6g}" for value in values)


def _joint_range_map(root: ET.Element) -> dict[str, str]:
    """MJCF joint range를 actuator ctrlrange로 재사용할 수 있게 모은다."""
    ranges: dict[str, str] = {}
    for joint in root.iter("joint"):
        name = joint.get("name")
        joint_range = joint.get("range")
        if name and joint_range:
            ranges[name] = joint_range
    return ranges


def _ensure_absolute_meshdir(root: ET.Element, urdf_path: Path) -> None:
    """임시 MJCF가 원본 URDF mesh를 찾도록 compiler meshdir을 절대 경로로 바꾼다."""
    compiler = root.find("compiler")
    if compiler is None:
        compiler = ET.Element("compiler")
        root.insert(0, compiler)
    meshdir_value = compiler.get("meshdir")
    meshdir = Path(meshdir_value) if meshdir_value else Path("meshes")
    if not meshdir.is_absolute():
        meshdir = (urdf_path.parent / meshdir).resolve()
    compiler.set("meshdir", str(meshdir))


def _add_position_actuators(root: ET.Element) -> None:
    """dual Piper joint 순서에 맞는 MuJoCo position actuators를 추가한다."""
    actuator = root.find("actuator")
    if actuator is None:
        actuator = ET.SubElement(root, "actuator")
    existing_names = {item.get("name") for item in actuator}
    joint_ranges = _joint_range_map(root)
    for joint_name in POSITION_ACTUATOR_JOINTS:
        actuator_name = f"{joint_name}_pos"
        if actuator_name in existing_names:
            continue
        attrib = {
            "name": actuator_name,
            "joint": joint_name,
            "kp": GENERATED_ACTUATOR_KP,
            "dampratio": "1",
        }
        joint_range = joint_ranges.get(joint_name)
        if joint_range:
            attrib["ctrllimited"] = "true"
            attrib["ctrlrange"] = joint_range
        ET.SubElement(actuator, "position", attrib)


def _add_home_keyframe(root: ET.Element) -> None:
    """생성 모델에도 --keyframe home 기본값이 동작하게 keyframe을 추가한다."""
    keyframe = root.find("keyframe")
    if keyframe is None:
        keyframe = ET.SubElement(root, "keyframe")
    for key in keyframe.findall("key"):
        if key.get("name") == "home":
            return
    qpos = _join_floats(DEFAULT_HOME_QPOS)
    ET.SubElement(keyframe, "key", {"name": "home", "qpos": qpos, "ctrl": qpos})


def _generated_actuated_model_from_urdf(mujoco, urdf_path: Path):
    """URDF를 MJCF로 변환한 뒤 position actuator를 붙여 MuJoCo model을 만든다."""
    urdf_path = urdf_path.expanduser().resolve()
    if not urdf_path.is_file():
        raise FileNotFoundError(f"URDF file not found: {urdf_path}")

    base_model = mujoco.MjModel.from_xml_path(str(urdf_path))
    with tempfile.TemporaryDirectory(prefix="rcv_yor_mujoco_") as tmpdir:
        converted_path = Path(tmpdir) / "rcv_yor_converted.xml"
        actuated_path = Path(tmpdir) / "rcv_yor_actuated.xml"
        mujoco.mj_saveLastXML(str(converted_path), base_model)

        tree = ET.parse(converted_path)
        root = tree.getroot()
        _ensure_absolute_meshdir(root, urdf_path)
        _add_position_actuators(root)
        _add_home_keyframe(root)
        tree.write(actuated_path, encoding="unicode", xml_declaration=True)
        return mujoco.MjModel.from_xml_path(str(actuated_path))


def load_mujoco_model(mujoco, model_path: Path, urdf_path: Path):
    """지정 XML이 없거나 actuator가 없으면 URDF에서 actuated model을 생성한다."""
    model_path = model_path.expanduser()
    if model_path.is_file():
        model = mujoco.MjModel.from_xml_path(str(model_path))
        if model.nu >= len(POSITION_ACTUATOR_JOINTS):
            return model, str(model_path)
        if model_path.suffix.lower() == ".urdf":
            print(
                f"MuJoCo model has no actuators, generating actuated model from URDF: {model_path}",
                file=sys.stderr,
            )
            return _generated_actuated_model_from_urdf(mujoco, model_path), f"generated from {model_path}"
        return model, str(model_path)

    print(f"MuJoCo XML not found: {model_path}", file=sys.stderr)
    print(f"Falling back to generated actuated model from URDF: {urdf_path}", file=sys.stderr)
    return _generated_actuated_model_from_urdf(mujoco, urdf_path), f"generated from {urdf_path}"


def reset_to_keyframe(mujoco, model, data, key_name: str) -> None:
    """MuJoCo data를 keyframe으로 초기화한다."""
    if not key_name:
        mujoco.mj_forward(model, data)
        return
    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, key_name)
    if key_id < 0:
        raise RuntimeError(f"MuJoCo keyframe {key_name!r} not found")
    mujoco.mj_resetDataKeyframe(model, data, key_id)
    if model.nu == model.nq:
        data.ctrl[:] = data.qpos[:]
    mujoco.mj_forward(model, data)


def validate_model(model) -> None:
    """이 receiver가 기대하는 dual-arm actuator 모델인지 확인한다."""
    if model.nq < 12 or model.nu < 12:
        raise RuntimeError(f"MuJoCo model must have at least 12 qpos and 12 actuators; got nq={model.nq}, nu={model.nu}")


def hide_xml_preview_geoms(model, mujoco) -> None:
    """actuated XML에 남아 있는 preview-only marker geoms를 숨긴다."""
    for geom_id in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
        if name is not None and name.startswith("robot_base_from_right_tcp"):
            model.geom_rgba[geom_id, 3] = 0.0


def body_pose_with_local_offset(data, body_id_value: int, local_offset: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """body pose에 local offset을 적용한 world pose를 반환한다."""
    pos, rot = body_world_pose(data, body_id_value)
    return pos + rot @ np.asarray(local_offset, dtype=float), rot


def draw_receiver_markers(
    scene,
    mujoco,
    data,
    origin_radius: float,
    left_origin_world: np.ndarray,
    right_origin_world: np.ndarray,
    left_ee_body_id: int,
    left_ee_offset: np.ndarray,
    right_ee_body_id: int,
    right_ee_offset: np.ndarray,
    left_target_pos: np.ndarray | None,
    left_target_rot: np.ndarray | None,
    right_target_pos: np.ndarray | None,
    right_target_rot: np.ndarray | None,
    target_radius: float,
) -> None:
    """IK receiver viewer에 world/base/current EE/target EE marker를 그린다."""
    scene.ngeom = 0
    add_world_axes(scene, mujoco, origin_radius)
    add_sphere(scene, mujoco, left_origin_world, origin_radius, (0.0, 0.45, 0.0, 1.0))
    add_sphere(scene, mujoco, right_origin_world, origin_radius, (0.0, 0.12, 0.65, 1.0))

    left_ee_pos, left_ee_rot = body_pose_with_local_offset(data, left_ee_body_id, left_ee_offset)
    right_ee_pos, right_ee_rot = body_pose_with_local_offset(data, right_ee_body_id, right_ee_offset)
    add_sphere(scene, mujoco, left_ee_pos, target_radius * 0.65, (1.0, 0.55, 0.0, 1.0))
    add_sphere(scene, mujoco, right_ee_pos, target_radius * 0.65, (0.75, 0.1, 1.0, 1.0))
    add_pose_axes(scene, mujoco, left_ee_pos, left_ee_rot, YOR_EE_AXIS_LENGTH, YOR_EE_AXIS_WIDTH, 0.7)
    add_pose_axes(scene, mujoco, right_ee_pos, right_ee_rot, YOR_EE_AXIS_LENGTH, YOR_EE_AXIS_WIDTH, 0.7)

    if left_target_pos is not None:
        add_sphere(scene, mujoco, left_target_pos, target_radius, (0.1, 1.0, 0.1, 1.0))
        if left_target_rot is not None:
            add_pose_axes(scene, mujoco, left_target_pos, left_target_rot, EE_AXIS_LENGTH, EE_AXIS_WIDTH, 1.0)
    if right_target_pos is not None:
        add_sphere(scene, mujoco, right_target_pos, target_radius, (0.1, 0.35, 1.0, 1.0))
        if right_target_rot is not None:
            add_pose_axes(scene, mujoco, right_target_pos, right_target_rot, EE_AXIS_LENGTH, EE_AXIS_WIDTH, 1.0)


def print_status(
    received: int,
    meta: dict,
    left_q: np.ndarray,
    right_q: np.ndarray,
    info: dict,
    *,
    pre_left_q: np.ndarray | None = None,
    pre_right_q: np.ndarray | None = None,
    applied_left_q: np.ndarray | None = None,
    applied_right_q: np.ndarray | None = None,
) -> None:
    """현재 IK/MuJoCo 적용 상태를 출력한다."""
    left_info = info.get("left_info", {})
    right_info = info.get("right_info", {})
    print(
        f"[{received}] seq={meta.get('seq')} ee_frame={meta.get('ee_frame')} "
        f"left_success={left_info.get('success')} right_success={right_info.get('success')} "
        f"left_err={left_info.get('pos_err')} right_err={right_info.get('pos_err')}"
    )
    if pre_left_q is not None and pre_right_q is not None:
        print(f"    pre_ik qpos right={np.round(pre_right_q, 4).tolist()}")
        print(f"    pre_ik qpos left ={np.round(pre_left_q, 4).tolist()}")
    print(f"    ik_result right={np.round(right_q, 4).tolist()}")
    print(f"    ik_result left ={np.round(left_q, 4).tolist()}")
    if applied_left_q is not None and applied_right_q is not None:
        print(f"    applied ctrl right={np.round(applied_right_q, 4).tolist()}")
        print(f"    applied ctrl left ={np.round(applied_left_q, 4).tolist()}")


def update_can_feedback(msg, state: dict[str, list[float | None]], now: float) -> None:
    """Piper high-speed motor feedback frame 하나를 joint state에 반영한다."""
    joint = msg.arbitration_id - PIPER_HIGH_SPEED_BASE_ID
    if not (0 <= joint < PIPER_JOINTS and len(msg.data) >= 8):
        return

    data = bytes(msg.data)
    state["dq"][joint] = _i16_be(data, 0) / 1000.0
    state["current"][joint] = _u16_be(data, 2) / 1000.0
    state["q"][joint] = _i32_be(data, 4) / 1000.0
    state["last_rx"][joint] = now


def all_joint_values(values: list[float | None]) -> np.ndarray | None:
    """모든 joint 값이 들어왔으면 ndarray로 반환한다."""
    if any(value is None for value in values):
        return None
    return np.asarray(values, dtype=float)


def stale_joint_names(last_rx: list[float | None], now: float, stale_s: float) -> list[str]:
    """stale 또는 아직 못 받은 joint 이름을 반환한다."""
    return [
        f"j{index + 1}"
        for index, stamp in enumerate(last_rx)
        if stamp is None or (now - stamp) > stale_s
    ]


class CanJointReader:
    """양팔 raw SocketCAN joint feedback reader."""

    def __init__(self, can_module, left_channel: str, right_channel: str, stale_s: float):
        self.stale_s = stale_s
        self.buses = {
            "left": self._open_bus(can_module, left_channel),
            "right": self._open_bus(can_module, right_channel),
        }
        self.states = {
            "left": self._empty_state(),
            "right": self._empty_state(),
        }

    @staticmethod
    def _empty_state() -> dict[str, list[float | None]]:
        return {
            "q": [None] * PIPER_JOINTS,
            "dq": [None] * PIPER_JOINTS,
            "current": [None] * PIPER_JOINTS,
            "last_rx": [None] * PIPER_JOINTS,
        }

    @staticmethod
    def _open_bus(can_module, channel: str):
        validate_can_interface(channel)
        return can_module.Bus(interface="socketcan", channel=channel, receive_own_messages=False)

    def poll(self) -> None:
        """각 CAN bus에 쌓인 feedback frame을 모두 비운다."""
        for side, bus in self.buses.items():
            while True:
                msg = bus.recv(timeout=0.0)
                if msg is None:
                    break
                update_can_feedback(msg, self.states[side], time.monotonic())

    def q(self, side: str) -> np.ndarray | None:
        """side의 6축 joint feedback(rad)을 반환한다."""
        return all_joint_values(self.states[side]["q"])

    def stale(self, side: str, now: float) -> list[str]:
        """side에서 stale인 joint 목록을 반환한다."""
        return stale_joint_names(self.states[side]["last_rx"], now, self.stale_s)

    def shutdown(self) -> None:
        """CAN bus를 닫는다."""
        for bus in self.buses.values():
            bus.shutdown()


def print_can_status(frame: int, reader: CanJointReader, left_q: np.ndarray | None, right_q: np.ndarray | None) -> None:
    """CAN viewer 상태를 출력한다."""
    now = time.monotonic()
    left_stale = reader.stale("left", now)
    right_stale = reader.stale("right", now)
    print(f"[can {frame}] left_stale={left_stale or 'none'} right_stale={right_stale or 'none'}")
    if left_q is not None:
        print(f"    left  q(rad)={np.round(left_q, 4).tolist()} q(deg)={np.round(np.rad2deg(left_q), 2).tolist()}")
    if right_q is not None:
        print(f"    right q(rad)={np.round(right_q, 4).tolist()} q(deg)={np.round(np.rad2deg(right_q), 2).tolist()}")


def run_can_joint_view(args: argparse.Namespace) -> int:
    """CAN feedback joint pose와 ZMQ target pose를 MuJoCo viewer에 실시간 표시한다."""
    try:
        import can
    except ImportError:
        print("python-can is not installed. Run this from the rcv_yor environment or install python-can.", file=sys.stderr)
        return 1
    try:
        import zmq
    except ImportError:
        print("pyzmq is not installed. Install it with: python -m pip install pyzmq", file=sys.stderr)
        return 1
    try:
        import mujoco
        import mujoco.viewer
    except ImportError:
        print("mujoco is not installed. Install it with: python -m pip install mujoco", file=sys.stderr)
        return 1

    try:
        model, model_source = load_mujoco_model(mujoco, args.model, args.urdf)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Failed to load MuJoCo model: {exc}", file=sys.stderr)
        return 1
    validate_model(model)
    hide_xml_preview_geoms(model, mujoco)
    data = mujoco.MjData(model)
    reset_to_keyframe(mujoco, model, data, args.keyframe)
    joint_map = make_sim_joint_map(model, mujoco)
    print_sim_joint_map(joint_map)
    hold_current_qpos(data, joint_map)
    mujoco.mj_forward(model, data)
    solver = make_ik_solver(args.ik_backend, args.urdf)
    if args.warmup_ik and args.ik_backend == "pyroki":
        print("Warming up PyRoki IK before launching MuJoCo viewer...")
        warmup_ik_solver(solver, data, joint_map)
        print("PyRoki IK warm-up done.")
    left_base_frame = base_frame(model, mujoco, args.urdf, "left_base_link", "left_link1", "left_joint1")
    right_base_frame = base_frame(model, mujoco, args.urdf, "right_base_link", "right_link1", "right_joint1")
    left_origin_world = world_pos_from_base(data, left_base_frame, np.zeros(3))
    right_origin_world = world_pos_from_base(data, right_base_frame, np.zeros(3))
    left_tcp_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_tcp")
    right_tcp_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_tcp")
    left_ee_body_id = left_tcp_body_id if left_tcp_body_id >= 0 else body_id(model, mujoco, "left_link6")
    right_ee_body_id = right_tcp_body_id if right_tcp_body_id >= 0 else body_id(model, mujoco, "right_link6")
    left_ee_offset = np.zeros(3, dtype=float) if left_tcp_body_id >= 0 else LEFT_TCP_OFFSET
    right_ee_offset = np.zeros(3, dtype=float) if right_tcp_body_id >= 0 else RIGHT_TCP_OFFSET
    origin_radius = args.marker_radius * 0.5

    reader = CanJointReader(
        can,
        left_channel=args.left_can,
        right_channel=args.right_can,
        stale_s=args.stale_ms / 1000.0,
    )

    endpoint = f"tcp://{args.host}:{args.port}"
    context = zmq.Context.instance()
    socket = context.socket(zmq.SUB)
    socket.setsockopt(zmq.RCVHWM, 1)
    socket.setsockopt(zmq.RCVTIMEO, args.timeout_ms)
    socket.setsockopt_string(zmq.SUBSCRIBE, "")
    socket.connect(endpoint)

    print(f"CAN joint viewer: left={args.left_can} right={args.right_can}")
    print(f"ZMQ target viewer connected SUB to {endpoint}")
    print(f"Loaded MuJoCo model: {model_source}")
    print(f"IK backend: {args.ik_backend}")
    print(f"Loaded IK URDF: {args.urdf}")
    print("CAN source: raw Piper high-speed feedback 0x251..0x256")
    print("Read-only: no torque enable, disable, or motion command is sent.")
    print("MuJoCo qpos order: right_joint1..6, left_joint1..6")
    print("Target EE: left=green, right=blue. YOR/CAN EE: left=orange, right=purple.")
    if args.no_zmq_overlay:
        print("ZMQ overlay: disabled")
    else:
        print("ZMQ overlay: enabled; latest pos/quat/buttons are shown in the viewer.")

    frame = 0
    zmq_received = 0
    left_target_pos = None
    left_target_rot = None
    right_target_pos = None
    right_target_rot = None
    last_meta = None
    last_rx_time = None
    rx_period_ms = None
    zmq_status = "waiting"
    next_step_time = time.time()
    next_overlay_time = 0.0
    overlay_cleared = False
    step_dt = 1.0 / args.sim_hz
    try:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            while viewer.is_running() and (args.count <= 0 or frame < args.count):
                parts = recv_latest_multipart(socket, zmq)

                if parts:
                    zmq_received += 1
                    rx_time = time.monotonic()
                    if last_rx_time is not None:
                        rx_period_ms = (rx_time - last_rx_time) * 1000.0
                    last_rx_time = rx_time
                    try:
                        meta = json.loads(parts[0].decode("utf-8"))
                        last_meta = meta
                        left_target_pos, left_target_rot, right_target_pos, right_target_rot = solver_free_zmq_world_markers(
                            meta,
                            args.quat_order,
                        )
                        zmq_status = "visualizing"
                    except (json.JSONDecodeError, ValueError, RuntimeError) as exc:
                        zmq_status = f"skipped: {exc}"
                        print(f"[zmq {zmq_received}] skipped frame: {exc}", file=sys.stderr)

                reader.poll()
                left_q = reader.q("left")
                right_q = reader.q("right")
                if left_q is not None and right_q is not None:
                    apply_measured_joints(mujoco, model, data, joint_map, left_q, right_q)

                now = time.time()
                if now >= next_step_time:
                    frame += 1
                    if frame == 1 or frame % args.print_every == 0:
                        print_can_status(frame, reader, left_q, right_q)
                    with viewer.lock():
                        draw_receiver_markers(
                            viewer.user_scn,
                            mujoco,
                            data,
                            origin_radius,
                            left_origin_world,
                            right_origin_world,
                            left_ee_body_id,
                            left_ee_offset,
                            right_ee_body_id,
                            right_ee_offset,
                            left_target_pos,
                            left_target_rot,
                            right_target_pos,
                            right_target_rot,
                            args.marker_radius,
                        )
                        if args.no_zmq_overlay:
                            if not overlay_cleared:
                                viewer.clear_texts()
                                overlay_cleared = True
                        else:
                            overlay_cleared = False
                            update_overlay, next_overlay_time = should_update_overlay(
                                next_overlay_time,
                                args.overlay_hz,
                            )
                            if update_overlay:
                                viewer.set_texts(
                                    build_zmq_overlay_texts(
                                        mujoco,
                                        last_meta,
                                        zmq_received,
                                        last_rx_time,
                                        rx_period_ms,
                                        zmq_status,
                                        False,
                                        args.squeeze_threshold,
                                    )
                                )
                    viewer.sync()
                    next_step_time = now + step_dt
                else:
                    time.sleep(min(step_dt, next_step_time - now))
    except Exception as exc:
        print(f"MuJoCo CAN viewer loop crashed: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
    finally:
        reader.shutdown()

    print("MuJoCo CAN viewer loop ended.")
    return 0


def main() -> int:
    """ZMQ receiver, IK solver, MuJoCo 적용 루프를 실행한다."""
    args = parse_args()
    if args.timeout_ms <= 0:
        print("--timeout-ms must be > 0", file=sys.stderr)
        return 2
    if args.count < 0:
        print("--count must be >= 0", file=sys.stderr)
        return 2
    if args.print_every <= 0:
        print("--print-every must be > 0", file=sys.stderr)
        return 2
    if args.sim_hz <= 0:
        print("--sim-hz must be > 0", file=sys.stderr)
        return 2
    if args.marker_radius <= 0:
        print("--marker-radius must be > 0", file=sys.stderr)
        return 2
    if not 0.0 <= args.squeeze_threshold <= 1.0:
        print("--squeeze-threshold must be between 0 and 1", file=sys.stderr)
        return 2
    if args.start_max_ee_pos_delta <= 0:
        print("--start-max-ee-pos-delta must be > 0", file=sys.stderr)
        return 2
    if args.max_ik_pos_err <= 0:
        print("--max-ik-pos-err must be > 0", file=sys.stderr)
        return 2
    if args.start_max_ik_pos_err < args.max_ik_pos_err:
        print("--start-max-ik-pos-err must be >= --max-ik-pos-err", file=sys.stderr)
        return 2
    if args.start_joint_target_step <= 0:
        print("--start-joint-target-step must be > 0", file=sys.stderr)
        return 2
    if args.overlay_hz < 0:
        print("--overlay-hz must be >= 0", file=sys.stderr)
        return 2
    if args.stale_ms <= 0:
        print("--stale-ms must be > 0", file=sys.stderr)
        return 2

    if args.mode == "can":
        return run_can_joint_view(args)

    try:
        import zmq
    except ImportError:
        print("pyzmq is not installed. Install it with: python -m pip install pyzmq", file=sys.stderr)
        return 1
    try:
        import mujoco
        import mujoco.viewer
    except ImportError:
        print("mujoco is not installed. Install it with: python -m pip install mujoco", file=sys.stderr)
        return 1

    try:
        model, model_source = load_mujoco_model(mujoco, args.model, args.urdf)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Failed to load MuJoCo model: {exc}", file=sys.stderr)
        return 1
    validate_model(model)
    hide_xml_preview_geoms(model, mujoco)
    data = mujoco.MjData(model)
    reset_to_keyframe(mujoco, model, data, args.keyframe)
    joint_map = make_sim_joint_map(model, mujoco)
    print_sim_joint_map(joint_map)
    hold_current_qpos(data, joint_map)
    mujoco.mj_forward(model, data)
    solver = make_ik_solver(args.ik_backend, args.urdf)
    if args.warmup_ik and args.ik_backend == "pyroki":
        print("Warming up PyRoki IK before launching MuJoCo viewer...")
        warmup_ik_solver(solver, data, joint_map)
        print("PyRoki IK warm-up done.")
    left_base_frame = base_frame(model, mujoco, args.urdf, "left_base_link", "left_link1", "left_joint1")
    right_base_frame = base_frame(model, mujoco, args.urdf, "right_base_link", "right_link1", "right_joint1")
    left_origin_world = world_pos_from_base(data, left_base_frame, np.zeros(3))
    right_origin_world = world_pos_from_base(data, right_base_frame, np.zeros(3))
    left_tcp_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_tcp")
    right_tcp_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_tcp")
    left_ee_body_id = left_tcp_body_id if left_tcp_body_id >= 0 else body_id(model, mujoco, "left_link6")
    right_ee_body_id = right_tcp_body_id if right_tcp_body_id >= 0 else body_id(model, mujoco, "right_link6")
    left_ee_offset = np.zeros(3, dtype=float) if left_tcp_body_id >= 0 else LEFT_TCP_OFFSET
    right_ee_offset = np.zeros(3, dtype=float) if right_tcp_body_id >= 0 else RIGHT_TCP_OFFSET
    origin_radius = args.marker_radius * 0.5

    endpoint = f"tcp://{args.host}:{args.port}"
    context = zmq.Context.instance()
    socket = context.socket(zmq.SUB)
    socket.setsockopt(zmq.RCVHWM, 1)
    socket.setsockopt(zmq.RCVTIMEO, args.timeout_ms)
    socket.setsockopt_string(zmq.SUBSCRIBE, "")
    socket.connect(endpoint)

    print(f"zmq_receiver connected SUB to {endpoint}")
    print(f"Loaded MuJoCo model: {model_source}")
    print(f"IK backend: {args.ik_backend}")
    print(f"Loaded IK URDF: {args.urdf}")
    print("MuJoCo ctrl order: right_joint1..6, left_joint1..6")
    print("Supported ee_frame: arm_base, robot_base")
    print("Target EE: left=green, right=blue. YOR EE: left=orange, right=purple.")
    if args.no_zmq_overlay:
        print("ZMQ overlay: disabled")
    else:
        print("ZMQ overlay: enabled; latest pos/quat/buttons are shown in the viewer.")
    if args.manual_gui_control:
        print("Manual GUI control: enabled; ZMQ targets are visualized but IK/data.ctrl is not overwritten.")
    if args.no_sim_step:
        print("Simulation stepping: disabled; using mj_forward only.")
    if args.no_require_squeeze:
        print("Squeeze gate: disabled")
    else:
        print("Squeeze gate: enabled; teleop applies only while both hand triggers are pressed.")
    if args.allow_analog_squeeze:
        print("Squeeze analog fallback: enabled")
    else:
        print("Squeeze analog fallback: disabled; requires hand_trigger_pressed=True")
    print(f"Start gate: current EE must be within {args.start_max_ee_pos_delta:.3f} m of target EE.")
    print(f"IK gate: IK success must be true and position error <= {args.max_ik_pos_err:.3f} m.")
    print(
        f"Start IK gate: initial/settling IK position error <= {args.start_max_ik_pos_err:.3f} m; "
        f"joint target step <= {args.start_joint_target_step:.3f} rad/frame."
    )

    received = 0
    left_target_pos = None
    left_target_rot = None
    right_target_pos = None
    right_target_rot = None
    teleop_active = False
    last_meta = None
    last_rx_time = None
    rx_period_ms = None
    zmq_status = "waiting"
    teleop_settling = False
    next_step_time = time.time()
    next_overlay_time = 0.0
    overlay_cleared = False
    step_dt = 1.0 / args.sim_hz
    try:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            while viewer.is_running() and (args.count <= 0 or received < args.count):
                parts = recv_latest_multipart(socket, zmq)

                if parts:
                    received += 1
                    rx_time = time.monotonic()
                    if last_rx_time is not None:
                        rx_period_ms = (rx_time - last_rx_time) * 1000.0
                    last_rx_time = rx_time
                    try:
                        meta = json.loads(parts[0].decode("utf-8"))
                        last_meta = meta
                        squeezes_ok = args.no_require_squeeze or both_squeezes_pressed(
                            meta,
                            args.squeeze_threshold,
                            allow_analog=args.allow_analog_squeeze,
                        )
                        left_target_pos, left_target_rot, right_target_pos, right_target_rot = solver_free_zmq_world_markers(
                            meta,
                            args.quat_order,
                        )

                        apply_ik_target = squeezes_ok
                        zmq_status = "received"
                        if args.manual_gui_control:
                            apply_ik_target = False
                            zmq_status = "manual gui control"
                        if (
                            not args.manual_gui_control
                            and not args.no_require_squeeze
                            and not squeezes_ok
                        ):
                            hold_current_qpos(data, joint_map)
                            stop_sim_motion(data)
                            reset_solver_to_qpos(solver, data, joint_map)
                            if teleop_active:
                                print(f"[{received}] squeeze released; teleop paused and current qpos held")
                            teleop_active = False
                            teleop_settling = False
                            if received == 1 or received % args.print_every == 0:
                                print(f"[{received}] waiting for both squeezes; IK/MuJoCo target not updated")
                            zmq_status = "waiting squeeze"
                            apply_ik_target = False
    
                        if apply_ik_target:
                            start_ready_err = None
                            left_target_pos, left_target_rot, right_target_pos, right_target_rot = target_markers_for_start_gate(
                                solver,
                                meta,
                                args.quat_order,
                            )
                            if not teleop_active:
                                if left_target_pos is None or right_target_pos is None:
                                    hold_current_qpos(data, joint_map)
                                    stop_sim_motion(data)
                                    if received == 1 or received % args.print_every == 0:
                                        print(f"[{received}] waiting for target EE position before teleop start")
                                    zmq_status = "waiting target"
                                    apply_ik_target = False
                                else:
                                    left_ee_pos, _left_ee_rot = body_pose_with_local_offset(
                                        data,
                                        left_ee_body_id,
                                        left_ee_offset,
                                    )
                                    right_ee_pos, _right_ee_rot = body_pose_with_local_offset(
                                        data,
                                        right_ee_body_id,
                                        right_ee_offset,
                                    )
                                    close_enough, max_start_err = ee_targets_close(
                                        left_ee_pos,
                                        right_ee_pos,
                                        left_target_pos,
                                        right_target_pos,
                                        args.start_max_ee_pos_delta,
                                    )
                                    if not close_enough:
                                        hold_current_qpos(data, joint_map)
                                        stop_sim_motion(data)
                                        if received == 1 or received % args.print_every == 0:
                                            print(
                                                f"[{received}] waiting for close start; "
                                                f"max_ee_pos_delta={max_start_err:.3f} m "
                                                f"> {args.start_max_ee_pos_delta:.3f} m"
                                            )
                                        zmq_status = f"start delta {max_start_err:.3f} m"
                                        apply_ik_target = False
                                    else:
                                        start_ready_err = max_start_err
                            if apply_ik_target:
                                settling_gate = (not teleop_active) or teleop_settling
                                ik_err_threshold = args.start_max_ik_pos_err if settling_gate else args.max_ik_pos_err
                                pre_left_q, pre_right_q = current_arm_q(data, joint_map)
                                left_q, right_q, info = solve_pose_frame(
                                    solver,
                                    meta,
                                    data,
                                    joint_map,
                                    args.quat_order,
                                    require_squeeze=not args.no_require_squeeze,
                                    squeeze_threshold=args.squeeze_threshold,
                                    allow_analog_squeeze=args.allow_analog_squeeze,
                                )
                                ik_ok, left_ik_err, right_ik_err, left_success, right_success = ik_result_ok(
                                    info,
                                    ik_err_threshold,
                                    require_success=False,
                                )
                                if not ik_ok:
                                    if teleop_settling and teleop_active:
                                        zmq_status = "settling IK rejected; keeping previous target"
                                    else:
                                        hold_current_qpos(data, joint_map)
                                        stop_sim_motion(data)
                                        reset_solver_to_qpos(solver, data, joint_map)
                                        if teleop_active:
                                            print(f"[{received}] IK result rejected; teleop paused and current qpos held")
                                        teleop_active = False
                                        teleop_settling = False
                                        zmq_status = "IK rejected"
                                    if received == 1 or received % args.print_every == 0:
                                        print(
                                            f"[{received}] IK result rejected; "
                                            f"left_success={left_success} right_success={right_success} "
                                            f"left_err={left_ik_err:.3f}m right_err={right_ik_err:.3f}m "
                                            f"> {ik_err_threshold:.3f}m"
                                        )
                                        print_status(
                                            received,
                                            meta,
                                            left_q,
                                            right_q,
                                            info,
                                            pre_left_q=pre_left_q,
                                            pre_right_q=pre_right_q,
                                        )
                                else:
                                    left_target_pos, left_target_rot, right_target_pos, right_target_rot = target_world_markers(
                                        meta,
                                        info,
                                        args.quat_order,
                                    )
                                    if settling_gate:
                                        apply_joint_targets_limited(
                                            data,
                                            joint_map,
                                            left_q,
                                            right_q,
                                            args.start_joint_target_step,
                                        )
                                    else:
                                        apply_joint_targets(data, joint_map, left_q, right_q)
                                    applied_left_q = np.asarray(data.ctrl[joint_map.left_ctrl], dtype=float).copy()
                                    applied_right_q = np.asarray(data.ctrl[joint_map.right_ctrl], dtype=float).copy()
                                    remaining_joint_delta = max(
                                        float(np.max(np.abs(np.asarray(left_q, dtype=float) - applied_left_q))),
                                        float(np.max(np.abs(np.asarray(right_q, dtype=float) - applied_right_q))),
                                    )
                                    if not teleop_active:
                                        teleop_active = True
                                        teleop_settling = True
                                        if start_ready_err is not None:
                                            print(
                                                f"[{received}] teleop settling started; "
                                                f"max_ee_pos_delta={start_ready_err:.3f} m "
                                                f"ik_err={max(left_ik_err, right_ik_err):.3f} m"
                                            )
                                        else:
                                            print(f"[{received}] teleop settling resumed")
                                    if (
                                        teleop_settling
                                        and max(left_ik_err, right_ik_err) <= args.max_ik_pos_err
                                        and remaining_joint_delta <= args.start_joint_target_step
                                    ):
                                        teleop_settling = False
                                        print(
                                            f"[{received}] teleop settled; "
                                            f"ik_err={max(left_ik_err, right_ik_err):.3f} m "
                                            f"joint_delta={remaining_joint_delta:.3f} rad"
                                        )
                                    zmq_status = "teleop active"
                                    if received == 1 or received % args.print_every == 0:
                                        print_status(
                                            received,
                                            meta,
                                            left_q,
                                            right_q,
                                            info,
                                            pre_left_q=pre_left_q,
                                            pre_right_q=pre_right_q,
                                            applied_left_q=applied_left_q,
                                            applied_right_q=applied_right_q,
                                        )
                    except (json.JSONDecodeError, ValueError, RuntimeError) as exc:
                        zmq_status = f"skipped: {exc}"
                        print(f"[{received}] skipped frame: {exc}", file=sys.stderr)
    
                now = time.time()
                if now >= next_step_time:
                    inactive_squeeze_wait = not teleop_active and not args.manual_gui_control and not args.no_require_squeeze
                    if inactive_squeeze_wait:
                        hold_current_qpos(data, joint_map)
                    if args.no_sim_step or inactive_squeeze_wait or teleop_settling:
                        mujoco.mj_forward(model, data)
                    else:
                        mujoco.mj_step(model, data)
                    with viewer.lock():
                        draw_receiver_markers(
                            viewer.user_scn,
                            mujoco,
                            data,
                            origin_radius,
                            left_origin_world,
                            right_origin_world,
                            left_ee_body_id,
                            left_ee_offset,
                            right_ee_body_id,
                            right_ee_offset,
                            left_target_pos,
                            left_target_rot,
                            right_target_pos,
                            right_target_rot,
                            args.marker_radius,
                        )
                        if args.no_zmq_overlay:
                            if not overlay_cleared:
                                viewer.clear_texts()
                                overlay_cleared = True
                        else:
                            overlay_cleared = False
                            update_overlay, next_overlay_time = should_update_overlay(
                                next_overlay_time,
                                args.overlay_hz,
                            )
                            if update_overlay:
                                viewer.set_texts(
                                    build_zmq_overlay_texts(
                                        mujoco,
                                        last_meta,
                                        received,
                                        last_rx_time,
                                        rx_period_ms,
                                        zmq_status,
                                        teleop_active,
                                        args.squeeze_threshold,
                                    )
                                )
                    viewer.sync()
                    next_step_time = now + step_dt
                else:
                    time.sleep(min(step_dt, next_step_time - now))

    except Exception as exc:
        print(f"MuJoCo viewer loop crashed: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
    print("MuJoCo viewer loop ended.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
