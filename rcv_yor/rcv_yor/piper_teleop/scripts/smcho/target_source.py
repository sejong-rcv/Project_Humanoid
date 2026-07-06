"""Target frame sources and ZMQ/replay pose parsing for smcho teleop."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from rcv_yor.piper_teleop.scripts.smcho.pinocchio_ik_solver import _quat_to_rot
from rcv_yor.piper_teleop.scripts.smcho.diagnostics import (
    TRAJECTORY_OUTPUT_DIR,
    output_path_for,
    rot_to_rpy,
)


DEFAULT_REPLAY_DROP_STALE_FRAMES = True


@dataclass
class TargetFrame:
    """One processed source frame with parsed teleop target information."""

    received: int
    processed: int
    source_index: int
    source_frames: int
    replay_dropped: int
    meta: dict[str, Any]
    seq: int | None
    seq_gap: int | None
    ee_frame: str
    squeezes_ok: bool
    target_poses: tuple[np.ndarray, np.ndarray] | None
    left_target_pos: np.ndarray | None
    right_target_pos: np.ndarray | None
    valid_pose: bool
    stage_ms: dict[str, float]
    replay_record: dict[str, Any] | None = None
    record_index: int | None = None


def pose_from_meta(meta: dict, side: str) -> tuple[np.ndarray, np.ndarray] | None:
    """Read a side's pos/quat from a ZMQ meta payload."""
    pose = meta.get(side)
    if not isinstance(pose, dict):
        return None
    pos = pose.get("pos")
    quat = pose.get("quat")
    if pos is None or quat is None or len(pos) != 3 or len(quat) != 4:
        return None
    return np.asarray(pos, dtype=float), np.asarray(quat, dtype=float)


def squeeze_pressed(meta: dict, side: str, threshold: float, *, allow_analog: bool = False) -> bool:
    """Return whether one hand trigger is pressed."""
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
    """Return True only when both left/right hand triggers are pressed."""
    return squeeze_pressed(meta, "left", threshold, allow_analog=allow_analog) and squeeze_pressed(
        meta,
        "right",
        threshold,
        allow_analog=allow_analog,
    )


def pose_to_root_6d(pos: np.ndarray, quat: np.ndarray, quat_order: str) -> np.ndarray:
    """Convert a root/robot_base [pos, quat] pair to solver [pos, rpy]."""
    rot = _quat_to_rot(quat, quat_order)
    rpy = rot_to_rpy(rot)
    return np.concatenate((np.asarray(pos, dtype=float), np.asarray(rpy, dtype=float)))


def ee_frame_from_meta(meta: dict, default_ee_frame: str) -> str:
    """Read the EE frame from meta, falling back to the configured default."""
    ee_frame = meta.get("ee_frame", default_ee_frame)
    if ee_frame in (None, ""):
        return default_ee_frame
    return str(ee_frame)


def target_robot_base_poses(
    solver,
    meta: dict,
    quat_order: str,
    default_ee_frame: str,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Convert a ZMQ meta payload to left/right robot_base target poses."""
    left = pose_from_meta(meta, "left")
    right = pose_from_meta(meta, "right")
    if left is None or right is None:
        return None

    ee_frame = ee_frame_from_meta(meta, default_ee_frame)
    if ee_frame == "arm_base":
        return (
            solver.left.base_pose_to_world_pose(left[0], left[1], quat_order=quat_order),
            solver.right.base_pose_to_world_pose(right[0], right[1], quat_order=quat_order),
        )
    if ee_frame == "robot_base":
        return (
            pose_to_root_6d(left[0], left[1], quat_order),
            pose_to_root_6d(right[0], right[1], quat_order),
        )
    return None


def load_replay_records(path: Path) -> list[dict[str, Any]]:
    """Load an NPY replay trajectory into a list of dict records."""
    records = np.load(path, allow_pickle=True)
    out: list[dict[str, Any]] = []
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
    replay_records: list[dict[str, Any]],
    replay_index: int,
    replay_started_at: float,
    replay_rate: float,
) -> tuple[dict[str, Any], int, int]:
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


def feedback_q_from_replay_record(record: dict[str, Any]) -> tuple[np.ndarray, np.ndarray] | None:
    """Extract recorded robot feedback q seed from a trajectory record."""
    left_q = record.get("left_q_feedback")
    right_q = record.get("right_q_feedback")
    if left_q is None or right_q is None:
        return None
    left_q = np.asarray(left_q, dtype=float)
    right_q = np.asarray(right_q, dtype=float)
    if left_q.shape != (6,) or right_q.shape != (6,):
        return None
    return left_q, right_q


class TargetSource:
    """Unified source for live ZMQ and replayed target EE frames."""

    def __init__(
        self,
        *,
        host: str,
        port: int,
        timeout_ms: int,
        replay_trajectory: Path | None,
        replay_rate: float,
        solver=None,
        quat_order: str = "xyzw",
        default_ee_frame: str = "robot_base",
        squeeze_threshold: float = 0.8,
        allow_analog_squeeze: bool = False,
        require_squeeze: bool = True,
        record_trajectory: Path | None = None,
        label: str = "target_source",
    ) -> None:
        self.host = host
        self.port = int(port)
        self.timeout_ms = int(timeout_ms)
        self.replay_trajectory = replay_trajectory
        self.replay_rate = float(replay_rate)
        self.solver = solver
        self.quat_order = quat_order
        self.default_ee_frame = default_ee_frame
        self.squeeze_threshold = float(squeeze_threshold)
        self.allow_analog_squeeze = bool(allow_analog_squeeze)
        self.require_squeeze = bool(require_squeeze)
        self.record_trajectory = (
            output_path_for(record_trajectory, TRAJECTORY_OUTPUT_DIR, ".npy")
            if record_trajectory is not None
            else None
        )
        self.label = label

        self.socket = None
        self.context = None
        self.zmq = None
        self.replay_records: list[dict[str, Any]] | None = None
        self.replay_index = 0
        self.replay_dropped_total = 0
        self.replay_started_at = time.monotonic()
        self.processed = 0
        self.source_frames_seen = 0
        self.last_seq: int | None = None
        self.trajectory_records: list[dict[str, Any]] = []
        self.record_started_at = time.monotonic()

    @property
    def is_replay(self) -> bool:
        return self.replay_records is not None

    def start(self) -> None:
        """Open the live socket or load replay records."""
        self.replay_started_at = time.monotonic()
        self.record_started_at = time.monotonic()
        if self.replay_trajectory is None:
            import zmq

            self.zmq = zmq
            endpoint = f"tcp://{self.host}:{self.port}"
            self.context = zmq.Context.instance()
            self.socket = self.context.socket(zmq.SUB)
            self.socket.setsockopt(zmq.RCVHWM, 1)
            self.socket.setsockopt(zmq.RCVTIMEO, self.timeout_ms)
            self.socket.setsockopt_string(zmq.SUBSCRIBE, "")
            self.socket.connect(endpoint)
            print(f"{self.label} connected SUB to {endpoint}")
            return

        self.replay_records = load_replay_records(self.replay_trajectory)
        print(f"{self.label} replaying {len(self.replay_records)} frames from {self.replay_trajectory}")

    def next_frame(self) -> TargetFrame | None:
        """Return the latest parsed frame, None on live timeout, or raise StopIteration for replay EOF."""
        stage_ms: dict[str, float] = {}
        replay_record: dict[str, Any] | None = None
        replay_dropped = 0
        source_index = 0

        stage_start = time.perf_counter()
        if self.replay_records is None:
            try:
                parts = self.socket.recv_multipart()
            except Exception as exc:
                if exc.__class__.__name__ == "Again":
                    return None
                raise
            source_frames_this_loop = 1
            while True:
                try:
                    parts = self.socket.recv_multipart(flags=self.zmq.NOBLOCK)
                    source_frames_this_loop += 1
                except self.zmq.Again:
                    break
        else:
            if self.replay_index >= len(self.replay_records):
                raise StopIteration
            replay_record, self.replay_index, replay_dropped = select_realtime_replay_record(
                self.replay_records,
                self.replay_index,
                self.replay_started_at,
                self.replay_rate,
            )
            source_frames_this_loop = 1 + replay_dropped
            self.replay_dropped_total += replay_dropped
            source_index = self.replay_index - 1
            parts = [json.dumps(replay_record["meta"]).encode("utf-8")]
        stage_ms["drain"] = (time.perf_counter() - stage_start) * 1000.0

        stage_start = time.perf_counter()
        meta = json.loads(parts[0].decode("utf-8"))
        stage_ms["json"] = (time.perf_counter() - stage_start) * 1000.0

        self.processed += 1
        self.source_frames_seen += source_frames_this_loop
        if self.replay_records is None:
            source_index = self.source_frames_seen

        stage_start = time.perf_counter()
        seq = meta.get("seq")
        seq_gap = None
        if isinstance(seq, int):
            seq_gap = None if self.last_seq is None else seq - self.last_seq
            self.last_seq = seq
        stage_ms["seq"] = (time.perf_counter() - stage_start) * 1000.0

        target_poses = None
        if self.solver is not None:
            stage_start = time.perf_counter()
            target_poses = target_robot_base_poses(
                self.solver,
                meta,
                self.quat_order,
                self.default_ee_frame,
            )
            stage_ms["target_extract"] = (time.perf_counter() - stage_start) * 1000.0
        valid_pose = target_poses is not None if self.solver is not None else (
            pose_from_meta(meta, "left") is not None and pose_from_meta(meta, "right") is not None
        )
        left_target_pos = np.asarray(target_poses[0][:3], dtype=float) if target_poses is not None else None
        right_target_pos = np.asarray(target_poses[1][:3], dtype=float) if target_poses is not None else None

        stage_start = time.perf_counter()
        squeezes_ok = (not self.require_squeeze) or both_squeezes_pressed(
            meta,
            self.squeeze_threshold,
            allow_analog=self.allow_analog_squeeze,
        )
        stage_ms["squeeze"] = (time.perf_counter() - stage_start) * 1000.0

        record_index = None
        if self.record_trajectory is not None:
            stage_start = time.perf_counter()
            record_index = len(self.trajectory_records)
            self.trajectory_records.append(
                {
                    "t": time.monotonic() - self.record_started_at,
                    "received": self.processed,
                    "source_index": source_index,
                    "seq": seq,
                    "meta": meta,
                }
            )
            stage_ms["record"] = (time.perf_counter() - stage_start) * 1000.0

        return TargetFrame(
            received=self.source_frames_seen if self.replay_records is None else self.processed,
            processed=self.processed,
            source_index=source_index,
            source_frames=source_frames_this_loop,
            replay_dropped=replay_dropped,
            meta=meta,
            seq=seq,
            seq_gap=seq_gap,
            ee_frame=ee_frame_from_meta(meta, self.default_ee_frame),
            squeezes_ok=squeezes_ok,
            target_poses=target_poses,
            left_target_pos=left_target_pos,
            right_target_pos=right_target_pos,
            valid_pose=valid_pose,
            stage_ms=stage_ms,
            replay_record=replay_record,
            record_index=record_index,
        )

    def attach_feedback(self, frame: TargetFrame, left_q: np.ndarray, right_q: np.ndarray) -> None:
        """Attach feedback q to the trajectory record for a processed frame."""
        if frame.record_index is None:
            return
        self.trajectory_records[frame.record_index]["left_q_feedback"] = np.asarray(left_q, dtype=float).copy()
        self.trajectory_records[frame.record_index]["right_q_feedback"] = np.asarray(right_q, dtype=float).copy()

    def attach_ik_result(
        self,
        frame: TargetFrame,
        left_q_ik: np.ndarray,
        right_q_ik: np.ndarray,
        *,
        left_q_apply: np.ndarray | None = None,
        right_q_apply: np.ndarray | None = None,
        ik_time_ms: float | None = None,
    ) -> None:
        """Attach IK target q, and optionally the command q actually applied."""
        if frame.record_index is None:
            return
        record = self.trajectory_records[frame.record_index]
        record["left_q_ik"] = np.asarray(left_q_ik, dtype=float).copy()
        record["right_q_ik"] = np.asarray(right_q_ik, dtype=float).copy()
        if left_q_apply is not None:
            record["left_q_apply"] = np.asarray(left_q_apply, dtype=float).copy()
        if right_q_apply is not None:
            record["right_q_apply"] = np.asarray(right_q_apply, dtype=float).copy()
        if ik_time_ms is not None:
            record["ik_time_ms"] = float(ik_time_ms)

    def save_recording(self) -> None:
        """Save recorded trajectory frames, if recording was enabled."""
        if self.record_trajectory is None:
            return
        record_path = output_path_for(self.record_trajectory, TRAJECTORY_OUTPUT_DIR, ".npy")
        record_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(record_path, np.asarray(self.trajectory_records, dtype=object), allow_pickle=True)
        print(f"Saved trajectory record: {record_path} ({len(self.trajectory_records)} frames)")

    def close(self) -> None:
        """Close the live ZMQ socket, if any."""
        if self.socket is not None:
            self.socket.close(0)
            self.socket = None
