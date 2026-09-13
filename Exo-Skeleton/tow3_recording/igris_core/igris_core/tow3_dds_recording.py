"""Thread-safe, transport-independent TOW3 DDS episode recording.

The recorder owns files only.  DDS subscriptions and the controller WebSocket
belong to callers; WebSocket telemetry is used solely for the right-B toggle.
"""
from __future__ import annotations

import copy
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import threading
import time
from typing import Any
from uuid import uuid4

from .recording import JsonlRecorder


_JOINT_FIELDS = ("q", "dq", "tau_est", "status_bits")
_MOTOR_FIELDS = ("q", "dq", "tau_est", "temperature", "status_bits")
_IMU_FIELDS = {
    "quaternion": 4,
    "gyroscope": 3,
    "accelerometer": 3,
    "rpy": 3,
}
_LOSS_FIELDS = (
    "dropped_queue_full",
    "capture_errors",
    "serialization_errors",
    "write_errors",
    "flush_errors",
)


class _RejectedSample(ValueError):
    def __init__(self, reason: str, message: str):
        super().__init__(message)
        self.reason = reason


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _plain_finite(value: Any, path: str) -> Any:
    """Deep-copy JSON data while rejecting values JSONL cannot preserve."""

    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise _RejectedSample("nonfinite", f"{path} is non-finite")
        return value
    if isinstance(value, (list, tuple)):
        return [_plain_finite(item, f"{path}[]") for item in value]
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise _RejectedSample("malformed", f"{path} has a non-string key")
        return {key: _plain_finite(item, f"{path}.{key}") for key, item in value.items()}
    raise _RejectedSample("malformed", f"{path} is not a plain JSON value")


def _fixed_vector(value: Any, size: int, path: str) -> list[Any]:
    if not isinstance(value, (list, tuple)) or len(value) != size:
        raise _RejectedSample("malformed", f"{path} must contain {size} values")
    return [_plain_finite(item, f"{path}[]") for item in value]


def _normalise_header(sample: dict[str, Any]) -> dict[str, Any]:
    header = sample.get("source_header")
    if not isinstance(header, dict):
        raise _RejectedSample("malformed", "source_header must be a dictionary")
    sequence = header.get("sequence")
    timestamp = header.get("timestamp")
    frame_id = header.get("frame_id")
    if type(sequence) is not int:
        raise _RejectedSample("malformed", "source_header.sequence must be an integer")
    if not isinstance(timestamp, dict):
        raise _RejectedSample("malformed", "source_header.timestamp must be a dictionary")
    sec, nanosec = timestamp.get("sec"), timestamp.get("nanosec")
    if type(sec) is not int or type(nanosec) is not int or not 0 <= nanosec < 1_000_000_000:
        raise _RejectedSample("malformed", "source timestamp is invalid")
    if not isinstance(frame_id, str):
        raise _RejectedSample("malformed", "source_header.frame_id must be a string")
    return {
        "sequence": sequence,
        "timestamp": {"sec": sec, "nanosec": nanosec},
        "frame_id": frame_id,
    }


def _native_host_timestamp(sample: dict[str, Any], name: str) -> int:
    if name not in sample:
        raise _RejectedSample("missing_host_timestamp", f"{name} is required")
    value = sample.get(name)
    if type(value) is not int or value < 0:
        raise _RejectedSample("invalid_host_timestamp", f"{name} must be a non-negative integer")
    return value


def _normalise_sample(
    sample: Any,
) -> tuple[dict[str, Any], int, int, int, dict[str, Any]]:
    if not isinstance(sample, dict):
        raise _RejectedSample("malformed", "DDS sample must be a dictionary")
    header = _normalise_header(sample)
    host_monotonic_ns = _native_host_timestamp(sample, "host_receive_monotonic_ns")
    host_wall_ns = _native_host_timestamp(sample, "host_receive_wall_time_ns")
    dropped = sample.get("native_queue_dropped_total")
    if type(dropped) is not int or dropped < 0:
        raise _RejectedSample("malformed", "native_queue_dropped_total must be non-negative")
    data = sample.get("data")
    if not isinstance(data, dict) or type(data.get("state")) is not int:
        raise _RejectedSample("malformed", "data.state must be an integer")
    joints, motors = data.get("joint_state"), data.get("motor_state")
    if not isinstance(joints, (list, tuple)) or len(joints) != 31:
        raise _RejectedSample("wrong_length_q", "data.joint_state must contain 31 joints")
    if not isinstance(motors, (list, tuple)) or len(motors) != 31:
        raise _RejectedSample("malformed", "data.motor_state must contain 31 motors")
    clean_joints: list[dict[str, Any]] = []
    clean_motors: list[dict[str, Any]] = []
    for index, joint in enumerate(joints):
        if not isinstance(joint, dict) or not all(name in joint for name in _JOINT_FIELDS):
            raise _RejectedSample("malformed", f"data.joint_state[{index}] is incomplete")
        clean = {name: _plain_finite(joint[name], f"joint_state[{index}].{name}") for name in _JOINT_FIELDS}
        q = clean["q"]
        if isinstance(q, bool) or not isinstance(q, (int, float)):
            raise _RejectedSample("malformed", f"data.joint_state[{index}].q is not numeric")
        # bool/int/float have already been checked for JSON finiteness above.
        clean_joints.append(clean)
    for index, motor in enumerate(motors):
        if not isinstance(motor, dict) or not all(name in motor for name in _MOTOR_FIELDS):
            raise _RejectedSample("malformed", f"data.motor_state[{index}] is incomplete")
        clean_motors.append(
            {name: _plain_finite(motor[name], f"motor_state[{index}].{name}") for name in _MOTOR_FIELDS}
        )
    imu = data.get("imu_state")
    if not isinstance(imu, dict):
        raise _RejectedSample("malformed", "data.imu_state must be a dictionary")
    clean_imu = {
        name: _fixed_vector(imu.get(name), size, f"data.imu_state.{name}")
        for name, size in _IMU_FIELDS.items()
    }
    joy = data.get("joy_state")
    if not isinstance(joy, dict):
        raise _RejectedSample("malformed", "data.joy_state must be a dictionary")
    joy_header = _normalise_header({"source_header": joy.get("source_header")})
    axes, buttons = joy.get("axes"), joy.get("buttons")
    if not isinstance(axes, (list, tuple)) or not isinstance(buttons, (list, tuple)):
        raise _RejectedSample("malformed", "joy axes/buttons must be lists")
    clean_data = {
        "state": data["state"],
        "joint_state": clean_joints,
        "motor_state": clean_motors,
        "imu_state": clean_imu,
        "joy_state": {
            "source_header": joy_header,
            "axes": _plain_finite(axes, "data.joy_state.axes"),
            "buttons": _plain_finite(buttons, "data.joy_state.buttons"),
        },
    }
    return header, host_monotonic_ns, host_wall_ns, dropped, clean_data


class DdsTow3Recorder:
    """Record every valid MasterArmState callback between right-B edges."""

    def __init__(
        self,
        output: Path,
        url: str,
        *,
        metadata: dict | None = None,
    ) -> None:
        if metadata is not None and not isinstance(metadata, dict):
            raise TypeError("metadata must be a dictionary")
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.url = str(url)
        self.metadata = copy.deepcopy(metadata or {})

        # _callback_lock is deliberately held only for state changes and the
        # nonblocking JsonlRecorder.record call.  File close/export never uses it.
        self._callback_lock = threading.Lock()
        self._lifecycle_lock = threading.Lock()
        self._writer: JsonlRecorder | None = None
        self._directory: Path | None = None
        self._previous: bool | None = None
        self._last_receive_ns: int | None = None
        self._last_summary: dict[str, Any] | None = None
        self._last_toggle_ns = -10**18
        self._started_monotonic_ns: int | None = None

        self._dds_frames = 0
        self._dds_arrivals = 0
        self._last_dds_receive_ns: int | None = None
        self._last_dds_python_ingress_monotonic_ns: int | None = None
        self._latest_source_header: dict[str, Any] | None = None
        self._latest_native_queue_dropped_total: int | None = None
        self._rejected = {
            "total": 0,
            "malformed": 0,
            "nonfinite": 0,
            "wrong_length_q": 0,
            "missing_host_timestamp": 0,
            "invalid_host_timestamp": 0,
        }
        self._episode_dds_arrivals = 0
        self._episode_rejected = dict(self._rejected)
        self._episode_native_drop_baseline: int | None = None
        self._episode_native_drop_previous: int | None = None
        self._episode_native_queue_drops = 0
        self._episode_native_counter_resets = 0

    @property
    def recording(self) -> bool:
        with self._callback_lock:
            return self._writer is not None

    @property
    def writer(self) -> JsonlRecorder | None:
        with self._callback_lock:
            return self._writer

    @property
    def directory(self) -> Path | None:
        with self._callback_lock:
            return self._directory

    @property
    def previous(self) -> bool | None:
        with self._callback_lock:
            return self._previous

    @property
    def last_receive_ns(self) -> int | None:
        with self._callback_lock:
            return self._last_receive_ns

    @property
    def last_summary(self) -> dict[str, Any] | None:
        with self._callback_lock:
            return copy.deepcopy(self._last_summary)

    def snapshot(self) -> dict[str, Any]:
        with self._callback_lock:
            writer = self._writer
            result = {
                "dds_frames": self._dds_frames,
                "dds_arrivals": self._dds_arrivals,
                "accepted_dds_frames": self._dds_frames - self._rejected["total"],
                "last_dds_receive_ns": self._last_dds_receive_ns,
                "last_dds_python_ingress_monotonic_ns": self._last_dds_python_ingress_monotonic_ns,
                "recording": writer is not None,
                "latest_source_header": copy.deepcopy(self._latest_source_header),
                "native_queue_dropped_total": self._latest_native_queue_dropped_total,
                "rejected_samples": self._rejected["total"],
                "rejected_by_reason": dict(self._rejected),
                "dds_status": "empty" if self._dds_frames == 0 else "receiving",
                "directory": str(self._directory) if self._directory else None,
            }
        result["recorder_health"] = writer.health() if writer is not None else None
        return result

    def consume(self, telemetry: Any, *, now_ns: int | None = None) -> None:
        """Consume controller state for safety and right-B edges only."""

        if not isinstance(telemetry, dict) or telemetry.get("type") != "telemetry":
            return
        now_ns = time.monotonic_ns() if now_ns is None else int(now_ns)
        with self._callback_lock:
            stale = (
                self._last_receive_ns is not None
                and now_ns - self._last_receive_ns > 3_000_000_000
            )
        if stale:
            self.disconnected()
        with self._callback_lock:
            self._last_receive_ns = now_ns

        try:
            controller = telemetry["controllerProc"]
            side = controller["sides"][1]
            button = side["sw2"]
            valid = (
                controller["connected"] is True
                and side["online"] is True
                and not side["fault"]
                and type(button) in (bool, int)
                and button in (0, 1)
            )
        except (KeyError, IndexError, TypeError):
            valid = False
            button = False
        if not valid:
            with self._callback_lock:
                self._previous = None
            self.stop("controller_unavailable")
            return

        pressed = bool(button)
        with self._callback_lock:
            rising = self._previous is False and pressed
            self._previous = pressed
            toggled = rising and now_ns - self._last_toggle_ns >= 250_000_000
            if toggled:
                self._last_toggle_ns = now_ns
            was_recording = self._writer is not None
        if not toggled:
            return
        if was_recording:
            self._record_button_event("stop", now_ns)
            self.stop("right_b")
        else:
            self.start("right_b")
            self._record_button_event("start", now_ns)

    def consume_masterarm(self, sample: dict) -> None:
        """Accept a MasterArmState callback without raising into its DDS thread."""

        python_ingress_ns = time.monotonic_ns()
        header: dict[str, Any] | None = None
        native_receive_ns: int | None = None
        try:
            if isinstance(sample, dict) and isinstance(sample.get("source_header"), dict):
                # Preserve a usable latest header even when the state is rejected.
                try:
                    header = _normalise_header(sample)
                except _RejectedSample:
                    header = None
            if isinstance(sample, dict):
                candidate = sample.get("host_receive_monotonic_ns")
                if type(candidate) is int and candidate >= 0:
                    native_receive_ns = candidate
            clean_header, native_receive_ns, native_wall_ns, native_dropped, data = _normalise_sample(sample)
        except _RejectedSample as exc:
            self._note_rejected(exc.reason, native_receive_ns, python_ingress_ns, header)
            return
        except Exception:
            self._note_rejected("malformed", native_receive_ns, python_ingress_ns, header)
            return

        record = {
            "record_type": "sample",
            "stream": "tow3_masterarmstate",
            "source": "cyclonedds",
            "source_header": clean_header,
            "host_receive_monotonic_ns": native_receive_ns,
            "host_receive_wall_time_ns": native_wall_ns,
            "host_python_ingress_monotonic_ns": python_ingress_ns,
            "native_queue_dropped_total": native_dropped,
            "data": data,
        }
        try:
            with self._callback_lock:
                self._dds_arrivals += 1
                self._dds_frames += 1
                self._last_dds_receive_ns = native_receive_ns
                self._last_dds_python_ingress_monotonic_ns = python_ingress_ns
                self._latest_source_header = clean_header
                self._latest_native_queue_dropped_total = native_dropped
                writer = self._writer
                if writer is not None:
                    self._episode_dds_arrivals += 1
                    previous = self._episode_native_drop_previous
                    if previous is None:
                        self._episode_native_drop_baseline = native_dropped
                    elif native_dropped >= previous:
                        self._episode_native_queue_drops += native_dropped - previous
                    else:
                        self._episode_native_counter_resets += 1
                    self._episode_native_drop_previous = native_dropped
                    writer.record(record)
        except Exception as exc:
            # A recorder failure is observable in health, but must not escape a
            # transport callback.  JsonlRecorder itself normally handles this.
            try:
                if writer is not None:
                    writer.note_capture_error(exc)
            except Exception:
                pass

    def _note_rejected(
        self,
        reason: str,
        native_receive_ns: int | None,
        python_ingress_ns: int,
        header: dict[str, Any] | None,
    ) -> None:
        if reason not in self._rejected:
            reason = "malformed"
        with self._callback_lock:
            self._dds_arrivals += 1
            self._dds_frames += 1
            if native_receive_ns is not None:
                self._last_dds_receive_ns = native_receive_ns
            self._last_dds_python_ingress_monotonic_ns = python_ingress_ns
            if header is not None:
                self._latest_source_header = header
            self._rejected["total"] += 1
            self._rejected[reason] += 1
            if self._writer is not None:
                self._episode_dds_arrivals += 1
                self._episode_rejected["total"] += 1
                self._episode_rejected[reason] += 1

    def start(self, reason: str = "manual_probe") -> Path | None:
        """Start a fresh exclusive episode; this performs file I/O, not DDS I/O."""

        with self._lifecycle_lock:
            with self._callback_lock:
                if self._writer is not None:
                    return self._directory
            directory = self._new_directory()
            writer = JsonlRecorder(
                directory / "raw.jsonl",
                metadata={
                    **copy.deepcopy(self.metadata),
                    "source": "cyclonedds",
                    "stream": "tow3_masterarmstate",
                    "data_scope": "TOW3 exoskeleton MasterArmState; not robot actual feedback",
                    "control_url": self.url,
                    "button": "controllerProc.sides[1].sw2",
                    "start_reason": str(reason),
                    "actuation_commands_sent": 0,
                },
            )
            with self._callback_lock:
                self._directory = directory
                self._writer = writer
                self._started_monotonic_ns = time.monotonic_ns()
                self._episode_dds_arrivals = 0
                self._episode_rejected = {key: 0 for key in self._rejected}
                self._episode_native_drop_baseline = self._latest_native_queue_dropped_total
                self._episode_native_drop_previous = self._latest_native_queue_dropped_total
                self._episode_native_queue_drops = 0
                self._episode_native_counter_resets = 0
            return directory

    def stop(self, reason: str = "shutdown") -> dict[str, Any] | None:
        """Detach immediately, then drain and export outside the callback lock."""

        with self._lifecycle_lock:
            with self._callback_lock:
                writer = self._writer
                if writer is None:
                    return copy.deepcopy(self._last_summary)
                directory = self._directory
                self._writer = None
                episode_arrivals = self._episode_dds_arrivals
                episode_rejected = dict(self._episode_rejected)
                native_drop_baseline = self._episode_native_drop_baseline
                native_drop_final = self._episode_native_drop_previous
                native_queue_drops = self._episode_native_queue_drops
                native_counter_resets = self._episode_native_counter_resets
            assert directory is not None
            health = writer.close()
            summary = self._export(
                directory,
                str(reason),
                health,
                episode_arrivals,
                episode_rejected,
                native_drop_baseline,
                native_drop_final,
                native_queue_drops,
                native_counter_resets,
            )
            with self._callback_lock:
                self._last_summary = summary
            return copy.deepcopy(summary)

    def disconnected(self) -> None:
        with self._callback_lock:
            self._previous = None
            self._last_receive_ns = None
        self.stop("connection_lost")

    def _record_button_event(self, action: str, now_ns: int) -> None:
        event = {
            "record_type": "button_event",
            "stream": "tow3_controller",
            "source": "websocket",
            "host_receive_monotonic_ns": now_ns,
            "host_receive_wall_time_ns": time.time_ns(),
            "button": "right_b",
            "action": action,
        }
        with self._callback_lock:
            if self._writer is not None:
                self._writer.record(event)

    def _new_directory(self) -> Path:
        # uuid plus exclusive mkdir avoids both overwrites and check/create races.
        while True:
            name = (
                "episode_dds_"
                + datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
                + "_"
                + uuid4().hex[:6]
            )
            directory = self.output / name
            try:
                directory.mkdir()
            except FileExistsError:
                continue
            return directory

    def _export(
        self,
        directory: Path,
        reason: str,
        health: dict[str, Any],
        episode_arrivals: int,
        rejected: dict[str, int],
        native_drop_baseline: int | None,
        native_drop_final: int | None,
        native_queue_drops: int,
        native_counter_resets: int,
    ) -> dict[str, Any]:
        samples: list[dict[str, Any]] = []
        with (directory / "raw.jsonl").open(encoding="utf-8") as raw:
            for line in raw:
                try:
                    record = json.loads(line)
                except (json.JSONDecodeError, TypeError):
                    continue
                if record.get("record_type") == "sample" and record.get("stream") == "tow3_masterarmstate":
                    samples.append(record)

        host_times = [sample["host_receive_monotonic_ns"] for sample in samples]
        host_gaps = [(right - left) / 1e9 for left, right in zip(host_times, host_times[1:])]
        source_times = [
            sample["source_header"]["timestamp"]["sec"] * 1_000_000_000
            + sample["source_header"]["timestamp"]["nanosec"]
            for sample in samples
        ]
        source_gaps_all = [(right - left) / 1e9 for left, right in zip(source_times, source_times[1:])]
        source_gaps = [gap for gap in source_gaps_all if gap > 0]

        gap_events = skipped = duplicates = resets = 0
        previous_sequence: int | None = None
        for sample in samples:
            sequence = sample["source_header"]["sequence"]
            if previous_sequence is not None:
                if sequence == previous_sequence:
                    duplicates += 1
                elif sequence < previous_sequence:
                    resets += 1
                elif sequence > previous_sequence + 1:
                    gap_events += 1
                    skipped += sequence - previous_sequence - 1
            previous_sequence = sequence

        columns = [
            "elapsed_s",
            "host_receive_monotonic_ns",
            "host_receive_wall_time_ns",
            "host_python_ingress_monotonic_ns",
            "source_sequence",
            "source_timestamp_sec",
            "source_timestamp_nanosec",
            "source_frame_id",
            "native_queue_dropped_total",
            "state",
        ]
        columns += [f"joint_{name}_{index}" for name in _JOINT_FIELDS for index in range(31)]
        columns += [f"motor_{name}_{index}" for name in _MOTOR_FIELDS for index in range(31)]
        columns += [f"imu_{name}_{index}" for name, size in _IMU_FIELDS.items() for index in range(size)]
        columns += [
            "joy_source_sequence",
            "joy_source_timestamp_sec",
            "joy_source_timestamp_nanosec",
            "joy_source_frame_id",
            "joy_axes_json",
            "joy_buttons_json",
        ]
        first_host = host_times[0] if host_times else None
        with (directory / "joints.csv").open("x", newline="", encoding="utf-8") as out:
            csvout = csv.writer(out)
            csvout.writerow(columns)
            for sample in samples:
                header = sample["source_header"]
                timestamp = header["timestamp"]
                data = sample["data"]
                joy = data["joy_state"]
                joy_header = joy["source_header"]
                joy_timestamp = joy_header["timestamp"]
                host = sample["host_receive_monotonic_ns"]
                row: list[Any] = [
                    (host - first_host) / 1e9 if first_host is not None else 0.0,
                    host,
                    sample["host_receive_wall_time_ns"],
                    sample["host_python_ingress_monotonic_ns"],
                    header["sequence"],
                    timestamp["sec"],
                    timestamp["nanosec"],
                    header["frame_id"],
                    sample["native_queue_dropped_total"],
                    data["state"],
                ]
                for name in _JOINT_FIELDS:
                    row.extend(item[name] for item in data["joint_state"])
                for name in _MOTOR_FIELDS:
                    row.extend(item[name] for item in data["motor_state"])
                for name in _IMU_FIELDS:
                    row.extend(data["imu_state"][name])
                row.extend(
                    [
                        joy_header["sequence"],
                        joy_timestamp["sec"],
                        joy_timestamp["nanosec"],
                        joy_header["frame_id"],
                        json.dumps(joy["axes"], separators=(",", ":")),
                        json.dumps(joy["buttons"], separators=(",", ":")),
                    ]
                )
                csvout.writerow(row)

        duration = (host_times[-1] - host_times[0]) / 1e9 if len(host_times) > 1 else 0.0
        source_duration = (
            (source_times[-1] - source_times[0]) / 1e9 if len(source_times) > 1 else 0.0
        )
        losses = {name: int(health.get(name, 0) or 0) for name in _LOSS_FIELDS}
        status = "empty" if not samples else "complete"
        sequence_stats = {
            "gap_events": gap_events,
            "positions_skipped": skipped,
            "duplicates": duplicates,
            "resets": resets,
        }
        timestamp_stats = {
            "duration_s": source_duration,
            "observed_hz": (len(samples) - 1) / source_duration if source_duration > 0 else None,
            "max_gap_s": max(source_gaps, default=0.0),
            "p95_gap_s": _percentile(source_gaps, 0.95),
            "nonpositive_gaps": sum(gap <= 0 for gap in source_gaps_all),
        }
        summary: dict[str, Any] = {
            "status": status,
            "empty": not samples,
            "reason": reason,
            "samples": len(samples),
            "dds_arrivals_while_active": episode_arrivals,
            "native_queue_drops": native_queue_drops,
            "native_queue_dropped_episode": native_queue_drops,
            "native_queue_dropped_baseline": native_drop_baseline,
            "native_queue_dropped_final": native_drop_final,
            "native_queue_counter_resets": native_counter_resets,
            "rejected_samples": rejected["total"],
            "rejected_by_reason": rejected,
            "duration_s": duration,
            "observed_hz": (len(samples) - 1) / duration if duration > 0 else None,
            "max_gap_s": max(host_gaps, default=0.0),
            "p95_gap_s": _percentile(host_gaps, 0.95),
            "source_sequence": sequence_stats,
            "source_sequence_gaps": gap_events,
            "source_sequence_gap_events": gap_events,
            "source_sequence_positions_skipped": skipped,
            "source_sequence_duplicates": duplicates,
            "source_sequence_resets": resets,
            "source_timestamp": timestamp_stats,
            "source_timestamp_max_gap_s": timestamp_stats["max_gap_s"],
            "source_timestamp_p95_gap_s": timestamp_stats["p95_gap_s"],
            "recorder_health": health,
            "recording_losses": losses,
            "source": "cyclonedds",
            "data_scope": "TOW3 exoskeleton MasterArmState; not robot actual feedback",
            "topic": self.metadata.get("topic"),
            "domain": self.metadata.get("domain", self.metadata.get("domain_id")),
            "namespace": self.metadata.get("namespace"),
            "actuation_commands_sent": 0,
            "raw_path": str(directory / "raw.jsonl"),
            "csv_path": str(directory / "joints.csv"),
        }
        (directory / "summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        return summary


__all__ = ["DdsTow3Recorder"]
