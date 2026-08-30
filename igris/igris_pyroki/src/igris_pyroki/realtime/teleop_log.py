"""Streaming read-only VR trace with atomic JSON/NPZ finalization."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
from threading import Lock
from typing import Mapping

import numpy as np

from igris_pyroki.realtime.target_generator import GeneratedTarget
from igris_pyroki.realtime.types import TrackerSample
from igris_pyroki.realtime.zmq_transport import TrackerReceive
from igris_pyroki.result import UpperBodyIKResult


@dataclass(frozen=True)
class VRTeleopPaths:
    metadata: Path
    trace: Path


class VRTeleopRecorder:
    """Append JSONL during a run, then atomically publish compact artifacts."""

    def __init__(self, root: str | Path, *, session_id: str) -> None:
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a non-empty string")
        slug = re.sub(r"[^a-zA-Z0-9_.-]+", "-", session_id.strip()).strip("-.")
        if not slug:
            raise ValueError("session_id must contain a filename-safe character")
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.session_id = session_id.strip()
        self._jsonl = self.root / f".{slug}.jsonl.part"
        self._metadata_part = self.root / f".{slug}.json.part"
        self._trace_part = self.root / f".{slug}.npz.part"
        self._metadata = self.root / f"{slug}.json"
        self._trace = self.root / f"{slug}.npz"
        if any(
            path.exists()
            for path in (
                self._jsonl,
                self._metadata_part,
                self._trace_part,
                self._metadata,
                self._trace,
            )
        ):
            raise FileExistsError(f"teleop recording already exists for {slug}")
        self._stream = self._jsonl.open("x", encoding="utf-8")
        self._lock = Lock()
        self._closed = False
        self._rows: dict[str, list[dict[str, object]]] = {
            "tracker": [],
            "mapper": [],
            "ik": [],
            "generated": [],
        }

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("teleop recorder is closed")

    def _append(self, kind: str, row: dict[str, object]) -> None:
        self._require_open()
        payload = {"kind": kind, **row}
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        self._stream.write(encoded + "\n")
        self._stream.flush()
        self._rows[kind].append(row)

    def record_tracker(self, receive: TrackerReceive) -> None:
        if not isinstance(receive, TrackerReceive):
            raise ValueError("receive must be a TrackerReceive")
        packet = receive.packet
        with self._lock:
            self._append(
                "tracker",
                {
                    "sequence": packet.sequence,
                    "source_timestamp_ns": packet.source_timestamp_ns,
                    "sent_timestamp_ns": packet.sent_timestamp_ns,
                    "received_at_ns": receive.received_at_ns,
                    "bridge_age_ns": receive.bridge_age_ns,
                    "session_id": packet.session_id,
                    "serials": [value.serial for value in packet.trackers],
                    "valid": [value.valid for value in packet.trackers],
                    "position": [value.pose.position.tolist() for value in packet.trackers],
                    "wxyz": [value.pose.wxyz.tolist() for value in packet.trackers],
                },
            )

    def record_mapper(
        self,
        *,
        sequence: int,
        accepted: bool,
        reasons: tuple[str, ...],
    ) -> None:
        with self._lock:
            self._append(
                "mapper",
                {
                    "sequence": int(sequence),
                    "accepted": bool(accepted),
                    "reasons": list(reasons),
                },
            )

    def record_ik(self, sample: TrackerSample, result: UpperBodyIKResult) -> None:
        if not isinstance(sample, TrackerSample) or not isinstance(result, UpperBodyIKResult):
            raise ValueError("sample and result must be realtime IK values")
        diagnostics = result.diagnostics
        with self._lock:
            self._append(
                "ik",
                {
                    "sequence": sample.sequence,
                    "captured_at_s": sample.captured_at_s,
                    "success": result.success,
                    "reasons": list(result.reasons),
                    "q": result.q_sdk.tolist(),
                    "solve_time_s": None if diagnostics is None else diagnostics.solve_time_s,
                },
            )

    def record_generated(self, target: GeneratedTarget) -> None:
        if not isinstance(target, GeneratedTarget):
            raise ValueError("target must be a GeneratedTarget")
        with self._lock:
            self._append(
                "generated",
                {
                    "sequence": target.source_sequence,
                    "received_at_ns": target.received_at_ns,
                    "generated_at_ns": target.generated_at_ns,
                    "holding": target.holding,
                    "q": target.configuration.q_sdk.tolist(),
                    "velocity": target.velocity_rad_s.tolist(),
                },
            )

    @staticmethod
    def _stack(rows: list[dict[str, object]], key: str, width: int) -> np.ndarray:
        if not rows:
            return np.empty((0, width), dtype=np.float64)
        return np.asarray([row[key] for row in rows], dtype=np.float64)

    def close(self, summary: Mapping[str, object]) -> VRTeleopPaths:
        if not isinstance(summary, Mapping):
            raise ValueError("summary must be a mapping")
        with self._lock:
            self._require_open()
            try:
                summary_payload = dict(summary)
                json.dumps(summary_payload, allow_nan=False)
                self._stream.flush()
                os.fsync(self._stream.fileno())
                self._stream.close()
                tracker = self._rows["tracker"]
                ik = self._rows["ik"]
                generated = self._rows["generated"]
                with self._trace_part.open("xb") as stream:
                    np.savez_compressed(
                        stream,
                        tracker_sequence=np.asarray(
                            [row["sequence"] for row in tracker], dtype=np.int64
                        ),
                        tracker_received_at_ns=np.asarray(
                            [row["received_at_ns"] for row in tracker], dtype=np.int64
                        ),
                        tracker_bridge_age_ns=np.asarray(
                            [row["bridge_age_ns"] for row in tracker], dtype=np.int64
                        ),
                        tracker_position=(
                            np.asarray([row["position"] for row in tracker], dtype=np.float64)
                            if tracker
                            else np.empty((0, 3, 3), dtype=np.float64)
                        ),
                        ik_sequence=np.asarray(
                            [row["sequence"] for row in ik], dtype=np.int64
                        ),
                        ik_q=self._stack(ik, "q", 31),
                        generated_at_ns=np.asarray(
                            [row["generated_at_ns"] for row in generated], dtype=np.int64
                        ),
                        generated_q=self._stack(generated, "q", 31),
                        generated_velocity=self._stack(generated, "velocity", 31),
                    )
                    stream.flush()
                    os.fsync(stream.fileno())
                metadata = {
                    "schema_version": 1,
                    "session_id": self.session_id,
                    "lowcmd_published": False,
                    "cross_host_one_way_latency": "unavailable",
                    "row_counts": {
                        key: len(value)
                        for key, value in self._rows.items()
                        if value
                    },
                    "summary": summary_payload,
                }
                with self._metadata_part.open("x", encoding="utf-8") as stream:
                    json.dump(metadata, stream, indent=2, sort_keys=True, allow_nan=False)
                    stream.write("\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(self._trace_part, self._trace)
                os.replace(self._metadata_part, self._metadata)
                self._jsonl.unlink()
            except Exception:
                for path in (self._metadata_part, self._trace_part):
                    path.unlink(missing_ok=True)
                self._jsonl.unlink(missing_ok=True)
                self._closed = True
                raise
            self._closed = True
            return VRTeleopPaths(self._metadata, self._trace)
