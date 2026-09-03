"""Track a Quest HMD ZMQ pose stream with the upper-body IK, latest-only."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
import json
import math
from pathlib import Path
from threading import Lock
import time
from typing import Literal

import numpy as np

from igris_ik.geometry import Pose
from igris_ik.ik import UpperBodyIK
from igris_ik.ik_config import IKConfig
from igris_ik.realtime.session import RealtimeIKSession
from igris_ik.realtime.types import TrackerSample
from igris_ik.realtime.zmq_source import ZmqPoseSubscriber
from igris_ik.result import SolveResult


@dataclass(frozen=True)
class ZmqTrackConfig:
    """One tracking run: where to subscribe, how to map the hands, and when to stop."""

    endpoint: str
    hand_mapping: Literal["json", "swap"] = "json"
    tcp_offset: Pose | None = None
    control_hz: float = 30.0
    ik_config: IKConfig | None = None
    duration_s: float | None = None
    viser: bool = False
    port: int = 8081
    json_output: Path | None = None
    print_every_s: float = 2.0

    def __post_init__(self) -> None:
        if not self.endpoint:
            raise ValueError("endpoint must be a non-empty ZMQ endpoint")
        if self.hand_mapping not in ("json", "swap"):
            raise ValueError("hand_mapping must be 'json' or 'swap'")
        if self.tcp_offset is not None and not isinstance(self.tcp_offset, Pose):
            raise ValueError("tcp_offset must be a Pose or None")
        if self.ik_config is not None and not isinstance(self.ik_config, IKConfig):
            raise ValueError("ik_config must be an IKConfig or None")
        for name in ("control_hz", "print_every_s"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
            object.__setattr__(self, name, value)
        if self.duration_s is not None:
            duration = float(self.duration_s)
            if not math.isfinite(duration) or duration <= 0.0:
                raise ValueError("duration_s must be finite and positive")
            object.__setattr__(self, "duration_s", duration)


# Matches the solve/age window RealtimeMetrics keeps, so every percentile in one summary
# covers the same span.
RESIDUAL_WINDOW = 10_000


def _percentile(values: list[float], percentile: float) -> float:
    return 0.0 if not values else float(np.percentile(values, percentile))


def run_zmq_tracking(
    config: ZmqTrackConfig,
    *,
    ik: UpperBodyIK | None = None,
    on_result: Callable[[TrackerSample, SolveResult], None] | None = None,
    printer: Callable[[str], None] = print,
) -> dict:
    """Subscribe, solve every received sample on the IK worker, and return a metrics summary.

    ``reference`` stays at the package default pose on every sample: the stream carries no
    joint state, and legs and neck only have to pass through unchanged. The solver keeps its
    own warm start, so nothing is lost by not advancing the reference.
    """
    if not isinstance(config, ZmqTrackConfig):
        raise ValueError("config must be a ZmqTrackConfig")
    solver = (
        ik
        if ik is not None
        else UpperBodyIK(config.ik_config or IKConfig(control_dt_s=1.0 / config.control_hz))
    )
    deadline_ms = 1000.0 / config.control_hz
    reference = solver.default_configuration()
    defaults = solver.forward(reference)
    residuals_mm: deque[float] = deque(maxlen=RESIDUAL_WINDOW)
    residuals_lock = Lock()
    viewer = None

    def recent_residuals_mm() -> list[float]:
        """Snapshot the worker thread's residual window for the reader."""
        with residuals_lock:
            return list(residuals_mm)

    def handle(sample: TrackerSample, result: SolveResult) -> None:
        with residuals_lock:
            residuals_mm.append(result.diagnostics.max_hand_position_error_m * 1000.0)
        if viewer is not None:
            viewer.submit(sample, result)
        if on_result is not None:
            on_result(sample, result)

    session = RealtimeIKSession(solver, ik_deadline_ms=deadline_ms, on_result=handle)
    subscriber = None
    interrupted = False
    printer(f"warming up the IK solver for {config.endpoint} ...")
    session.start()
    started = time.monotonic()
    try:
        if config.viser:
            from igris_ik.gui import RealtimeBenchmarkViewer

            viewer = RealtimeBenchmarkViewer(
                solver, None, port=config.port, deadline_ms=deadline_ms
            )
            printer(f"Viser: {viewer.url}")
        subscriber = ZmqPoseSubscriber(
            config.endpoint,
            hand_mapping=config.hand_mapping,
            tcp_offset=config.tcp_offset,
            head_default=defaults.head,
            # the solver reads the torso target in third_keypoint="torso" mode
            torso_default=defaults.torso if solver.config.third_keypoint == "torso" else None,
            recv_timeout_ms=max(1, int(round(2000.0 / config.control_hz))),
        )
        started = time.monotonic()
        next_print = started + config.print_every_s
        while config.duration_s is None or time.monotonic() - started < config.duration_s:
            sample = subscriber.receive(reference)
            if sample is not None:
                session.publish(sample)
            now = time.monotonic()
            if now >= next_print:
                printer(
                    _status_line(session, subscriber, recent_residuals_mm(), now - started)
                )
                next_print = now + config.print_every_s
    except KeyboardInterrupt:
        interrupted = True
    finally:
        elapsed = max(1e-9, time.monotonic() - started)
        session.close()
        session.join()
        if subscriber is not None:
            subscriber.close()
        if viewer is not None:
            viewer.close()
    residuals = recent_residuals_mm()
    summary = {
        "endpoint": config.endpoint,
        "hand_mapping": config.hand_mapping,
        "control_hz": config.control_hz,
        "interrupted": interrupted,
        "elapsed_s": elapsed,
        "received_messages": 0 if subscriber is None else subscriber.received_messages,
        "dropped_out_of_order": 0 if subscriber is None else subscriber.dropped_out_of_order,
        "dropped_malformed": 0 if subscriber is None else subscriber.dropped_malformed,
        "receive_hz": (0.0 if subscriber is None else subscriber.received_messages) / elapsed,
        "latency_estimate_s": None if subscriber is None else subscriber.latency_estimate_s,
        "hand_position_error_mm_p50": _percentile(residuals, 50.0),
        "hand_position_error_mm_p95": _percentile(residuals, 95.0),
        "percentile_window_samples": RESIDUAL_WINDOW,
        **session.snapshot().as_dict(),
    }
    printer(_summary_lines(summary))
    if config.json_output is not None:
        output = Path(config.json_output).expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(output.suffix + ".tmp")
        temporary.write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        temporary.replace(output)
        printer(str(output))
    return summary


def _status_line(
    session: RealtimeIKSession,
    subscriber: ZmqPoseSubscriber,
    residuals_mm: list[float],
    elapsed_s: float,
) -> str:
    snapshot = session.snapshot()
    latency = subscriber.latency_estimate_s
    return (
        f"recv={subscriber.received_messages} ({subscriber.received_messages / max(1e-9, elapsed_s):.1f} Hz)"
        f" | solved={snapshot.published_results}"
        f" | solve p50/p95={snapshot.solve_ms_p50:.1f}/{snapshot.solve_ms_p95:.1f} ms"
        f" | fail={snapshot.failed_solves}"
        f" | bad={subscriber.dropped_malformed}"
        f" | hand p50={_percentile(residuals_mm, 50.0):.1f} mm"
        f" | latency={'n/a' if latency is None else f'{latency * 1000.0:.1f} ms'}"
    )


def _summary_lines(summary: dict) -> str:
    latency = summary["latency_estimate_s"]
    return "\n".join(
        (
            f"received/solved/failed: {summary['received_messages']}/"
            f"{summary['published_results']}/{summary['failed_solves']}"
            f" in {summary['elapsed_s']:.2f} s ({summary['receive_hz']:.1f} Hz)",
            f"drops malformed/out-of-order/mailbox: {summary['dropped_malformed']}/"
            f"{summary['dropped_out_of_order']}/{summary['dropped_samples']}"
            f" | deadline_misses={summary['deadline_misses']}",
            f"solve ms p50/p95: {summary['solve_ms_p50']:.3f}/"
            f"{summary['solve_ms_p95']:.3f} (last {summary['percentile_window_samples']} "
            f"samples) | max {summary['solve_ms_max']:.3f}",
            f"hand error mm p50/p95: {summary['hand_position_error_mm_p50']:.3f}/"
            f"{summary['hand_position_error_mm_p95']:.3f} (last "
            f"{summary['percentile_window_samples']} samples) | max "
            f"{summary['max_hand_position_error_mm']:.3f}",
            "latency estimate (needs a shared clock with the HMD): "
            + ("n/a" if latency is None else f"{latency * 1000.0:.1f} ms"),
        )
    )
